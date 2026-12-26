"""SpatialSense 08A — visual-aided inertial initialization and IMU-only prediction.
No EKF update yet. No ground truth for fitting, initialization or prediction.
The original disconnected visual baseline is preserved. The gravity vector
is estimated in the metric visual world, not assumed to be aligned with Z.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

SEQ="room4_512_16"
ARCHIVE_SHA="2c3633407693988cf24faef5f874cba08bbc3c2d2ec1168c86b6da55ae9f2e68"
VO_SHA="0c2dbe6f030adbde6fcef3ff175359e51b271a7808ee109c92622302406d2afd"
CFG=dict(init_duration_s=4.,holdout_duration_s=.75,gravity_m_s2=9.80665,
         maximum_imu_dt_s=.010,visual_position_sigma_m=.07,
         visual_increment_sigma_rad=.015,accel_bias_prior_m_s2=.30,
         gyro_bias_prior_rad_s=.05,accel_bias_bound_m_s2=1.,
         gyro_bias_bound_rad_s=.20,velocity_bound_m_s=5.,
         fit_rmse_limit_m=.25,gyro_fit_rmse_limit_rad=.04,
         holdout_position_limit_m=.45,holdout_rotation_limit_deg=12.,
         gap_velocity_fit_duration_s=.5)

def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(4*1024**2),b""):h.update(b)
    return h.hexdigest()

def atomic_json(path,d):
    tmp=path.with_suffix(path.suffix+".part")
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False));tmp.replace(path)

def atomic_npz(path,**d):
    tmp=path.with_suffix(path.suffix+".part")
    with tmp.open("wb") as f:np.savez_compressed(f,**d)
    tmp.replace(path)

def rigid(R,p):
    T=np.eye(4);T[:3,:3]=R;T[:3,3]=p;return T

def inv(T):
    R=T[:3,:3];return rigid(R.T,-R.T@T[:3,3])

def rot_err(R1,R2):
    return float(np.degrees(Rotation.from_matrix(R1.T@R2).magnitude()))

def rmse(x):
    x=np.asarray(x,float)
    return float(np.sqrt(np.mean(x*x)))

# 1. Exact timestamp windows. The next window repeats the preceding endpoint;
# it is a boundary, not a second independently integrated sample.
class Windows:
    def __init__(self,t,imu_t,imu,offsets,columns):
        self.t=np.asarray(t);self.it=np.asarray(imu_t);self.imu=np.asarray(imu,float);self.off=np.asarray(offsets)
        assert self.t.dtype==np.int64 and self.it.dtype==np.int64
        assert list(columns)==["wx","wy","wz","ax","ay","az"]
        assert np.all(np.diff(self.t)>0) and self.imu.shape==(len(self.it),6)
        assert np.isfinite(self.imu).all()
        assert len(self.off)==len(self.t) and self.off[0]==0 and self.off[-1]==len(self.it)
        assert (np.diff(self.off)>=2).all()
        maxdt=0.
        for k in range(len(self.t)-1):
            a,b=self.off[k:k+2];tt=self.it[a:b];vv=self.imu[a:b]
            assert tt[0]==self.t[k] and tt[-1]==self.t[k+1]
            d=np.diff(tt)*1e-9
            assert np.all(d>0) and np.max(d)<=CFG["maximum_imu_dt_s"]+1e-10
            assert int(np.diff(tt).sum())==int(self.t[k+1])-int(self.t[k])
            if k:assert np.allclose(self.imu[a],self.imu[a-1],atol=1e-10,rtol=0)
            maxdt=max(maxdt,float(d.max()))
        self.maxdt=maxdt
    def interval(self,k):
        a,b=self.off[k:k+2]
        return self.it[a:b],self.imu[a:b]
    def midpoint(self,k):
        tt,v=self.interval(k);dt=np.diff(tt)*1e-9
        return dt,.5*(v[:-1]+v[1:])

# 2. Strapdown prediction using body IMU values and world gravity.
# R = R_W_I, p and v are world-frame. Gyro [rad/s]; accelerometer specific force [m/s^2].
def propagate(p,v,R,g,ba,bg,windows,start,end):
    count=end-start+1
    P=np.empty((count,3));V=np.empty((count,3));Rs=np.empty((count,3,3))
    p=np.asarray(p,float).copy();v=np.asarray(v,float).copy();R=np.asarray(R,float).copy()
    P[0],V[0],Rs[0]=p,v,R
    for k in range(start,end):
        dt,m=windows.midpoint(k)
        for h,y in zip(dt,m):
            omega=y[:3]-bg; f=y[3:]-ba
            Rmid=R@Rotation.from_rotvec(omega*h*.5).as_matrix()
            acc=Rmid@f+g
            p=p+v*h+.5*acc*h*h
            v=v+acc*h
            R=R@Rotation.from_rotvec(omega*h).as_matrix()
        n=k-start+1
        P[n],V[n],Rs[n]=p,v,R
    assert np.isfinite(P).all() and np.isfinite(V).all() and np.isfinite(Rs).all()
    return P,V,Rs

def gyro_integral(windows,k,bg):
    dt,m=windows.midpoint(k)
    dR=Rotation.from_rotvec((m[:,:3]-bg)*dt[:,None]).as_matrix()
    M=np.eye(3)
    for r in dR:M=M@r
    return M

def fit_gyro(windows,visual_R,n):
    observed=np.array([visual_R[k].T@visual_R[k+1] for k in range(n)])
    # Precompute the input midpoint samples; do not use external reference poses.
    ms=[windows.midpoint(k) for k in range(n)]
    def increments(bg):
        result=[]
        for dt,m in ms:
            R=np.eye(3)
            for d in Rotation.from_rotvec((m[:,:3]-bg)*dt[:,None]).as_matrix():R=R@d
            result.append(R)
        return np.array(result)
    def residual(bg,prior=True):
        predicted=increments(bg)
        err=Rotation.from_matrix(np.swapaxes(predicted,1,2)@observed).as_rotvec()
        if not prior:return err
        return np.r_[err.ravel()/CFG["visual_increment_sigma_rad"],bg/CFG["gyro_bias_prior_rad_s"]]
    fit=least_squares(residual,np.zeros(3),bounds=(-CFG["gyro_bias_bound_rad_s"],CFG["gyro_bias_bound_rad_s"]),
                      loss="soft_l1",max_nfev=100)
    return fit.x,residual(fit.x,False),bool(fit.success)

# 3. Interpolate the visual orientations only during the initialization interval.
# Integrate f_W and R_W_I separately, so p(t)=p0+v0*t+.5*g*t^2+Pf(t)-PB(t)@ba.
def visual_integrals(windows,visual_R,n):
    t=(windows.t[:n+1]-windows.t[0])*1e-9
    slerp=Slerp(t,Rotation.from_matrix(visual_R[:n+1]))
    Pf=np.zeros((n+1,3));Vf=np.zeros_like(Pf)
    PB=np.zeros((n+1,3,3));VB=np.zeros_like(PB)
    for k in range(n):
        tt,values=windows.interval(k);dt,m=windows.midpoint(k)
        rel=(tt-windows.t[0])*1e-9
        mid=rel[:-1]+.5*dt
        R=slerp(mid).as_matrix()
        pf,vf=Pf[k].copy(),Vf[k].copy();pb,vb=PB[k].copy(),VB[k].copy()
        for h,r,y in zip(dt,R,m):
            a=r@y[3:]
            pf+=vf*h+.5*a*h*h;vf+=a*h
            pb+=vb*h+.5*r*h*h;vb+=r*h
        Pf[k+1],Vf[k+1],PB[k+1],VB[k+1]=pf,vf,pb,vb
    return t,Pf,Vf,PB,VB

def fit_initial_state(windows,visual,n):
    p=visual[:n+1,:3,3];R=visual[:n+1,:3,:3]
    t,Pf,Vf,PB,VB=visual_integrals(windows,R,n)
    # Start from an unconstrained linear fit with residual accelerometer bias zero.
    I=np.eye(3)
    A=np.concatenate((t[:,None,None]*I,.5*t[:,None,None]**2*I),2).reshape(-1,6)
    first=np.linalg.lstsq(A,(p-p[0]-Pf).ravel(),rcond=None)[0]
    g0=first[3:]
    if np.linalg.norm(g0)<1.:
        # Gravity opposite world-frame specific force, only a fallback starting guess.
        v=windows.imu[windows.off[:n+1][0]:windows.off[n],3:]
        g0=-R[0]@np.mean(v,axis=0)
    assert np.linalg.norm(g0)>0
    u=g0/np.linalg.norm(g0)
    axis=np.eye(3)[np.argmin(np.abs(u))]
    e1=np.cross(u,axis);e1/=np.linalg.norm(e1);e2=np.cross(u,e1)
    E=np.column_stack([e1,e2])
    # Gravity magnitude exactly fixed, direction estimated (no world-Z assumption).
    def decode(x):
        direction=u+E@x[3:5]
        g=CFG["gravity_m_s2"]*direction/np.linalg.norm(direction)
        return x[:3],g,x[5:]
    def predicted(x):
        v,g,ba=decode(x)
        return p[0]+t[:,None]*v+.5*t[:,None]**2*g+Pf-np.einsum("nij,j->ni",PB,ba)
    def objective(x):
        ba=x[5:]
        return np.r_[((predicted(x)-p)/CFG["visual_position_sigma_m"]).ravel(),
                     ba/CFG["accel_bias_prior_m_s2"]]
    Bv=CFG["velocity_bound_m_s"];Ba=CFG["accel_bias_bound_m_s2"]
    x0=np.r_[np.clip(first[:3],-Bv+.01,Bv-.01),0.,0.,np.zeros(3)]
    limit=np.r_[np.full(3,Bv),np.full(2,3.),np.full(3,Ba)]
    fit=least_squares(objective,x0,bounds=(-limit,limit),loss="soft_l1",max_nfev=250)
    v0,g,ba=decode(fit.x)
    vend=v0+g*t[-1]+Vf[-1]-VB[-1]@ba
    bg,gyro_err,gyro_success=fit_gyro(windows,R,n)
    model_p=predicted(fit.x)
    return dict(init_index=int(n),p=p[-1],R=R[-1],v=vend,g=g,ba=ba,bg=bg,
                first_v=v0,fit_positions=model_p,fit_times=t,
                position_fit_rmse_m=rmse(np.linalg.norm(model_p-p,axis=1)),
                gyro_fit_rmse_rad=rmse(np.linalg.norm(gyro_err,axis=1)),
                fit_success=bool(fit.success and gyro_success))

def estimate_velocity(t,positions):
    # Quadratic local fit over the preceding short VO interval, derivative at final sample.
    x=(t-t[-1])*1e-9
    A=np.column_stack((np.ones(len(x)),x,.5*x*x))
    assert len(x)>=5 and np.ptp(x)>.2
    return np.linalg.lstsq(A,positions,rcond=None)[0][1]

def synth_windows(T=4.,dt=.005,camdt=.05,measurement=None):
    n=int(round(T/camdt));q=int(round(camdt/dt))
    t=10**18+np.arange(n+1,dtype=np.int64)*int(round(camdt*1e9))
    it=[];v=[];off=[0]
    for k in range(n):
        time=t[k]+np.arange(q+1,dtype=np.int64)*int(round(dt*1e9))
        vals=measurement((time-t[0])*1e-9)
        it.extend(time);v.extend(vals);off.append(len(it))
    return Windows(t,np.array(it,np.int64),np.array(v,float),np.array(off),["wx","wy","wz","ax","ay","az"])

def tests():
    G=CFG["gravity_m_s2"];g=np.array([0.,0.,-G]);zero=np.zeros(3)
    # A resting upright IMU measures positive specific force on its upward axis.
    W=synth_windows(T=1.,measurement=lambda t:np.tile([0,0,0,0,0,G],(len(t),1)))
    P,V,R=propagate(zero,zero,np.eye(3),g,zero,zero,W,0,len(W.t)-1)
    assert np.max(np.abs(P))<1e-10 and np.max(np.abs(V))<1e-10
    # Rotated IMU: same world gravity, body-frame force transformed via R.
    rot=Rotation.from_euler("y",.83).as_matrix()
    body=rot.T@(-g+np.array([1.,0,0]))
    W=synth_windows(T=1.,measurement=lambda t:np.tile(np.r_[0,0,0,body],(len(t),1)))
    P,V,R=propagate(zero,zero,rot,g,zero,zero,W,0,len(W.t)-1)
    assert np.allclose(P[-1],[.5,0,0],atol=1e-9) and np.allclose(V[-1],[1.,0,0],atol=1e-9)
    # Constant yaw-rate rotation and negated gyro bias.
    bg=np.array([.01,-.02,.015])
    W=synth_windows(T=1.,measurement=lambda t:np.tile(np.r_[np.array([0,0,.5])+bg,0,0,G],(len(t),1)))
    P,V,R=propagate(zero,zero,np.eye(3),g,zero,bg,W,0,len(W.t)-1)
    assert rot_err(R[-1],Rotation.from_euler("z",.5).as_matrix())<1e-8 and np.linalg.norm(P[-1])<1e-10
    # Motion with known position and rotating orientation, ground-truth-like synthetic input only.
    w=.45;vel=np.array([.4,-.15,.10]);acc=np.array([.2,.10,-.04])
    def measure(t):
        r=Rotation.from_rotvec(np.column_stack((np.zeros_like(t),np.zeros_like(t),w*t))).as_matrix()
        a=np.einsum("nji,j->ni",r,acc-g)
        return np.column_stack((np.tile([0,0,w],(len(t),1)),a))
    W=synth_windows(T=4.,measurement=measure)
    t=(W.t-W.t[0])*1e-9
    pose=np.tile(np.eye(4),(len(t),1,1))
    pose[:,:3,:3]=Rotation.from_rotvec(np.column_stack((np.zeros_like(t),np.zeros_like(t),w*t))).as_matrix()
    pose[:,:3,3]=t[:,None]*vel+.5*t[:,None]**2*acc
    st=fit_initial_state(W,pose,len(t)-1)
    assert st["fit_success"] and st["position_fit_rmse_m"]<1e-4
    assert np.linalg.norm(st["g"]-g)<.02 and np.linalg.norm(st["v"]-(vel+4*acc))<.02
    assert np.linalg.norm(st["bg"])<.001
    print("IMU timestamps / stationary gravity / rotated acceleration / gyro bias / initialization tests: PASS")

def state_to_json(s):
    return {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in s.items()
            if k not in ["fit_positions","fit_times"]}

def main():
    from google.colab import drive
    import matplotlib.pyplot as plt
    drive.mount("/content/drive")
    tests()
    root=Path("/content/drive/MyDrive/SpatialSense")
    out=root/"outputs"/"tum_vi"/SEQ
    syn=out/"synchronization";ori=out/"stereo_vo";rec=out/"stereo_vo_recovery"
    dst=out/"inertial_initialization";dst.mkdir(parents=True,exist_ok=True)
    sa=json.loads((out/"stage07a_status.json").read_text())
    sb=json.loads((syn/"stage07b_status.json").read_text())
    sc=json.loads((ori/"stage07c_status.json").read_text())
    sr=json.loads((rec/"stage07c_recovery_status.json").read_text())
    assert sa["stage_07A"]=="CHECKS_PASS" and sb["stage_07B"]=="CHECKS_PASS"
    assert sa["archive_sha256"]==sb["archive_sha256"]==sc["archive_sha256"]==sr["source_archive_sha256"]==ARCHIVE_SHA
    assert sc["stage_07C"]=="REVIEW_REQUIRED" and sr["bridge_accepted"] is False
    assert digest(ori/"visual_measurements.npz")==sc["visual_measurements_sha256"]==sr["source_visual_measurements_sha256"]==VO_SHA
    with np.load(ori/"visual_measurements.npz",allow_pickle=False) as z:
        ts=z["t_ns"];pose=z["T_W_I"];seg=z["segment"];status=z["status"]
    winfile=syn/"camera_imu_windows.npz"
    with np.load(winfile,allow_pickle=False) as z:
        assert np.array_equal(z["camera_t_ns"],ts)
        W=Windows(z["camera_t_ns"],z["imu_t_ns"],z["imu_values"],z["offsets"],z["imu_columns"])
    assert len(ts)==2227 and np.array_equal(np.unique(seg[seg>=0]),[0,1])
    valid=(seg>=0)
    assert np.isfinite(pose[valid]).all()
    for R in pose[valid,:3,:3]:
        assert np.allclose(R.T@R,np.eye(3),atol=1e-6) and np.isclose(np.linalg.det(R),1,atol=1e-6)
    rel=(ts-ts[0])*1e-9
    n=int(np.searchsorted(rel,CFG["init_duration_s"]))
    h=min(int(np.searchsorted(rel,rel[n]+CFG["holdout_duration_s"])),len(ts)-1)
    assert n>=20 and h>n and np.all(seg[:h+1]==0), "Initialization/validation needs connected camera poses"
    print(f"Camera/IMU window identities: PASS | {len(ts)-1} windows | max dt {W.maxdt*1000:.3f} ms")
    s=fit_initial_state(W,pose,n)
    print("Initial state (visual world, SI units):",json.dumps(state_to_json(s),indent=2))
    # Freeze initialization before validation, prediction or ground truth loading.
    init=dict(config=CFG,initialization=state_to_json(s),init_timestamp_ns=int(ts[n]),
              fit_frame_count=n+1,fit_duration_s=float(rel[n]),
              imu_windows_sha256=digest(winfile),visual_measurements_sha256=VO_SHA,
              archive_sha256=ARCHIVE_SHA,world="original visual segment 0, IMU pose via calibration",
              initialized_with_visual_data=True,ground_truth_used=False,
              orientation_convention="R_W_I: body vector -> world vector",
              state_order="p_W, v_W, right-local orientation error, residual accel bias, residual gyro bias")
    atomic_json(dst/"initial_state.json",init)
    # Prediction validation against *held-out VO*, not reference truth or parameter fitting.
    P,V,Rs=propagate(s["p"],s["v"],s["R"],s["g"],s["ba"],s["bg"],W,n,h)
    hp=pose[n:h+1,:3,3];hr=pose[n:h+1,:3,:3]
    hold_pos=np.linalg.norm(P-hp,axis=1)
    hold_rot=np.array([rot_err(a,b) for a,b in zip(Rs,hr)])
    fit_ok=bool(s["fit_success"] and s["position_fit_rmse_m"]<=CFG["fit_rmse_limit_m"]
        and s["gyro_fit_rmse_rad"]<=CFG["gyro_fit_rmse_limit_rad"]
        and np.linalg.norm(s["ba"])<CFG["accel_bias_bound_m_s2"]*1.5
        and np.linalg.norm(s["bg"])<CFG["gyro_bias_bound_rad_s"]*1.5
        and np.linalg.norm(s["v"])<=CFG["velocity_bound_m_s"]
        and np.isclose(np.linalg.norm(s["g"]),CFG["gravity_m_s2"],atol=1e-8))
    hold_ok=bool(hold_pos.max()<=CFG["holdout_position_limit_m"] and hold_rot.max()<=CFG["holdout_rotation_limit_deg"])
    # Pure IMU propagation following the common visual-aided initialization.
    PP,VV,RR=propagate(s["p"],s["v"],s["R"],s["g"],s["ba"],s["bg"],W,n,len(ts)-1)
    imu_pose=np.tile(np.eye(4),(len(PP),1,1));imu_pose[:,:3,:3]=RR;imu_pose[:,:3,3]=PP
    # Gap diagnostic: initialize at last local visual pose before missing frames;
    # use only prior visual poses to estimate velocity. No segment-1 absolute pose.
    a=int(np.flatnonzero(seg==0)[-1]);b=int(np.flatnonzero(seg==1)[0])
    vstart=int(np.searchsorted(rel,rel[a]-CFG["gap_velocity_fit_duration_s"]))
    assert np.all(seg[vstart:a+1]==0)
    vg=estimate_velocity(ts[vstart:a+1],pose[vstart:a+1,:3,3])
    pg,vg_path,rg=propagate(pose[a,:3,3],vg,pose[a,:3,:3],s["g"],s["ba"],s["bg"],W,a,b)
    predstart=rigid(rg[0],pg[0]);predend=rigid(rg[-1],pg[-1])
    d_pred=inv(predstart)@predend
    atomic_npz(dst/"prediction_only.npz",t_ns=ts[n:],T_W_I=imu_pose,velocity_W_m_s=VV,
               initialization_index=np.array(n),gap_t_ns=ts[a:b+1],gap_position_W_m=pg,
               gap_rotation_W_I=rg,gap_velocity_W_m_s=vg_path,gap_start_index=np.array(a),
               gap_end_index=np.array(b),gap_relative_T_Istart_Iend=d_pred)
    # Reference enters only after prediction is frozen for a diagnostic.
    with np.load(syn/"reference_evaluation_only.npz",allow_pickle=False) as z:
        assert np.array_equal(z["camera_t_ns"],ts)
        gp=z["position_m"];gq=z["quaternion_wxyz"];gv=z["valid"]
    gt_gap=None
    if gv[a] and gv[b]:
        Ra,Rb=Rotation.from_quat(gq[[a,b]][:,[1,2,3,0]]).as_matrix()
        d_ref=inv(rigid(Ra,gp[a]))@rigid(Rb,gp[b])
        E=inv(d_ref)@d_pred
        gt_gap=dict(translation_error_m=float(np.linalg.norm(E[:3,3])),
                    rotation_error_deg=float(np.degrees(Rotation.from_matrix(E[:3,:3]).magnitude())),
                    reference_relative_translation_m=float(np.linalg.norm(d_ref[:3,3])),
                    predicted_relative_translation_m=float(np.linalg.norm(d_pred[:3,3])),
                    metric="relative pose endpoints, GT evaluation only")
    # Reference-free sensor statistics; calibrated IMU samples are not re-scaled or axis-flipped.
    gyro=W.imu[:,:3];acc=W.imu[:,3:]
    report=dict(stage_08A="CHECKS_PASS" if fit_ok and hold_ok else "REVIEW_REQUIRED",dataset="TUM VI",sequence=SEQ,
        archive_sha256=ARCHIVE_SHA,source_visual_measurements_sha256=VO_SHA,imu_windows_sha256=digest(winfile),
        initial_state_sha256=digest(dst/"initial_state.json"),windows=len(ts)-1,max_substep_ms=W.maxdt*1000,
        fit_start_index=0,fit_end_index=n,fit_seconds=float(rel[n]),fit_frames=n+1,
        holdout_end_index=h,holdout_seconds=float(rel[h]-rel[n]),
        initial_state=state_to_json(s),
        gravity_norm_m_s2=float(np.linalg.norm(s["g"])),
        accel_norm_median_m_s2=float(np.median(np.linalg.norm(acc,axis=1))),
        gyro_norm_median_rad_s=float(np.median(np.linalg.norm(gyro,axis=1))),
        holdout_position_rmse_vs_visual_m=rmse(hold_pos),holdout_position_max_vs_visual_m=float(hold_pos.max()),
        holdout_rotation_max_vs_visual_deg=float(hold_rot.max()),fit_quality_gate=fit_ok,holdout_quality_gate=hold_ok,
        imu_only_open_loop_endpoint_displacement_m=float(np.linalg.norm(PP[-1]-PP[0])),
        imu_only_open_loop_endpoint_speed_m_s=float(np.linalg.norm(VV[-1])),
        gap_start_index=a,gap_end_index=b,gap_duration_s=float(rel[b]-rel[a]),
        gap_prediction_substeps=int(sum(len(W.midpoint(k)[0]) for k in range(a,b))),
        gap_initial_velocity_m_s=vg.tolist(),gap_diagnostic_reference_evaluation=gt_gap,
        original_visual_coverage_pct=float(np.mean(seg==0)*100),
        no_visual_bridge=True,reference_used_for_initialization=False,reference_used_for_prediction=False,
        visual_updates_after_initialization=False,ekf_not_started=True,
        interpretation="Initialization and local prediction consistency gate only. Open-loop prediction is not sensor fusion and need not be accurate over full sequence.",
        verified_at_utc=datetime.now(timezone.utc).isoformat())
    atomic_json(dst/"stage08a_status.json",report)
    print(json.dumps(report,indent=2))
    # Save a concise table of holdout; reference is not used to gate the fit.
    pd.DataFrame(dict(t_ns=ts[n:h+1],time_s=rel[n:h+1],position_error_vs_visual_m=hold_pos,
                      rotation_error_vs_visual_deg=hold_rot)).to_csv(dst/"holdout_visual_consistency.csv",index=False)
    fig,ax=plt.subplots(2,2,figsize=(13,8))
    for j,label in enumerate("xyz"):
        ax[0,0].plot(rel[:n+1],pose[:n+1,j,3],label=f"VO {label}")
        ax[0,0].plot(rel[:n+1],s["fit_positions"][:,j],ls="--",label=f"fit {label}")
    ax[0,0].set(title="4-second initialization (visual-aided)",xlabel="Time (s)",ylabel="Position (m)");ax[0,0].legend(ncol=2,fontsize=8)
    ax[0,1].plot(rel[n:h+1]-rel[n],hold_pos,label="Position difference (m)",color="tab:blue")
    ax[0,1].axhline(CFG["holdout_position_limit_m"],color="tab:red",ls="--",label="Review threshold")
    ax[0,1].set(title="Held-out IMU prediction vs VO (not GT)",xlabel="Time after initialization (s)",ylabel="Position difference (m)");ax[0,1].legend(fontsize=8)
    ax[1,0].plot(rel[n:],np.linalg.norm(PP-PP[0],axis=1));ax[1,0].set_yscale("symlog",linthresh=1.)
    ax[1,0].set(title="IMU-only open-loop displacement (drift diagnostic)",xlabel="Time (s)",ylabel="Displacement (m, symlog)")
    ax[1,1].plot(rel[a:b+1]-rel[a],np.linalg.norm(pg-pg[0],axis=1),marker=".",label="IMU predicted displacement")
    if gt_gap is not None:ax[1,1].scatter([rel[b]-rel[a]],[gt_gap["reference_relative_translation_m"]],label="GT endpoint displacement",color="black",marker="x")
    ax[1,1].set(title="Prediction across visual gap (no visual update)",xlabel="Time since last visual pose (s)",ylabel="Displacement (m)");ax[1,1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(dst/"inertial_initialization_preview.png",dpi=160);plt.show()
    print("STAGE 08A TUM VI CHECKS: "+("PASS" if fit_ok and hold_ok else "REVIEW REQUIRED"))

if __name__=="__main__":
    main()
