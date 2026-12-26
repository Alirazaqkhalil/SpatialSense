"""SpatialSense 08B — loosely coupled relative-pose visual/inertial ESKF.
Uses frozen 07B/07C/08A sensor products; never uses reference for estimation.
15-state right-local inertial error + short-lived 6-state pose clones.
Run in Colab. Checkpointed. Synthetic tests also runnable with --self-test.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, sys, time
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import chi2
from threadpoolctl import threadpool_limits

SEQ = 'room4_512_16'
ARCHIVE_SHA = '2c3633407693988cf24faef5f874cba08bbc3c2d2ec1168c86b6da55ae9f2e68'
VO_SHA = '0c2dbe6f030adbde6fcef3ff175359e51b271a7808ee109c92622302406d2afd'
CFG = dict(max_ref_age=12, max_imu_dt=.010, checkpoint_every=100,
           # Fixed engineering assumptions, not tuned against reference.
           accel_noise_density=.08, gyro_noise_density=.008,
           accel_bias_walk=.002, gyro_bias_walk=.0003,
           initial_position_std=.08, initial_velocity_std=.35,
           initial_rotation_std=.09, initial_accel_bias_std=.30,
           initial_gyro_bias_std=.05,
           visual_translation_std=.045, visual_rotation_std=.025,
           visual_translation_per_m=.06, visual_rotation_per_s=.015,
           nis_probability=.999, min_acceptance_fraction=.60)
I3 = np.eye(3)
I15 = np.eye(15)
CLONE_IDX = np.r_[0:3, 6:9]
GATE = float(chi2.ppf(CFG['nis_probability'], 6))


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(4*1024**2), b''): h.update(b)
    return h.hexdigest()


def atomic_npz(path, **values):
    tmp = path.with_suffix(path.suffix+'.part')
    with tmp.open('wb') as f: np.savez_compressed(f, **values)
    tmp.replace(path)


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix+'.part')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def skew(x):
    x,y,z = x
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]], float)


def exp(x): return Rotation.from_rotvec(x).as_matrix()
def log(R): return Rotation.from_matrix(R).as_rotvec()


def pose(R,p):
    T=np.eye(4);T[:3,:3]=R;T[:3,3]=p;return T


def inv(T):
    R=T[:3,:3]
    return pose(R.T,-R.T@T[:3,3])


def jr(x):
    # Exact SO(3) right Jacobian for error injection/reset.
    a=np.linalg.norm(x); X=skew(x)
    if a<1e-5: return I3-.5*X+(X@X)/6
    return I3-(1-np.cos(a))/a**2*X+(a-np.sin(a))/a**3*(X@X)


def rigid_ok(T):
    return (np.isfinite(T).all() and np.allclose(T[3],[0,0,0,1],atol=1e-7)
            and np.allclose(T[:3,:3].T@T[:3,:3],I3,atol=1e-6)
            and np.isclose(np.linalg.det(T[:3,:3]),1,atol=1e-6))

# 1. Validate exact synchronized IMU windows and preserve nanosecond timestamps.
class Windows:
    def __init__(self,t,it,y,off,columns):
        self.t=np.asarray(t);self.it=np.asarray(it);self.y=np.asarray(y,float);self.off=np.asarray(off)
        assert self.t.dtype==self.it.dtype==np.int64 and self.off.dtype.kind in 'iu'
        assert list(columns)==['wx','wy','wz','ax','ay','az']
        assert len(self.t)>=2 and np.all(np.diff(self.t)>0)
        assert self.y.shape==(len(self.it),6) and np.isfinite(self.y).all()
        assert self.off.shape==self.t.shape and self.off[0]==0 and self.off[-1]==len(self.it)
        assert (np.diff(self.off)>=2).all()
        for k in range(len(t)-1):
            a,b=self.off[k:k+2];tt=self.it[a:b]
            assert tt[0]==t[k] and tt[-1]==t[k+1]
            d=np.diff(tt)*1e-9
            assert np.all(d>0) and d.max()<=CFG['max_imu_dt']+1e-10
            if k: assert np.allclose(self.y[a],self.y[a-1],atol=1e-10,rtol=0)
    def midpoint(self,k):
        a,b=self.off[k:k+2]; o=self.y[a:b]
        return np.diff(self.it[a:b])*1e-9, .5*(o[:-1]+o[1:])

# 2. Nominal state p_W,v_W,R_W_I,ba_I,bg_I. Gravity is held fixed at 08A estimate.
# Error coordinates [dp_W,dv_W,dtheta_I,dba_I,dbg_I]. Rotation is right-multiplicative.
class ESKF:
    def __init__(self,state):
        for k in ('p','v','R','g','ba','bg'): setattr(self,k,np.array(state[k],float))
        assert rigid_ok(pose(self.R,self.p)) and np.isclose(np.linalg.norm(self.g),9.80665,atol=1e-5)
        sig=np.repeat([CFG['initial_position_std'],CFG['initial_velocity_std'],CFG['initial_rotation_std'],
                       CFG['initial_accel_bias_std'],CFG['initial_gyro_bias_std']],3)
        self.P=np.diag(sig**2)
        self.ids=[];self.clones=[]
        self.q=np.repeat([CFG['accel_noise_density'],CFG['gyro_noise_density'],
                          CFG['accel_bias_walk'],CFG['gyro_bias_walk']],3)**2

    def predict(self,dt,y):
        w=y[:3]-self.bg; f=y[3:]-self.ba
        Rm=self.R@exp(w*dt/2)
        a=Rm@f+self.g
        self.p+=self.v*dt+.5*a*dt**2;self.v+=a*dt;self.R=self.R@exp(w*dt)
        # Continuous-time error dynamics; second-order transition for <=10 ms substep.
        F=np.zeros((15,15));F[:3,3:6]=I3
        F[3:6,6:9]=-Rm@skew(f);F[3:6,9:12]=-Rm
        F[6:9,6:9]=-skew(w);F[6:9,12:15]=-I3
        A=F*dt; Phi=I15+A+.5*(A@A)
        L=np.zeros((15,12));L[3:6,:3]=Rm;L[6:9,3:6]=I3
        L[9:12,6:9]=I3;L[12:15,9:12]=I3
        # Midpoint approximation of the continuous noise integral; PSD construction.
        Ld=(I15+.5*A)@L;Q=(Ld*self.q)@Ld.T*dt
        P=self.P
        top=Phi@P[:15,:15]@Phi.T+Q
        P[:15,:15]=.5*(top+top.T)
        if len(P)>15:
            P[:15,15:]=Phi@P[:15,15:];P[15:,:15]=P[:15,15:].T

    def add_clone(self,i):
        assert i not in self.ids
        # A copy of a *random* state: preserve all cross-covariances, not an exact anchor.
        cross=self.P[:,CLONE_IDX].copy();block=self.P[np.ix_(CLONE_IDX,CLONE_IDX)]
        self.P=np.block([[self.P,cross],[cross.T,block]])
        self.ids.append(int(i));self.clones.append(pose(self.R.copy(),self.p.copy()))

    def prune(self,i):
        keep=[j for j,idx in enumerate(self.ids) if i-idx<=CFG['max_ref_age']]
        inds=np.r_[np.arange(15),np.array([k for j in keep for k in range(15+6*j,21+6*j)],int)]
        self.P=self.P[np.ix_(inds,inds)];self.ids=[self.ids[j] for j in keep];self.clones=[self.clones[j] for j in keep]

    def measurement(self,ref_id,z):
        j=self.ids.index(ref_id);ref=self.clones[j];s=15+6*j
        Rr,pr=ref[:3,:3],ref[:3,3]
        t=Rr.T@(self.p-pr);dR=Rr.T@self.R
        r=np.r_[z[:3,3]-t,log(dR.T@z[:3,:3])]
        H=np.zeros((6,len(self.P)))
        H[:3,:3]=Rr.T;H[:3,s:s+3]=-Rr.T;H[:3,s+3:s+6]=skew(t)
        # Negative derivative of log(h_R^T z_R) under right-local errors.
        Jli=np.linalg.solve(jr(-r[3:]),I3)
        H[3:,6:9]=Jli;H[3:,s+3:s+6]=-Jli@dR.T
        return r,H

    def inject(self,d):
        self.p+=d[:3];self.v+=d[3:6];self.R=self.R@exp(d[6:9]);self.ba+=d[9:12];self.bg+=d[12:15]
        J=np.eye(len(d));J[6:9,6:9]=jr(d[6:9])
        for j,T in enumerate(self.clones):
            s=15+6*j;T[:3,3]+=d[s:s+3];T[:3,:3]=T[:3,:3]@exp(d[s+3:s+6]);J[s+3:s+6,s+3:s+6]=jr(d[s+3:s+6])
        self.P=J@self.P@J.T;self.P=.5*(self.P+self.P.T)

    def update(self,ref_id,z,st,sr):
        r,H=self.measurement(ref_id,z)
        # Measurement covariance in reference-position and current-local rotation coordinates.
        Rm=np.diag(np.repeat([st**2,sr**2],3))
        Jri=np.linalg.solve(jr(r[3:]),I3)
        Rm[3:,3:]=sr**2*(Jri@Jri.T)
        PH=self.P@H.T;S=H@PH+Rm;S=.5*(S+S.T)
        nis=float(r@np.linalg.solve(S,r))
        if not np.isfinite(nis): raise FloatingPointError('Non-finite innovation')
        if nis>GATE: return False,nis,float(np.linalg.norm(r[:3])),float(np.degrees(np.linalg.norm(r[3:])))
        K=np.linalg.solve(S,PH.T).T;d=K@r
        # Joseph covariance update + error-coordinate reset; no inverse(P).
        A=np.eye(len(self.P))-K@H
        self.P=A@self.P@A.T+K@Rm@K.T
        self.inject(d)
        return True,nis,float(np.linalg.norm(r[:3])),float(np.degrees(np.linalg.norm(r[3:])))

    def check(self):
        assert np.isfinite(np.r_[self.p,self.v,self.ba,self.bg]).all() and rigid_ok(pose(self.R,self.p))
        assert len(self.P)==15+6*len(self.ids) and np.isfinite(self.P).all()
        assert np.allclose(self.P,self.P.T,atol=1e-9)
        eig=float(np.linalg.eigvalsh(self.P)[0]);tol=1e-9*max(1.,np.max(np.diag(self.P)))
        assert eig>=-tol, f'Covariance lost PSD: {eig}'
        return eig

    def export(self):
        return dict(s_p=self.p,s_v=self.v,s_R=self.R,s_ba=self.ba,s_bg=self.bg,s_g=self.g,
                    covariance=self.P,clone_ids=np.array(self.ids,int),clone_poses=np.array(self.clones).reshape(-1,4,4))

    def restore(self,z):
        for k in ('p','v','R','ba','bg','g'): setattr(self,k,z['s_'+k].copy())
        self.P=z['covariance'].copy();self.ids=list(map(int,z['clone_ids']));self.clones=list(z['clone_poses'].copy())
        self.check()

# 3. Relative VO edges, not absolute poses. The previous reference may be a keyframe.
def visual_sigma(z,dt):
    # Conservative heuristic fixed prior; shared feature noise across edges is unmodelled.
    return (CFG['visual_translation_std']+CFG['visual_translation_per_m']*np.linalg.norm(z[:3,3]),
            CFG['visual_rotation_std']+CFG['visual_rotation_per_s']*dt)


def empty_results(n):
    return dict(T_W_I=np.full((n,4,4),np.nan),velocity=np.full((n,3),np.nan),
                bias_a=np.full((n,3),np.nan),bias_g=np.full((n,3),np.nan),
                state_std=np.full((n,15),np.nan),nis=np.full(n,np.nan),
                innovation_m=np.full(n,np.nan),innovation_deg=np.full(n,np.nan),
                time_ms=np.full(n,np.nan),update_status=np.full(n,'before_init',dtype='U24'))


def run_filter(W,visual,state,checkpoint,identity,stop_after=None,verbose=True):
    t=W.t;n=len(t);start=int(state['init_index']);f=ESKF(state);out=empty_results(n)
    seg=visual['segment'];status=visual['status'];refs=visual['reference_index'];edges=visual['T_Icur_Iref']
    def record(i,decision):
        out['T_W_I'][i]=pose(f.R,f.p);out['velocity'][i]=f.v;out['bias_a'][i]=f.ba;out['bias_g'][i]=f.bg
        out['state_std'][i]=np.sqrt(np.maximum(0,np.diag(f.P)[:15]));out['update_status'][i]=decision
    def save(i):
        if checkpoint is not None:atomic_npz(checkpoint,identity=np.array(identity),done=np.array(i),**f.export(),**out)
    done=start
    if checkpoint is not None and checkpoint.exists():
        with np.load(checkpoint,allow_pickle=False) as z:
            assert str(z['identity'].item())==identity,'Checkpoint belongs to different input/config/script. Preserve it; use new output directory.'
            done=int(z['done']);assert start<=done<n
            f.restore(z)
            for k,a in out.items():
                assert a.shape==z[k].shape;out[k]=z[k].copy()
            assert np.allclose(out['T_W_I'][done],pose(f.R,f.p)) and np.isfinite(out['T_W_I'][start:done+1]).all()
            assert all(start<=j<=done for j in f.ids)
        if verbose:print(f'Recovered checkpoint at camera index {done}/{n-1}',flush=True)
    else:
        f.add_clone(start);record(start,'initialized');save(start)
    end=n-1 if stop_after is None else min(n-1,stop_after)
    for i in range(done+1,end+1):
        tic=time.perf_counter()
        for dt,y in zip(*W.midpoint(i-1)):f.predict(dt,y)
        f.prune(i)
        decision='imu_only'
        if status[i]=='tracked':
            j=int(refs[i])
            if j in f.ids:
                z=inv(edges[i]) # input maps reference->current; measurement is current pose in reference.
                st,sr=visual_sigma(z,(int(t[i])-int(t[j]))*1e-9)
                ok,nis,tr,rr=f.update(j,z,st,sr)
                out['nis'][i]=nis;out['innovation_m'][i]=tr;out['innovation_deg'][i]=rr
                decision='accepted' if ok else 'rejected_nis'
            else: decision='missing_clone'
        elif status[i]=='origin':decision='segment_origin_imu'
        # New origin is the predicted IMU pose, never a visual-world reset or GT anchor.
        if seg[i]>=0:f.add_clone(i)
        record(i,decision);out['time_ms'][i]=(time.perf_counter()-tic)*1000
        if (i-start)%CFG['checkpoint_every']==0 or i==end:
            f.check();save(i)
            if verbose:print(f'ESKF {i+1}/{n} | accepted {np.sum(out["update_status"]=="accepted")} | {decision} | checkpoint saved',flush=True)
    f.check();return out

# 4. Evaluation only; rigid metric alignment, no scale fitting or GT feedback.
def align_se3(x,y):
    assert len(x)==len(y) and len(x)>=3
    xc=x-x.mean(0);yc=y-y.mean(0)
    assert np.linalg.matrix_rank(xc)>=2,'Alignment degenerate'
    U,_,Vt=np.linalg.svd(xc.T@yc);D=np.diag([1.,1.,np.sign(np.linalg.det(Vt.T@U.T))])
    R=Vt.T@D@U.T;return pose(R,y.mean(0)-R@x.mean(0))


def stats(a):
    a=np.asarray(a,float); a=a[np.isfinite(a)]
    if not len(a):return None
    return dict(n=int(len(a)),rmse=float(np.sqrt(np.mean(a*a))),mean=float(a.mean()),
                median=float(np.median(a)),p90=float(np.percentile(a,90)),max=float(a.max()))


def eval_trajectory(t,estimate,gt,mask):
    ids=np.flatnonzero(mask);err=np.linalg.norm(estimate[ids,:3,3]-gt[ids,:3,3],axis=1)
    tr=[];rot=[]
    for i in ids:
        j=int(np.searchsorted(t,t[i]+1_000_000_000))
        if j>=len(t) or not mask[j] or abs(int(t[j])-int(t[i])-1_000_000_000)>60_000_000:continue
        # Require no invalid reference/estimate time within the interval.
        if not mask[i:j+1].all():continue
        e=inv(inv(gt[i])@gt[j])@(inv(estimate[i])@estimate[j]);tr.append(np.linalg.norm(e[:3,3]));rot.append(np.degrees(np.linalg.norm(log(e[:3,:3]))))
    return dict(frames=int(len(ids)),ATE_m=stats(err),RPE_1s_translation_m=stats(tr),RPE_1s_rotation_deg=stats(rot))


def evaluate(t,visual,est,n,reference):
    assert np.array_equal(reference['camera_t_ns'],t)
    gv=reference['valid'].astype(bool);gp=reference['position_m'];gq=reference['quaternion_wxyz']
    gt=np.full_like(est,np.nan);gt[gv]=np.eye(4);gt[gv,:3,3]=gp[gv];gt[gv,:3,:3]=Rotation.from_quat(gq[gv][:,[1,2,3,0]]).as_matrix()
    seg=visual['segment'];vp=visual['T_W_I'];post=np.arange(len(t))>n
    ev=np.isfinite(est).all((1,2));common=gv&post&ev&(seg==0)
    assert common.sum()>=100,'Too few common reference frames'
    # Each method fitted to exactly the SAME primary-segment timestamps, then frozen.
    A=align_se3(est[common,:3,3],gp[common]);B=align_se3(vp[common,:3,3],gp[common])
    ea=A@est;va=np.full_like(vp,np.nan);va[seg==0]=B@vp[seg==0]
    full=post&gv&ev;second=full&(seg==1);gap=full&(seg<0)
    em=eval_trajectory(t,ea,gt,common);vm=eval_trajectory(t,va,gt,common)
    a=int(np.flatnonzero(seg==0)[-1]);b=int(np.flatnonzero(seg==1)[0]);gap_metric=None
    if gv[a] and gv[b]:
        E=inv(inv(gt[a])@gt[b])@(inv(est[a])@est[b]);gap_metric=dict(translation_error_m=float(np.linalg.norm(E[:3,3])),rotation_error_deg=float(np.degrees(np.linalg.norm(log(E[:3,:3])))))
    report=dict(common_eskf=em,common_visual_only=vm,
                full_eskf_primary_alignment=eval_trajectory(t,ea,gt,full),
                second_segment_eskf_no_realign=eval_trajectory(t,ea,gt,second),
                gap_frames_eskf_no_realign=eval_trajectory(t,ea,gt,gap),gap_relative_pose=gap_metric,
                common_ATE_change_pct=float(100*(em['ATE_m']['rmse']-vm['ATE_m']['rmse'])/max(vm['ATE_m']['rmse'],1e-12)),
                post_initialization_frames=int(post.sum()),common_frame_count=int(common.sum()),
                reference_eligible_frames=int((post&gv).sum()),full_evaluated_frames=int(full.sum()),
                eskf_output_coverage_pct=float(100*np.mean(ev[post])),
                visual_connected_coverage_pct=float(100*np.mean(seg[post]==0)),
                alignment='SE(3), unit scale, fit independently on identical common segment-0 frames only; no second-segment re-alignment',
                T_reference_eskf_world=A.tolist(),T_reference_visual_world=B.tolist())
    return report,ea,va,gt,common,full

# 5. Synthetic geometry, covariance, relative measurement and checkpoint tests.
def self_test():
    import tempfile
    g=np.array([0,0,-9.80665]);zero=np.zeros(3)
    state=dict(p=zero,v=zero,R=I3,g=g,ba=zero,bg=zero,init_index=0)
    f=ESKF(state);f.add_clone(0)
    for _ in range(200):f.predict(.005,np.r_[zero,-g])
    assert np.linalg.norm(f.p)<1e-10 and np.linalg.norm(f.v)<1e-10;f.check()
    # Correct IMU acceleration and orientation integration.
    f=ESKF(state);a=np.array([1.,-.3,.2]);f.R=exp(np.array([.2,-.4,.1]));body=f.R.T@(a-g)
    for _ in range(200):f.predict(.005,np.r_[zero,body])
    assert np.allclose(f.p,.5*a,atol=1e-9) and np.allclose(f.v,a,atol=1e-9)
    # Analytic residual Jacobian vs central finite differences (nonzero residual/rotation).
    f=ESKF(state);f.R=exp(np.array([.2,.1,-.3]));f.p=np.array([.2,-.1,.4]);f.add_clone(0)
    f.p+=np.array([.3,-.1,.2]);f.R=f.R@exp(np.array([.1,.2,-.1]))
    z=inv(f.clones[0])@pose(f.R,f.p);z[:3,3]+=[.01,-.02,.03];z[:3,:3]=z[:3,:3]@exp(np.array([.05,-.03,.02]))
    r,H=f.measurement(0,z);snapshot=f.export();eps=1e-6
    for k in list(range(0,3))+list(range(6,9))+list(range(15,21)):
        d=np.zeros(21);d[k]=eps;f.restore(snapshot);f.inject(d);rp=f.measurement(0,z)[0]
        f.restore(snapshot);f.inject(-d);rm=f.measurement(0,z)[0]
        assert np.allclose(-(rp-rm)/(2*eps),H[:,k],atol=2e-6),k
    f.restore(snapshot)
    # Export copies used above must not alias the state; check outlier rejection explicitly.
    bad=z.copy();bad[0,3]+=100;before=f.p.copy();ok,*_=f.update(0,bad,.04,.03)
    assert not ok and np.array_equal(before,f.p)
    # Synthetic gap: two visual worlds, different origins, no measurement at restart.
    N=50;t=np.int64(10**18)+np.arange(N,dtype=np.int64)*50_000_000
    it=[];y=[];off=[0]
    for k in range(N-1):
        it.extend(t[k]+np.arange(11,dtype=np.int64)*5_000_000);y.extend(np.tile(np.r_[zero,-g],(11,1)));off.append(len(it))
    W=Windows(t,np.array(it),np.array(y),np.array(off),['wx','wy','wz','ax','ay','az'])
    s=np.zeros(N,int);s[20:25]=-1;s[25:]=1
    st=np.where(s<0,'untracked','tracked').astype('U24');st[[0,25]]='origin'
    refs=np.arange(N)-1;edges=np.tile(np.eye(4),(N,1,1));poses=edges.copy();poses[25:,:3,3]=100
    vi=dict(segment=s,status=st,reference_index=refs,T_Icur_Iref=edges,T_W_I=poses)
    a=run_filter(W,vi,state,None,'test',verbose=False)
    assert a['update_status'][25]=='segment_origin_imu' and np.max(np.abs(a['T_W_I'][:,:3,3]))<1e-8
    assert np.sum(a['update_status']=='accepted')==43
    with tempfile.TemporaryDirectory() as td:
        ck=Path(td)/'check.npz';run_filter(W,vi,state,ck,'test',stop_after=23,verbose=False)
        b=run_filter(W,vi,state,ck,'test',verbose=False)
        for k in a:
            if k=='time_ms':continue
            if a[k].dtype.kind=='U':assert np.array_equal(a[k],b[k])
            else:assert np.allclose(a[k],b[k],equal_nan=True),k
    # Rigid metric alignment and no scale fitting.
    X=np.array([[0.,0,0],[1,0,0],[0,1,0],[.2,.4,.9]]);R=exp(np.array([.2,.3,-.1]));p=np.array([2.,1.,-3.]);Y=X@R.T+p
    assert np.allclose(align_se3(X,Y),pose(R,p))
    # Moving metric trajectory with biased IMU and a new independent visual origin.
    # Check relative VO corrections beat open-loop propagation WITHOUT tuning to these data.
    N=360;t=np.int64(10**18)+np.arange(N,dtype=np.int64)*50_000_000
    def truth(u):
        pos=np.column_stack([.8*np.sin(.5*u),.6*(1-np.cos(.7*u)),.25*np.sin(.9*u)])
        vel=np.column_stack([.4*np.cos(.5*u),.42*np.sin(.7*u),.225*np.cos(.9*u)])
        acc=np.column_stack([-.2*np.sin(.5*u),.294*np.cos(.7*u),-.2025*np.sin(.9*u)])
        rot=Rotation.from_rotvec(np.column_stack([u*0,u*0,.3*u])).as_matrix()
        return pos,vel,acc,rot
    it=[];yv=[];off=[0]
    for k in range(N-1):
        tt=t[k]+np.arange(11,dtype=np.int64)*5_000_000;u=(tt-t[0])*1e-9
        pp,vv,aa,RR=truth(u)
        specific=np.einsum('nji,nj->ni',RR,aa-g)+[.10,-.04,.05]
        w=np.tile([.004,-.003,.31],(len(u),1))
        it.extend(tt);yv.extend(np.column_stack([w,specific]));off.append(len(it))
    W=Windows(t,np.array(it),np.array(yv),np.array(off),['wx','wy','wz','ax','ay','az'])
    pp,vv,aa,RR=truth((t-t[0])*1e-9);gtT=np.array([pose(r,p) for r,p in zip(RR,pp)])
    state2=dict(state,p=pp[0],v=vv[0],R=RR[0]);sg=np.zeros(N,int);sg[180:190]=-1;sg[190:]=1
    st=np.where(sg<0,'untracked','tracked').astype('U24');st[[0,190]]='origin';ref=np.full(N,-1,int);ed=np.full((N,4,4),np.nan)
    local=gtT.copy();local[190:]=inv(gtT[190])@gtT[190:];local[sg<0]=np.nan
    for i in np.flatnonzero(st=='tracked'):
        j=max(190 if sg[i]==1 else 0,i-3);ref[i]=j;ed[i]=inv(local[i])@local[j]
    moving=dict(segment=sg,status=st,reference_index=ref,T_Icur_Iref=ed,T_W_I=local)
    out=run_filter(W,moving,state2,None,'moving',verbose=False);f=ESKF(state2)
    for k in range(N-1):
        for dt,y in zip(*W.midpoint(k)):f.predict(dt,y)
    open_err=np.linalg.norm(f.p-pp[-1]);fused_err=np.linalg.norm(out['T_W_I'][-1,:3,3]-pp[-1])
    assert fused_err<open_err*.25,(fused_err,open_err)
    assert (out['update_status']=='accepted').sum()>300
    q=Rotation.from_matrix(RR).as_quat()[:,[3,0,1,2]]
    valid=np.ones(N,bool);valid[90:94]=False
    er,*_=evaluate(t,moving,out['T_W_I'],0,dict(camera_t_ns=t,position_m=pp,quaternion_wxyz=q,valid=valid))
    assert er['common_frame_count']==175 and er['full_evaluated_frames']==355
    assert er['second_segment_eskf_no_realign']['frames']==170
    print(f'Synthetic moving sequence: open-loop endpoint error {open_err:.3f} m | fused {fused_err:.3f} m')
    print('Synthetic prediction / relative Jacobian / outlier rejection / gap / resume / alignment: PASS',flush=True)

# 6. Load verified inputs; estimation/GT separation; reports and plots on Drive.
def main(root=Path('/content/drive/MyDrive/SpatialSense')):
    import matplotlib.pyplot as plt
    import pandas as pd
    self_test()
    base=root/'outputs'/'tum_vi'/SEQ;syn=base/'synchronization';vo=base/'stereo_vo';ini=base/'inertial_initialization';rec=base/'stereo_vo_recovery';dst=base/'visual_inertial_eskf';dst.mkdir(parents=True,exist_ok=True)
    A=json.loads((ini/'stage08a_status.json').read_text());B=json.loads((syn/'stage07b_status.json').read_text());C=json.loads((vo/'stage07c_status.json').read_text());D=json.loads((rec/'stage07c_recovery_status.json').read_text())
    assert A['stage_08A']=='CHECKS_PASS' and B['stage_07B']=='CHECKS_PASS' and C['stage_07C']=='REVIEW_REQUIRED' and D['bridge_accepted'] is False
    assert A['archive_sha256']==B['archive_sha256']==C['archive_sha256']==D['source_archive_sha256']==ARCHIVE_SHA
    vf=vo/'visual_measurements.npz';wf=syn/'camera_imu_windows.npz';stf=ini/'initial_state.json'
    assert sha(vf)==C['visual_measurements_sha256']==A['source_visual_measurements_sha256']==D['source_visual_measurements_sha256']==VO_SHA
    assert sha(wf)==A['imu_windows_sha256'] and sha(stf)==A['initial_state_sha256']
    initial=json.loads(stf.read_text());state=initial['initialization'];n=int(state['init_index'])
    assert initial['ground_truth_used'] is False and initial['visual_measurements_sha256']==VO_SHA and initial['imu_windows_sha256']==A['imu_windows_sha256']
    with np.load(wf,allow_pickle=False) as x:W=Windows(x['camera_t_ns'],x['imu_t_ns'],x['imu_values'],x['offsets'],x['imu_columns'])
    with np.load(vf,allow_pickle=False) as x:visual={k:x[k] for k in ('t_ns','T_W_I','T_Icur_Iref','reference_index','segment','status')}
    t=W.t;seg=visual['segment'];vis=visual['T_W_I'];edges=visual['T_Icur_Iref'];refs=visual['reference_index'];status=visual['status']
    assert np.array_equal(t,visual['t_ns']) and len(t)==2227 and n==A['fit_end_index'] and int(t[n])==initial['init_timestamp_ns'] and seg[n]==0
    assert np.allclose(pose(np.array(state['R']),np.array(state['p'])),vis[n])
    assert np.array_equal(np.unique(seg[seg>=0]),[0,1]) and np.isin(status,['origin','tracked','untracked']).all()
    for i in np.flatnonzero(seg>=0):assert rigid_ok(vis[i])
    for i in np.flatnonzero(status=='tracked'):
        j=int(refs[i]);assert 0<=j<i and i-j<=CFG['max_ref_age'] and seg[j]==seg[i] and rigid_ok(edges[i])
        assert np.allclose(vis[j]@inv(edges[i]),vis[i],atol=1e-6)
    assert np.all((seg<0)==(status=='untracked'))
    print(f'Verified 07B / 07C / 08A inputs | {len(t)} frames | init index {n}',flush=True)
    cfg=dict(config=CFG,archive_sha256=ARCHIVE_SHA,visual_sha256=VO_SHA,imu_sha256=A['imu_windows_sha256'],initial_sha256=A['initial_state_sha256'],script_sha256=sha(Path(__file__)))
    identity=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    cfg['identity']=identity
    checkpoint=dst/'eskf_checkpoint.npz'; cfile=dst/'config.json'
    if cfile.exists():assert json.loads(cfile.read_text())==cfg,'Configuration changed; keep prior run intact.'
    else:atomic_json(cfile,cfg)
    result=run_filter(W,visual,state,checkpoint,identity)
    file=dst/'estimated_trajectory.npz';atomic_npz(file,t_ns=t,segment=seg,identity=np.array(identity),**result)
    frozen_hash=sha(file)
    # GT is first opened after the entire estimated trajectory has been frozen.
    with np.load(syn/'reference_evaluation_only.npz',allow_pickle=False) as z:reference={k:z[k] for k in ('camera_t_ns','position_m','quaternion_wxyz','valid')}
    er,ea,va,gt,common,full=evaluate(t,visual,result['T_W_I'],n,reference)
    byseg={}
    st=result['update_status']
    for k in [0,1]:
        m=(seg==k)&(np.arange(len(t))>n);a=int(np.sum(m&(st=='accepted')));r=int(np.sum(m&(st=='rejected_nis')))
        byseg[str(k)]=dict(accepted=a,rejected_nis=r,missing_clone=int(np.sum(m&(st=='missing_clone'))),acceptance_pct=100*a/max(a+r,1))
    quality=all(z['accepted']>=100 and z['acceptance_pct']>=100*CFG['min_acceptance_fraction'] for z in byseg.values())
    rep=dict(stage_08B='CHECKS_PASS' if quality else 'REVIEW_REQUIRED',dataset='TUM VI',sequence=SEQ,identity=identity,
             estimated_trajectory_sha256=frozen_hash,initialization_index=n,filter='15-state right-local error-state EKF with relative-pose clones',
             gravity_fixed_from_08A=True,reference_used_for_estimation=False,visual_absolute_poses_used_after_init=False,
             artificial_visual_bridge=False,second_segment_origin='IMU-predicted pose, no external reset',
             pose_clones_max_age_frames=CFG['max_ref_age'],visual_noise='heuristic fixed, shared feature/edge noise correlations not modelled',
             estimated_initial_covariance='engineering prior, not calibrated posterior',nis_gate_6d=GATE,
             update_summary=byseg,nis=stats(result['nis']),processing_ms_filter_only=stats(result['time_ms']),
             evaluation=er,common_ATE_improved=bool(er['common_ATE_change_pct']<0),
             quality_gate=quality,scope='single sequence, loosely coupled experiment; not production VIO; connected numerical output is not tracking accuracy',
             verified_at_utc=datetime.now(timezone.utc).isoformat())
    et=np.full(len(t),np.nan);vt=et.copy();et[full]=np.linalg.norm(ea[full,:3,3]-gt[full,:3,3],axis=1);vt[common]=np.linalg.norm(va[common,:3,3]-gt[common,:3,3],axis=1)
    atomic_npz(dst/'evaluation_only.npz',t_ns=t,eskf_aligned=ea,visual_aligned=va,reference_T=gt,common_mask=common,full_mask=full,eskf_error_m=et,visual_error_m=vt)
    rel=(t-t[0])*1e-9;df=pd.DataFrame(dict(t_ns=t,time_s=rel,segment=seg,update_status=st,nis=result['nis'],innovation_m=result['innovation_m'],innovation_deg=result['innovation_deg'],processing_ms=result['time_ms'],eskf_error_m=et,visual_error_m=vt))
    for j,c in enumerate('xyz'):
        df['eskf_'+c+'_m']=result['T_W_I'][:,j,3];df['aligned_'+c+'_m']=ea[:,j,3];df[f'position_std_{c}_m']=result['state_std'][:,j]
    df.to_csv(dst/'frames.csv',index=False)
    atomic_json(dst/'stage08b_status.json',rep);print(json.dumps(rep,indent=2),flush=True)
    # Plot aligned trajectories, gaps and measurement quality with explicit evaluation masks.
    fig=plt.figure(figsize=(14,10));ax=fig.add_subplot(221,projection='3d')
    for x,label,col in [(gt,'Reference','black'),(va,'Visual-only primary','tab:orange'),(ea,'ESKF (primary alignment)','tab:blue')]:ax.plot(*x[:,:3,3].T,label=label,color=col,lw=1)
    ax.set(xlabel='X (m)',ylabel='Y (m)',zlabel='Z (m)',title='Metric trajectory (evaluation alignment only)');ax.legend(fontsize=8)
    ax=fig.add_subplot(222)
    for x,label,col in [(gt,'Reference','black'),(va,'Visual-only primary','tab:orange'),(ea,'ESKF','tab:blue')]:ax.plot(x[:,0,3],x[:,1,3],label=label,color=col,lw=1)
    ax.set(xlabel='X (m)',ylabel='Y (m)',title='XY trajectory');ax.axis('equal');ax.legend(fontsize=8)
    ax=fig.add_subplot(223);ax.plot(rel,et,label='ESKF (full available reference)');ax.plot(rel,vt,label='Visual-only (common times)');ax.set(xlabel='Time (s)',ylabel='Position error (m)',title='Absolute position error');ax.legend(fontsize=8)
    ax=fig.add_subplot(224);ax.plot(rel,result['nis'],'.',ms=2,label='NIS');ax.axhline(GATE,color='r',ls='--',label='Predeclared gate');ax.set_yscale('symlog',linthresh=1);ax.set(xlabel='Time (s)',ylabel='NIS',title='Innovation gating');ax.legend(fontsize=8)
    a=int(np.flatnonzero(seg==0)[-1]);b=int(np.flatnonzero(seg==1)[0]);fig.axes[2].axvspan(rel[a],rel[b],alpha=.2,color='gray');fig.axes[3].axvspan(rel[a],rel[b],alpha=.2,color='gray')
    fig.tight_layout();fig.savefig(dst/'eskf_evaluation.png',dpi=150);plt.show()
    fig,axs=plt.subplots(2,2,figsize=(13,7));ax=axs.ravel()
    ax[0].plot(rel,result['bias_a']);ax[0].set(title='Estimated accelerometer residual bias',ylabel='m/s²');ax[1].plot(rel,result['bias_g']);ax[1].set(title='Estimated gyroscope residual bias',ylabel='rad/s');ax[2].plot(rel,result['state_std'][:,:3]);ax[2].set(title='Model position standard deviation (not calibrated accuracy)',ylabel='m',xlabel='Time (s)');ax[3].plot(rel,result['time_ms']);ax[3].set(title='Filter-only processing time',ylabel='ms',xlabel='Time (s)')
    for a in ax[:3]:a.legend(['x','y','z'],fontsize=8)
    fig.tight_layout();fig.savefig(dst/'eskf_diagnostics.png',dpi=150);plt.show()
    print('STAGE 08B TUM VI CHECKS: '+('PASS' if quality else 'REVIEW REQUIRED'));print('Results:',dst)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        if '--self-test' in sys.argv:self_test()
        else:
            from google.colab import drive
            drive.mount('/content/drive');main()
