"""SpatialSense 07C: metric stereo visual odometry; camera only.
Raw fisheye ORB -> calibrated virtual coordinates -> metric stereo landmarks
-> temporal 3D/2D matches -> robust PnP -> connected SE(3) trajectory.
GT is loaded only after the complete visual-only estimate is frozen.
"""
from pathlib import Path
from datetime import datetime, timezone
from collections import OrderedDict
import hashlib, json, runpy, time
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

SEQ = "room4_512_16"
ARCHIVE_SHA = "2c3633407693988cf24faef5f874cba08bbc3c2d2ec1168c86b6da55ae9f2e68"
ACQUISITION_SHA = "7e3b7c8e1fe205c7d9595a5056e49740283fed341100c688699be03246901e97"
CFG = dict(virtual_f=200., raw_radius_limit=1.35, virtual_norm_limit=2.2,
           nfeatures=2600, ratio=.78, stereo_vertical_px=2.0,
           depth_min_m=.20, depth_max_m=6., min_landmarks=30,
           pnp_px=2.5, pnp_min_inliers=20, pnp_min_ratio=.40,
           pnp_iterations=200, anchor_every=4, max_gap_frames=10,
           max_ref_age=12, max_speed_m_s=6., max_angular_rad_s=12.,
           primary_min_coverage=.90, checkpoint_every=100)
F = CFG["virtual_f"]   # arbitrary numerical coordinate scale; NOT new camera calibration
K_V = np.diag([F,F,1.])

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(4*1024**2),b""): h.update(b)
    return h.hexdigest()

def atomic_npz(path, **data):
    tmp=path.with_suffix(path.suffix+".part")
    with tmp.open("wb") as f: np.savez_compressed(f,**data)
    tmp.replace(path)

def atomic_json(path, data):
    tmp=path.with_suffix(path.suffix+".part")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(path)

def rigid(R,t):
    T=np.eye(4); T[:3,:3]=R; T[:3,3]=np.asarray(t).reshape(3)
    return T

def inverse(T):
    r=T[:3,:3]; return rigid(r.T,-r.T@T[:3,3])

def angle(T):
    return float(Rotation.from_matrix(T[:3,:3]).magnitude())

def project(X):
    return F*X[:,:2]/X[:,2:3]

# 1. Stereo geometry. Points already corrected to parallel-camera coordinates.
# d = u_left - u_right, Z = (virtual focal scale * metric baseline) / d.
def stereo_xyz(a,b,baseline):
    d=a[:,0]-b[:,0]
    good=(np.abs(a[:,1]-b[:,1])<=CFG["stereo_vertical_px"])
    good &= (d>=F*baseline/CFG["depth_max_m"]) & (d<=F*baseline/CFG["depth_min_m"])
    good &= np.isfinite(a).all(1)&np.isfinite(b).all(1)
    av=a[good]; bv=b[good]; z=F*baseline/d[good]
    xyz=np.column_stack((av[:,0]*z/F,(av[:,1]+bv[:,1])*.5*z/F,z))
    return xyz,good

# 2. Similarity is deliberately NOT fitted: rigid alignment only, scale fixed to 1.
def align_se3(est,ref):
    assert len(est)==len(ref) and len(est)>=3
    x=est-est.mean(0); y=ref-ref.mean(0)
    assert np.linalg.matrix_rank(x)>=2,"Reference trajectory alignment degenerate"
    U,_,Vt=np.linalg.svd(x.T@y)
    D=np.diag([1.,1.,np.sign(np.linalg.det(Vt.T@U.T))])
    R=Vt.T@D@U.T
    t=ref.mean(0)-R@est.mean(0)
    return rigid(R,t)

def numerical_tests():
    X=np.array([[.2,.1,2.],[-.3,.15,3.],[.4,-.2,4.]])
    b=.10; a=project(X); r=project(X-[b,0,0])
    q,good=stereo_xyz(a,r,b)
    assert good.all() and np.allclose(q,X)
    T=rigid(Rotation.from_euler("xyz",[.05,-.02,.12]).as_matrix(),[.2,.1,-.04])
    assert np.allclose(T@inverse(T),np.eye(4))
    assert np.allclose(np.eye(4)@inverse(T)@T,np.eye(4))
    Y=np.array([[0.,0,0],[1,0,0],[0,1,0],[1,1,1]])
    Z=(T[:3,:3]@Y.T).T+T[:3,3]
    assert np.allclose(align_se3(Y,Z),T)
    # No scale correction allowed.
    assert np.allclose(np.linalg.det(align_se3(Y,2*Y)[:3,:3]),1)
    print("Stereo metric depth / SE(3) composition / rigid-alignment tests: PASS")

def read_calibration(cal,rect):
    def cam(c):
        fx,fy,cx,cy=c["intrinsics"]
        return np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]]),np.asarray(c["distortion_coeffs"],float),np.asarray(c["T_C_I"],float)
    K0,D0,T0=cam(cal["cam0"]); K1,D1,T1=cam(cal["cam1"])
    assert cal["distortion_model"]=="equidistant" and tuple(cal["resolution"])==(512,512)
    R0,R1=rect["R0"],rect["R1"]
    B=float(rect["baseline_m"])
    C=rect["T_C0rect_I"]
    assert np.allclose(C,rigid(R0@T0[:3,:3],R0@T0[:3,3]),atol=1e-7)
    rel=T1@inverse(T0)
    # Check that the rectified coordinate systems truly differ by pure horizontal baseline.
    rr=rigid(R1,[0,0,0])@rel@inverse(rigid(R0,[0,0,0]))
    assert np.allclose(rr,rigid(np.eye(3),[-B,0,0]),atol=1e-6)
    assert .08<B<.13
    return [(K0,D0,R0),(K1,D1,R1)],B,C

def virtual_points(uv,cam,cv2):
    K,D,R=cam
    if not len(uv): return np.empty((0,2)),np.empty(0,bool)
    # Native measured pixels -> normalized rectified point coordinates.
    # 200 is just a common numerical scale for PnP and residual thresholds.
    n=cv2.fisheye.undistortPoints(np.ascontiguousarray(uv.reshape(-1,1,2),dtype=np.float64),
                                K,D,R=R).reshape(-1,2)
    radius=np.linalg.norm((uv-K[:2,2])/np.diag(K)[:2],axis=1)
    good=(radius<=CFG["raw_radius_limit"]) & np.isfinite(n).all(1)
    good &= (np.max(np.abs(n),axis=1)<=CFG["virtual_norm_limit"])
    return n*F,good

def raw_mask(cam):
    K=cam[0]; yy,xx=np.indices((512,512))
    rr=((xx-K[0,2])/K[0,0])**2+((yy-K[1,2])/K[1,1])**2
    return (rr<=CFG["raw_radius_limit"]**2).astype(np.uint8)*255

def mutual(d0,d1,bf):
    if d0 is None or d1 is None or min(len(d0),len(d1))<2:
        return np.empty((0,2),dtype=int)
    def ratio(a,b):
        return {m.queryIdx:m.trainIdx for pair in bf.knnMatch(a,b,k=2)
                if len(pair)==2 for m,n in [pair] if m.distance<CFG["ratio"]*n.distance}
    fw=ratio(d0,d1); bw=ratio(d1,d0)
    return np.array([(i,j) for i,j in fw.items() if bw.get(j)==i],dtype=int).reshape(-1,2)

class FrameReader:
    def __init__(self,runtime,timestamps,cal,base,cv2):
        self.runtime,self.ts,self.cal,self.base,self.cv2=runtime,timestamps,cal,base,cv2
        self.orb=cv2.ORB_create(nfeatures=CFG["nfeatures"],fastThreshold=10,edgeThreshold=19)
        self.bf=cv2.BFMatcher(cv2.NORM_HAMMING)
        self.mask=[raw_mask(c) for c in cal]; self.cache=OrderedDict()

    def get(self,i):
        if i in self.cache:
            self.cache.move_to_end(i); return self.cache[i]
        cv2=self.cv2; cv2.setRNGSeed(42+int(i))
        raw=[]
        for c in (0,1):
            path=self.runtime/f"cam{c}"/"data"/f"{int(self.ts[i])}.png"
            im=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
            assert im is not None and im.shape==(512,512) and im.dtype==np.uint16,path
            raw.append(im)
        # Pair-shared 16-bit to 8-bit conversion preserves stereo intensity convention.
        values=np.concatenate([raw[j][self.mask[j]>0] for j in (0,1)])
        lo,hi=np.percentile(values,[1,99])
        if hi<=lo: hi=lo+1
        ims=[np.clip((x.astype(np.float32)-lo)*255/(hi-lo),0,255).astype(np.uint8) for x in raw]
        px=[]; uv=[]; desc=[]
        for j in (0,1):
            kp,d=self.orb.detectAndCompute(ims[j],self.mask[j])
            if d is None:
                px.append(np.empty((0,2))); uv.append(np.empty((0,2))); desc.append(np.empty((0,32),np.uint8))
                continue
            a=np.array([x.pt for x in kp],float)
            v,good=virtual_points(a,self.cal[j],cv2)
            px.append(a[good]); uv.append(v[good]); desc.append(np.ascontiguousarray(d[good]))
        matches=mutual(desc[0],desc[1],self.bf)
        ia,ib=matches[:,0],matches[:,1]
        X,good=stereo_xyz(uv[0][ia],uv[1][ib],self.base)
        ids=ia[good]
        frame=dict(uv=uv[0],raw_px=px[0],desc=desc[0],X=X,
                   landmark_desc=desc[0][ids],landmark_px=px[0][ids],
                   raw_matches=len(matches),count0=len(uv[0]),count1=len(uv[1]))
        self.cache[i]=frame
        while len(self.cache)>5: self.cache.popitem(last=False)
        return frame

# 3. Temporal 3D-to-2D matching + solvePnPRansac.
# Input object coordinates are in the old RECTIFIED camera frame.
# OpenCV returns T_Cnew_Cold. Its inverse is used when composing world poses.
def solve_motion(X,uv,dt,cv2,seed):
    n=len(X); info=dict(matches=n,inliers=0,ratio=0.,median_px=np.nan)
    if n<CFG["pnp_min_inliers"]: return None,info,np.empty(0,int)
    X=np.ascontiguousarray(X,np.float64); uv=np.ascontiguousarray(uv,np.float64)
    cv2.setRNGSeed(int(seed))
    ok,rv,tv,idx=cv2.solvePnPRansac(X,uv,K_V,None,flags=cv2.SOLVEPNP_EPNP,
                   iterationsCount=CFG["pnp_iterations"],reprojectionError=CFG["pnp_px"],confidence=.999)
    if not ok or idx is None: return None,info,np.empty(0,int)
    idx=idx.ravel()
    if len(idx)<CFG["pnp_min_inliers"]: return None,info,idx
    try:
        rv,tv=cv2.solvePnPRefineLM(X[idx],uv[idx],K_V,None,rv,tv)
    except cv2.error:
        return None,info,idx
    T=rigid(cv2.Rodrigues(rv)[0],tv)
    if not np.isfinite(T).all(): return None,info,np.empty(0,int)
    moved=(T[:3,:3]@X.T).T+T[:3,3]
    err=np.full(n,np.inf)
    front=moved[:,2]>.05
    err[front]=np.linalg.norm(project(moved[front])-uv[front],axis=1)
    idx=np.flatnonzero(front&(err<=CFG["pnp_px"]))
    info.update(inliers=len(idx),ratio=float(len(idx)/n),median_px=float(np.median(err[idx])) if len(idx) else np.nan)
    if len(idx)<CFG["pnp_min_inliers"] or info["ratio"]<CFG["pnp_min_ratio"]:
        return None,info,idx
    # Reject nearly collinear feature support and gross implausible jumps.
    if np.min(np.ptp(uv[idx],axis=0))<25.: return None,info,idx
    if np.linalg.svd(X[idx]-X[idx].mean(0),compute_uv=False)[1]<.04: return None,info,idx
    if np.linalg.norm(T[:3,3])>max(.10,CFG["max_speed_m_s"]*dt): return None,info,idx
    if angle(T)>max(.12,CFG["max_angular_rad_s"]*dt): return None,info,idx
    return T,info,idx

def track(ref,cur,dt,reader,seed):
    m=mutual(ref["landmark_desc"],cur["desc"],reader.bf)
    return solve_motion(ref["X"][m[:,0]],cur["uv"][m[:,1]],dt,reader.cv2,seed)

def opencv_tests(cal,B,cv2):
    # Test native fisheye projection of known scene -> same virtual stereo coordinates.
    rng=np.random.default_rng(41)
    X=rng.uniform([-.7,-.6,1.],[.7,.6,4.],size=(120,3))
    v=[]
    for j in (0,1):
        K,D,R=cal[j]
        xx=(R.T@(X-np.array([j*B,0,0])).T).T
        assert (xx[:,2]>0).all()
        raw,_=cv2.fisheye.projectPoints(xx.reshape(-1,1,3),np.zeros(3),np.zeros(3),K,D)
        uv,good=virtual_points(raw.reshape(-1,2),cal[j],cv2)
        assert good.all()
        v.append(uv)
    Y,keep=stereo_xyz(v[0],v[1],B)
    assert keep.all() and np.allclose(Y,X,atol=1e-6)
    T=rigid(Rotation.from_euler("xyz",[.02,-.04,.05]).as_matrix(),[.06,-.02,.03])
    uv=project((T[:3,:3]@X.T).T+T[:3,3])
    uv[:24]+=rng.uniform(40,80,(24,2))
    result,info,_=solve_motion(Y,uv,.05,cv2,12)
    assert result is not None and np.allclose(result,T,atol=1e-5),info
    print("OpenCV fisheye virtual coordinates / stereo / PnP outlier test: PASS")

# 4. Checkpoint/resume. A missing tracking connection never creates a fake motion.
# Separate local segments if recovery from previously verified anchors is impossible.
def empty_state(n):
    return dict(pose=np.full((n,4,4),np.nan),edge=np.full((n,4,4),np.nan),
                ref=np.full(n,-1,int),segment=np.full(n,-1,int),
                status=np.full(n,"pending",dtype="U20"),features=np.zeros(n,int),
                stereo_matches=np.zeros(n,int),landmarks=np.zeros(n,int),
                matches=np.zeros(n,int),inliers=np.zeros(n,int),ratio=np.full(n,np.nan),
                residual=np.full(n,np.nan),elapsed_ms=np.full(n,np.nan))

def vo(timestamps,reader,checkpoint,identity):
    n=len(timestamps); state=empty_state(n); done=0
    active=recent=last_good=seg=-1
    if checkpoint.exists():
        with np.load(checkpoint,allow_pickle=False) as saved:
            assert str(saved["identity"].item())==identity,"Checkpoint does not match configuration/data"
            done=int(saved["done"]); assert 0<=done<=n
            active,recent,last_good,seg=map(int,saved["control"])
            for k in state:
                assert saved[k].shape==state[k].shape; state[k]=saved[k].copy()
        print(f"Resumed {done}/{n} frames from checkpoint",flush=True)
    def save(done):
        atomic_npz(checkpoint,identity=np.array(identity),done=np.array(done),
                   control=np.array([active,recent,last_good,seg]),**state)
    for i in range(done,n):
        start=time.perf_counter()
        cur=reader.get(i); nl=len(cur["X"])
        state["features"][i]=cur["count0"]; state["stereo_matches"][i]=cur["raw_matches"]; state["landmarks"][i]=nl
        success=False
        candidates=list(dict.fromkeys([active,recent]))
        candidates=[j for j in candidates if j>=0 and i-j<=CFG["max_ref_age"] and state["segment"][j]==seg]
        best=dict(matches=0,inliers=0,ratio=0.,median_px=np.nan)
        for attempt,j in enumerate(candidates):
            dt=(int(timestamps[i])-int(timestamps[j]))*1e-9
            T,info,idx=track(reader.get(j),cur,dt,reader,42+i*3+attempt)
            if info["inliers"]>best["inliers"] or info["matches"]>best["matches"]: best=info
            if T is None: continue
            state["edge"][i]=T
            state["pose"][i]=state["pose"][j]@inverse(T)
            state["segment"][i]=seg; state["ref"][i]=j
            state["status"][i]="tracked"; last_good=i
            best=info; success=True
            if nl>=CFG["min_landmarks"]:
                recent=i
                if j!=active or i-active>=CFG["anchor_every"] or info["inliers"]<50 or np.linalg.norm(T[:3,3])>.20 or angle(T)>.15:
                    active=i
            break
        state["matches"][i]=best["matches"]; state["inliers"][i]=best["inliers"]
        state["ratio"][i]=best["ratio"]; state["residual"][i]=best["median_px"]
        if not success:
            if (last_good<0 or i-last_good>CFG["max_gap_frames"]) and nl>=CFG["min_landmarks"]:
                seg+=1
                state["pose"][i]=np.eye(4); state["segment"][i]=seg
                state["status"][i]="origin"; active=recent=last_good=i
            else:
                state["status"][i]="untracked"
        state["elapsed_ms"][i]=(time.perf_counter()-start)*1000
        if (i+1)%CFG["checkpoint_every"]==0 or i+1==n:
            save(i+1)
            tracked=np.count_nonzero(state["status"][:i+1]=="tracked")
            print(f"Frames {i+1}/{n} | tracked {tracked} | segments {seg+1} | checkpoint saved",flush=True)
    return state

def summarize(x):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    if not len(x): return None
    return dict(mean=float(x.mean()),median=float(np.median(x)),rmse=float(np.sqrt(np.mean(x*x))),
                p90=float(np.percentile(x,90)),max=float(x.max()))

# 5. Evaluation only. No GT is loaded in the estimator above.
def evaluate(ts,pose_I,seg,primary,gt_p,gt_q,gt_valid):
    mask=(seg==primary)&gt_valid
    ids=np.flatnonzero(mask)
    aligned=np.full_like(pose_I,np.nan)
    errors=np.full(len(ts),np.nan)
    if len(ids)<3: return aligned,errors,None
    try: A=align_se3(pose_I[ids,:3,3],gt_p[ids])
    except AssertionError: return aligned,errors,None
    valid=seg==primary
    aligned[valid]=A@pose_I[valid]
    errors[ids]=np.linalg.norm(aligned[ids,:3,3]-gt_p[ids],axis=1)
    gtT=np.full_like(pose_I,np.nan)
    gtT[ids]=np.eye(4)
    gtT[ids,:3,:3]=Rotation.from_quat(gt_q[ids][:,[1,2,3,0]]).as_matrix()
    gtT[ids,:3,3]=gt_p[ids]
    # 1-second relative pose metric, same timestamp pairs; no interpolation across GT gaps.
    rpe_t=[];rpe_r=[]
    for i in ids:
        j=i+20
        if j>=len(ts) or not mask[j] or not .9<=(int(ts[j])-int(ts[i]))*1e-9<=1.1: continue
        Dg=inverse(gtT[i])@gtT[j]; De=inverse(pose_I[i])@pose_I[j]
        E=inverse(Dg)@De; rpe_t.append(np.linalg.norm(E[:3,3])); rpe_r.append(np.degrees(angle(E)))
    adj=np.flatnonzero(mask[:-1]&mask[1:])
    l_est=np.linalg.norm(pose_I[adj+1,:3,3]-pose_I[adj,:3,3],axis=1).sum()
    l_gt=np.linalg.norm(gt_p[adj+1]-gt_p[adj],axis=1).sum()
    stat=dict(alignment="SE3 positions only, scale fixed 1; evaluation only",
        matched_reference_frames=len(ids),ate_position_m=summarize(errors[ids]),
        rpe_approx_1s_pairs=len(rpe_t),rpe_translation_m=summarize(rpe_t),
        rpe_rotation_deg=summarize(rpe_r),matched_adjacent_pairs=len(adj),
        matched_estimated_path_length_m=float(l_est),matched_reference_path_length_m=float(l_gt),
        T_reference_estimated_world=A.tolist())
    return aligned,errors,stat

def verify_runtime(root,out,stage_a):
    runtime=Path(stage_a["runtime"])
    manifest=json.loads((out/"acquisition_manifest.json").read_text())
    assert manifest["archive_sha256"]==ARCHIVE_SHA and len(manifest["files"])==stage_a["files"]
    # Verify the original stereo file identities before use; all files if restoring.
    def complete():
        return all((runtime/n).is_file() and (runtime/n).stat().st_size==v["size"]
                   and sha(runtime/n)==v["sha256"] for n,v in manifest["files"].items())
    if not complete():
        print("Restoring runtime from persistent verified TAR...",flush=True)
        script=root/"scripts"/"07A_tum_vi_acquisition.py"
        assert sha(script)==ACQUISITION_SHA and sha(Path(stage_a["archive"]))==ARCHIVE_SHA
        old=runpy.run_path(str(script))
        old["extract_mav"](Path(stage_a["archive"]),runtime,ARCHIVE_SHA,out/"acquisition_manifest.json")
        assert complete()
    return runtime

def main():
    from google.colab import drive
    import cv2
    import matplotlib.pyplot as plt
    drive.mount("/content/drive")
    cv2.setNumThreads(2)
    numerical_tests()
    root=Path("/content/drive/MyDrive/SpatialSense")
    out=root/"outputs"/"tum_vi"/SEQ
    syn=out/"synchronization"; dst=out/"stereo_vo"
    dst.mkdir(parents=True,exist_ok=True)
    sa=json.loads((out/"stage07a_status.json").read_text())
    sb=json.loads((syn/"stage07b_status.json").read_text())
    assert sa["stage_07A"]=="CHECKS_PASS" and sb["stage_07B"]=="CHECKS_PASS"
    assert sa["archive_sha256"]==sb["archive_sha256"]==ARCHIVE_SHA
    assert sb["sequence"]==SEQ and sb["geometric_quality_gate"] and sb["synchronization_gate"]
    rt=verify_runtime(root,out,sa)
    print("Input archive/runtime/07B checks: PASS",flush=True)
    with np.load(syn/"camera_imu_windows.npz",allow_pickle=False) as d:
        ts=d["camera_t_ns"].copy() # timestamps only, not the IMU values
    assert ts.dtype==np.int64 and len(ts)==sb["camera_frames"] and np.all(np.diff(ts)>0)
    cal=json.loads((out/"calibration_reference.json").read_text())
    with np.load(syn/"rectification.npz",allow_pickle=False) as rect:
        cams,B,C=read_calibration(cal,rect)
    opencv_tests(cams,B,cv2)
    identity=hashlib.sha256(json.dumps({"archive":ARCHIVE_SHA,"config":CFG,
         "rectification_sha":sha(syn/"rectification.npz"),"calibration_sha":sha(out/"calibration_reference.json"),
         "timestamp_sha":hashlib.sha256(ts.tobytes()).hexdigest(),
         "script_sha":sha(Path(__file__)),"opencv":cv2.__version__},sort_keys=True).encode()).hexdigest()
    reader=FrameReader(rt,ts,cams,B,cv2)
    atomic_json(dst/"vo_config.json",{"identity":identity,"config":CFG,"baseline_m":B,
                "coordinate_scale_note":"virtual F=200 multiplies calibrated normalized rays; not change to optical calibration",
                "T_Crect_I":C.tolist(),"measurement_convention":"T_current_reference maps reference coordinates to current"})
    st=vo(ts,reader,dst/"vo_checkpoint.npz",identity)
    seg=st["segment"]; valid=seg>=0
    tracked=st["status"]=="tracked"
    poses_I=np.full_like(st["pose"],np.nan)
    poses_I[valid]=st["pose"][valid]@C
    edges_I=np.full_like(st["edge"],np.nan)
    edges_I[tracked]=inverse(C)@st["edge"][tracked]@C
    for i in np.flatnonzero(tracked):
        assert 0<=st["ref"][i]<i and seg[st["ref"][i]]==seg[i]
        assert np.allclose(poses_I[st["ref"][i]]@inverse(edges_I[i]),poses_I[i],atol=1e-7)
    # Freeze visual measurements BEFORE reading reference.
    vofile=dst/"visual_measurements.npz"
    atomic_npz(vofile,t_ns=ts,T_W_Crect=st["pose"],T_W_I=poses_I,
               T_Ccur_Cref=st["edge"],T_Icur_Iref=edges_I,reference_index=st["ref"],
               segment=seg,status=st["status"],inlier_count=st["inliers"],
               matched_count=st["matches"],inlier_ratio=st["ratio"],median_virtual_reprojection_px=st["residual"],
               stereo_landmarks=st["landmarks"],T_Crect_I=C)
    visual_sha=sha(vofile)
    groups,counts=np.unique(seg[valid],return_counts=True)
    primary=int(groups[np.argmax(counts)]) if len(groups) else -1
    primary_mask=(seg==primary)&valid
    # Ground truth can only enter this evaluation section.
    with np.load(syn/"reference_evaluation_only.npz",allow_pickle=False) as g:
        assert np.array_equal(ts,g["camera_t_ns"])
        gp,gq,gv=g["position_m"],g["quaternion_wxyz"],g["valid"]
    assert np.isfinite(gp[gv]).all() and np.isfinite(gq[gv]).all()
    aligned,errors,evaluation=evaluate(ts,poses_I,seg,primary,gp,gq,gv) if len(groups) else (np.full_like(poses_I,np.nan),np.full(len(ts),np.nan),None)
    reproj=summarize(st["residual"][tracked])
    quality=bool(primary_mask.mean()>=CFG["primary_min_coverage"] and reproj is not None
                 and reproj["median"]<=CFG["pnp_px"] and evaluation is not None and evaluation["matched_reference_frames"]>=100)
    tab=pd.DataFrame(dict(t_ns=ts,relative_time_s=(ts-ts[0])*1e-9,segment=seg,status=st["status"],
        reference_index=st["ref"],features=st["features"],stereo_matches=st["stereo_matches"],
        stereo_landmarks=st["landmarks"],temporal_matches=st["matches"],inliers=st["inliers"],
        inlier_ratio=st["ratio"],median_virtual_reprojection_px=st["residual"],processing_ms=st["elapsed_ms"],
        reference_valid=gv,primary_segment=primary_mask,position_error_m=errors))
    for i,c in enumerate("xyz"):
        tab[f"estimated_I_{c}_m"]=poses_I[:,i,3]; tab[f"aligned_I_{c}_m"]=aligned[:,i,3]
        tab[f"reference_{c}_m"]=np.where(gv,gp[:,i],np.nan)
    tab.to_csv(dst/"vo_frames.csv",index=False)
    atomic_npz(dst/"evaluation_only.npz",t_ns=ts,primary_mask=primary_mask,reference_valid=gv,
               aligned_T_W_I=aligned,reference_position=gp,position_error_m=errors)
    report=dict(stage_07C="CHECKS_PASS" if quality else "REVIEW_REQUIRED",dataset="TUM VI",sequence=SEQ,
              archive_sha256=ARCHIVE_SHA,visual_measurements_sha256=visual_sha,
              camera_frames=len(ts),tracked_frames=int(tracked.sum()),origin_frames=int((st["status"]=="origin").sum()),
              untracked_frames=int((~valid).sum()),segments={str(k):int(v) for k,v in zip(groups,counts)},
              primary_segment=primary,primary_coverage_pct=float(primary_mask.mean()*100),baseline_m=B,
              stereo_landmarks=summarize(st["landmarks"]),pnp_inliers=summarize(st["inliers"][tracked]),
              median_per_frame_pnp_virtual_residual_px=reproj,frame_processing_ms=summarize(st["elapsed_ms"]),
              evaluation=evaluation,reference_used_for_estimation=False,imu_values_used_for_estimation=False,
              no_loop_closure=True,quality_gate=quality,
              verified_at_utc=datetime.now(timezone.utc).isoformat())
    atomic_json(dst/"stage07c_status.json",report)
    print(json.dumps(report,indent=2))
    # Visualize primary only; disconnected segments never joined.
    gtplot=np.where(gv[:,None],gp,np.nan)
    est=aligned[:,:3,3]
    fig=plt.figure(figsize=(13,9))
    ax=fig.add_subplot(221,projection="3d")
    ax.plot(*gtplot.T,label="Reference",color="black",lw=1)
    ax.plot(*est.T,label="Stereo VO (SE3 aligned)",color="tab:orange",lw=1)
    ax.set(xlabel="X (m)",ylabel="Y (m)",zlabel="Z (m)",title="Trajectory - evaluation alignment only"); ax.legend()
    ax=fig.add_subplot(222)
    ax.plot(gtplot[:,0],gtplot[:,1],label="Reference",color="black",lw=1)
    ax.plot(est[:,0],est[:,1],label="Stereo VO",color="tab:orange",lw=1)
    ax.set(xlabel="X (m)",ylabel="Y (m)",title="XY trajectory"); ax.axis("equal"); ax.legend(); ax.grid()
    ax=fig.add_subplot(223); ax.plot(tab.relative_time_s,errors,lw=.8); ax.set(xlabel="Time (s)",ylabel="Error (m)",title="Absolute position error (valid matches)")
    ax=fig.add_subplot(224); ax.plot(tab.relative_time_s,st["landmarks"],lw=.5,label="Stereo landmarks")
    ax.plot(tab.relative_time_s,np.where(tracked,st["inliers"],np.nan),lw=.5,label="PnP inliers")
    ax.set(xlabel="Time (s)",ylabel="Count",title="Tracking support"); ax.legend()
    fig.tight_layout();fig.savefig(dst/"vo_evaluation.png",dpi=160);plt.show()
    fig,ax=plt.subplots(2,1,figsize=(13,6),sharex=True)
    ax[0].plot(tab.relative_time_s,st["residual"],lw=.6);ax[0].set(ylabel="Virtual pixels",title="PnP inlier residual (conditional)")
    ax[1].plot(tab.relative_time_s,primary_mask.astype(int),label="Connected primary segment")
    ax[1].plot(tab.relative_time_s,gv.astype(int)*.85,label="Reference available",alpha=.7)
    ax[1].set(xlabel="Time (s)",yticks=[0,1],ylabel="Availability");ax[1].legend()
    fig.tight_layout();fig.savefig(dst/"vo_tracking_quality.png",dpi=150);plt.show()
    print("STAGE 07C TUM VI CHECKS: "+("PASS" if quality else "REVIEW REQUIRED"))

if __name__=="__main__":
    main()
