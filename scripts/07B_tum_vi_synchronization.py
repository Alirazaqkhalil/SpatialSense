"""SpatialSense 07B — temporal association and calibrated stereo rectification.
Execute in Colab; no training, no network download, no state estimation.
All timestamps are integer nanoseconds; GT is exported separately for evaluation.
"""
from pathlib import Path
import hashlib, json, runpy, time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

SEQ = "room4_512_16"
EXPECTED_ARCHIVE = "2c3633407693988cf24faef5f874cba08bbc3c2d2ec1168c86b6da55ae9f2e68"
ACQUISITION_SHA = "7e3b7c8e1fe205c7d9595a5056e49740283fed341100c688699be03246901e97"
GT_MAX_GAP_NS = 25_000_000  # predeclared: about 3 nominal MoCap periods
IMU_MAX_GAP_NS = 10_000_000 # 2 nominal IMU periods
BALANCE = 0.0
N_STEREO_CHECKS = 36

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()

def atomic_json(path, value):
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)

def atomic_npz(path, **values):
    tmp = path.with_suffix(".npz.part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **values)
    tmp.replace(path)

def times_from(table):
    t = pd.to_numeric(table.iloc[:, 0], errors="raise")
    assert pd.api.types.is_integer_dtype(t), "Timestamp must be integer ns"
    t = t.to_numpy(np.int64)
    assert len(t) > 1 and (np.diff(t) > 0).all()
    return t

# 1. Build IMU windows, [camera_t[i], camera_t[i+1]].
# Exact IMU samples are never shifted. Interpolate only boundary samples.
def linear_at(t, values, x):
    j = np.searchsorted(t, x)
    assert t[0] <= x <= t[-1], "Extrapolation prohibited"
    if j < len(t) and t[j] == x:
        return values[j].copy()
    a = (int(x) - int(t[j-1])) / (int(t[j]) - int(t[j-1]))
    return (1-a)*values[j-1] + a*values[j]

def imu_windows(cam_t, imu_t, imu):
    assert cam_t[0] >= imu_t[0] and cam_t[-1] <= imu_t[-1]
    assert np.diff(imu_t).max() <= IMU_MAX_GAP_NS, "IMU gap exceeds limit"
    blocks, values, offsets, counts = [], [], [0], []
    for a, b in zip(cam_t[:-1], cam_t[1:]):
        j = np.searchsorted(imu_t, a, side="right")
        k = np.searchsorted(imu_t, b, side="left")
        ts = np.r_[a, imu_t[j:k], b].astype(np.int64)
        v = np.vstack([linear_at(imu_t, imu, a), imu[j:k],
                       linear_at(imu_t, imu, b)])
        assert (np.diff(ts) > 0).all()
        assert int(np.diff(ts).sum()) == int(b)-int(a)
        blocks.append(ts); values.append(v)
        counts.append(k-j); offsets.append(offsets[-1]+len(ts))
    return np.concatenate(blocks), np.vstack(values), np.array(offsets), np.array(counts)

# 2. Reference interpolation is for evaluation ONLY.
# Position linear, orientation SLERP; no extrapolation / interpolation across large gaps.
def reference_at_camera(cam_t, gt_t, pos, quat_wxyz):
    n = len(cam_t)
    out_p = np.full((n, 3), np.nan)
    out_q = np.full((n, 4), np.nan)
    valid = np.zeros(n, dtype=bool)
    gap = np.full(n, np.nan)
    reason = np.full(n, "outside_reference", dtype="U24")
    q = quat_wxyz / np.linalg.norm(quat_wxyz, axis=1, keepdims=True)
    for i, x in enumerate(cam_t):
        j = np.searchsorted(gt_t, x)
        if j < len(gt_t) and gt_t[j] == x:
            out_p[i], out_q[i], valid[i], gap[i], reason[i] = pos[j], q[j], True, 0, "exact"
        elif 0 < j < len(gt_t):
            dt = int(gt_t[j])-int(gt_t[j-1]); gap[i] = dt*1e-6
            if dt > GT_MAX_GAP_NS:
                reason[i] = "reference_gap"; continue
            a = (int(x)-int(gt_t[j-1]))/dt
            out_p[i] = (1-a)*pos[j-1] + a*pos[j]
            r = Rotation.from_quat(q[j-1:j+1, [1,2,3,0]])
            qq = Slerp([0.,1.], r)([a]).as_quat()[0]
            out_q[i] = qq[[3,0,1,2]]
            valid[i] = True; reason[i] = "interpolated"
    return out_p, out_q, valid, gap, reason

def self_test():
    # Use realistic large ns values to check integer precision.
    base = 1520531124177875537
    it = base + np.arange(7, dtype=np.int64)*5_000_000
    ct = base + np.array([2_000_000, 12_000_000, 22_000_000], dtype=np.int64)
    v = np.tile(np.arange(7)[:,None], (1,6)).astype(float)
    ts, m, offset, counts = imu_windows(ct, it, v)
    assert np.allclose(m[0], .4) and np.allclose(m[-1],4.4)
    assert np.array_equal(ts[offset[:-1]], ct[:-1])
    assert np.array_equal(ts[offset[1:]-1], ct[1:])
    assert np.array_equal(counts, [2,2])
    gt = base + np.array([0,10_000_000,50_000_000], dtype=np.int64)
    p,q,ok,g,r = reference_at_camera(base+np.array([-1,0,5_000_000,20_000_000,50_000_000]),
        gt, np.array([[0.,0,0],[2,0,0],[4,0,0]]), np.tile([1.,0,0,0], (3,1)))
    assert ok.tolist()==[False,True,True,False,True]
    assert p[2,0]==1 and r[3]=="reference_gap" and np.allclose(q[2], [1,0,0,0])
    print("Timestamp / IMU interpolation / reference-gap tests: PASS")

# 3. Rectify equidistant fisheye stereo and preserve its metric projection.
def make_rectification(cal, cv2):
    assert cal["camera_model"]=="pinhole" and cal["distortion_model"]=="equidistant"
    size = tuple(cal["resolution"])
    assert size==(512,512)
    def read(c):
        fx,fy,cx,cy = c["intrinsics"]
        return np.array([[fx,0,cx],[0,fy,cy],[0,0,1]],float), np.array(c["distortion_coeffs"],float), np.array(c["T_C_I"],float)
    K0,D0,T0 = read(cal["cam0"]); K1,D1,T1 = read(cal["cam1"])
    for T in (T0,T1):
        R = T[:3,:3]
        assert np.allclose(R.T@R,np.eye(3),atol=1e-7) and np.isclose(np.linalg.det(R),1)
        assert np.allclose(T[3],[0,0,0,1])
    rel = T1 @ np.linalg.inv(T0)
    assert np.allclose(rel,cal["T_C1_C0"],atol=1e-8)
    R0,R1,P0,P1,Q = cv2.fisheye.stereoRectify(
        K0,D0,K1,D1,size,rel[:3,:3],rel[:3,3],
        flags=cv2.fisheye.CALIB_ZERO_DISPARITY,newImageSize=size,balance=BALANCE,fov_scale=1.)
    baseline = -P1[0,3]/P1[0,0]
    assert baseline>0 and np.isclose(baseline,np.linalg.norm(rel[:3,3]),atol=1e-6)
    assert np.allclose(P0[:3,:3],P1[:3,:3],atol=1e-6)
    assert np.isfinite(Q).all()
    maps=[]; masks=[]
    for K,D,R,P in [(K0,D0,R0,P0),(K1,D1,R1,P1)]:
        x,y = cv2.fisheye.initUndistortRectifyMap(K,D,R,P[:3,:3],size,cv2.CV_32FC1)
        mask = ((x>=1)&(x<size[0]-2)&(y>=1)&(y<size[1]-2)).astype(np.uint8)*255
        mask = cv2.erode(mask,np.ones((15,15),np.uint8))
        assert np.count_nonzero(mask)>0.3*mask.size
        maps.append((x,y)); masks.append(mask)
    # Synthetic known 3D points project through raw fisheye then rectify.
    X = np.array([[x,y,z] for x in [-.3,0,.3] for y in [-.2,0,.2] for z in [1.,2.,4.]],float)
    X1 = (rel[:3,:3]@X.T).T + rel[:3,3]
    def project_and_rectify(X,K,D,R,P):
        uv,_ = cv2.fisheye.projectPoints(X.reshape(-1,1,3),np.zeros(3),np.zeros(3),K,D)
        return cv2.fisheye.undistortPoints(uv,K,D,R=R,P=P[:3,:3]).reshape(-1,2)
    a = project_and_rectify(X,K0,D0,R0,P0)
    b = project_and_rectify(X1,K1,D1,R1,P1)
    disp = a[:,0]-b[:,0]
    assert np.max(np.abs(a[:,1]-b[:,1]))<1e-5
    assert np.all(disp>0)
    z = (R0@X.T).T[:,2]
    assert np.allclose(P0[0,0]*baseline/disp,z,atol=1e-6)
    Tr = T0.copy(); Tr[:3] = R0@T0[:3]
    return dict(R0=R0,R1=R1,P0=P0,P1=P1,Q=Q,T_C0rect_I=Tr,
        baseline_m=float(baseline),map0_x=maps[0][0],map0_y=maps[0][1],
        map1_x=maps[1][0],map1_y=maps[1][1],mask0=masks[0],mask1=masks[1])

def load_pair(runtime,t,rect,cv2):
    imgs=[]
    for i in (0,1):
        p = runtime/f"cam{i}"/"data"/f"{int(t)}.png"
        a = cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
        assert a is not None and a.dtype==np.uint16 and a.shape==(512,512),p
        imgs.append(cv2.remap(a,rect[f"map{i}_x"],rect[f"map{i}_y"],cv2.INTER_LINEAR))
    # Shared intensity conversion: no independent per-camera normalization.
    vals=np.concatenate([a[rect[f"mask{i}"]>0].ravel() for i,a in enumerate(imgs)])
    lo,hi = np.percentile(vals,[1,99])
    assert hi>lo
    return [np.clip((a.astype(np.float32)-lo)*255/(hi-lo),0,255).astype(np.uint8) for a in imgs]

def stereo_match(imgs,rect,cv2,orb,bf):
    kp0,d0=orb.detectAndCompute(imgs[0],rect["mask0"])
    kp1,d1=orb.detectAndCompute(imgs[1],rect["mask1"])
    if d0 is None or d1 is None or min(len(d0),len(d1))<2:
        return len(kp0),len(kp1),np.empty((0,2)),np.empty((0,2))
    def ratio(x,y):
        return {m.queryIdx:m.trainIdx for pair in bf.knnMatch(x,y,k=2)
                if len(pair)==2 for m,n in [pair] if m.distance<.75*n.distance}
    fw,rev=ratio(d0,d1),ratio(d1,d0)
    pairs=[(a,b) for a,b in fw.items() if rev.get(b)==a]
    # No epipolar or disparity prefilter: otherwise the validation becomes circular.
    a=np.array([kp0[i].pt for i,j in pairs],float).reshape(-1,2)
    b=np.array([kp1[j].pt for i,j in pairs],float).reshape(-1,2)
    return len(kp0),len(kp1),a,b

def main():
    from google.colab import drive
    import cv2
    import matplotlib.pyplot as plt
    drive.mount("/content/drive")
    self_test()
    root=Path("/content/drive/MyDrive/SpatialSense")
    out=root/"outputs"/"tum_vi"/SEQ
    dst=out/"synchronization"; dst.mkdir(parents=True,exist_ok=True)
    stage=json.loads((out/"stage07a_status.json").read_text())
    assert stage["stage_07A"]=="CHECKS_PASS" and stage["archive_sha256"]==EXPECTED_ARCHIVE
    assert stage["sequence"]==SEQ and stage["official_md5"]=="PASS"
    runtime=Path(stage["runtime"])
    manifest=json.loads((out/"acquisition_manifest.json").read_text())
    assert manifest["archive_sha256"]==EXPECTED_ARCHIVE and len(manifest["files"])==stage["files"]
    # Verify all local bytes or restore from the known persistent archive.
    def complete():
        return all((runtime/n).is_file() and (runtime/n).stat().st_size==x["size"]
                   and digest(runtime/n)==x["sha256"] for n,x in manifest["files"].items())
    if not complete():
        print("Restoring runtime data from verified Drive TAR...",flush=True)
        script=root/"scripts"/"07A_tum_vi_acquisition.py"
        assert digest(script)==ACQUISITION_SHA and digest(Path(stage["archive"]))==EXPECTED_ARCHIVE
        old=runpy.run_path(str(script))
        old["extract_mav"](Path(stage["archive"]),runtime,EXPECTED_ARCHIVE,out/"acquisition_manifest.json")
        assert complete()
    print("Stage 07A cache identity: PASS",flush=True)

    tab={s:pd.read_csv(runtime/s/"data.csv") for s in ["cam0","cam1","imu0","mocap0"]}
    ts={s:times_from(d) for s,d in tab.items()}
    stereo=np.intersect1d(ts["cam0"],ts["cam1"])
    assert len(stereo)==stage["stereo_exact_pairs"]
    it=ts["imu0"]
    cam=stereo[(stereo>=it[0])&(stereo<=it[-1])]
    assert len(cam)>0.99*len(stereo), "Insufficient camera-IMU overlap"
    im=tab["imu0"].iloc[:,1:7].to_numpy(float)
    assert im.shape==(len(it),6) and np.isfinite(im).all()
    imu_t,imu_v,offsets,counts=imu_windows(cam,it,im)
    atomic_npz(dst/"camera_imu_windows.npz",camera_t_ns=cam,imu_t_ns=imu_t,
        imu_values=imu_v,offsets=offsets,imu_columns=np.array(["wx","wy","wz","ax","ay","az"]))
    gt=tab["mocap0"].iloc[:,1:8].to_numpy(float)
    assert np.isfinite(gt).all() and np.allclose(np.linalg.norm(gt[:,3:],axis=1),1,atol=.02)
    p,q,valid,gap,reason=reference_at_camera(cam,ts["mocap0"],gt[:,:3],gt[:,3:])
    atomic_npz(dst/"reference_evaluation_only.npz",camera_t_ns=cam,position_m=p,
        quaternion_wxyz=q,valid=valid,bracket_gap_ms=gap,reason=reason)
    print(f"Camera frames: {len(cam)} | IMU windows: {len(counts)} | median interior samples: {np.median(counts):.0f}")
    print(f"Reference valid: {valid.sum()}/{len(valid)}",flush=True)

    cal=json.loads((out/"calibration_reference.json").read_text())
    rect=make_rectification(cal,cv2)
    atomic_npz(dst/"rectification.npz",**rect)
    print("Synthetic rectified epipolar / metric depth tests: PASS")
    cv2.setRNGSeed(42)
    orb=cv2.ORB_create(nfeatures=2200,fastThreshold=12)
    bf=cv2.BFMatcher(cv2.NORM_HAMMING)
    rows=[]; all_res=[]; all_disp=[]; previews=[]
    check_ids=np.unique(np.linspace(0,len(cam)-1,N_STEREO_CHECKS,dtype=int))
    for n,i in enumerate(check_ids):
        start=time.perf_counter()
        imgs=load_pair(runtime,cam[i],rect,cv2)
        k0,k1,a,b=stereo_match(imgs,rect,cv2,orb,bf)
        dy=np.abs(a[:,1]-b[:,1]); disp=a[:,0]-b[:,0]
        all_res.extend(dy.tolist()); all_disp.extend(disp.tolist())
        rows.append(dict(camera_t_ns=int(cam[i]),camera_index=int(i),keypoints0=k0,keypoints1=k1,
            mutual_ratio_matches=len(a),median_vertical_px=float(np.median(dy)) if len(a) else np.nan,
            fraction_le_2px=float(np.mean(dy<=2)) if len(a) else np.nan,
            positive_disparity_fraction=float(np.mean(disp>0)) if len(a) else np.nan,
            elapsed_ms=(time.perf_counter()-start)*1000))
        if n in (0,len(check_ids)//2,len(check_ids)-1): previews.append((i,imgs,a,b))
        if (n+1)%6==0 or n+1==len(check_ids): print(f"Stereo check: {n+1}/{len(check_ids)}",flush=True)
    df=pd.DataFrame(rows); df.to_csv(dst/"stereo_alignment.csv",index=False)
    rr=np.array(all_res); dd=np.array(all_disp)
    adequate=float(np.mean(df.mutual_ratio_matches>=20))
    median=float(np.median(rr)) if len(rr) else None
    p90=float(np.percentile(rr,90)) if len(rr) else None
    within=float(np.mean(rr<=2)) if len(rr) else 0.
    positive=float(np.mean(dd>0)) if len(dd) else 0.
    # Predeclared practical check, not independently measured calibration RMSE.
    geom_ok=(len(rr)>=200 and adequate>=.75 and median is not None
             and median<=2. and within>=.70 and positive>=.75)
    sync_ok=bool(valid.mean()>=.90)
    report={"stage_07B":"CHECKS_PASS" if geom_ok and sync_ok else "REVIEW_REQUIRED",
        "dataset":"TUM VI","sequence":SEQ,"archive_sha256":EXPECTED_ARCHIVE,
        "camera_frames":len(cam),"imu_windows":len(counts),
        "imu_interior_samples":{"min":int(counts.min()),"median":float(np.median(counts)),"max":int(counts.max())},
        "imu_timestamp_max_gap_ms":float(np.diff(it).max()*1e-6),
        "reference_valid":int(valid.sum()),"reference_total":len(valid),
        "reference_valid_pct":float(100*valid.mean()),"reference_gap_limit_ms":GT_MAX_GAP_NS*1e-6,
        "reference_exclusion_reasons":{str(k):int(v) for k,v in zip(*np.unique(reason,return_counts=True))},
        "time_shift_applied_ns":0,"reference_used_for_estimation":False,
        "baseline_m":rect["baseline_m"],"rectified_fx":float(rect["P0"][0,0]),
        "rectification_balance":BALANCE,"stereo_frames_checked":len(check_ids),
        "mutual_descriptor_matches":len(rr),"frames_with_20_matches_fraction":adequate,
        "median_vertical_residual_px":median,"p90_vertical_residual_px":p90,
        "fraction_vertical_le_2px":within,"fraction_positive_disparity":positive,
        "geometric_quality_gate":geom_ok,"synchronization_gate":sync_ok,
        "metric":"descriptor-match vertical difference; NOT true reprojection error",
        "motion_estimation":"NOT_STARTED","verified_at_utc":datetime.now(timezone.utc).isoformat()}
    atomic_json(dst/"stage07b_status.json",report)
    print(json.dumps(report,indent=2))

    # Plots and previews: epipolar guides, descriptor matches, and reference availability.
    fig,axes=plt.subplots(len(previews),1,figsize=(13,4*len(previews)),squeeze=False)
    for ax,(i,imgs,a,b) in zip(axes[:,0],previews):
        joined=np.concatenate(imgs,axis=1)
        ax.imshow(joined,cmap="gray",vmin=0,vmax=255)
        for y in range(64,512,64): ax.axhline(y,color="cyan",alpha=.3,lw=.6)
        for x,y in zip(a[::max(1,len(a)//30)],b[::max(1,len(b)//30)]):
            color="lime" if abs(x[1]-y[1])<=2 else "tomato"
            ax.plot([x[0],y[0]+512],[x[1],y[1]],color=color,lw=.5,alpha=.7)
        ax.set_title(f"Rectified stereo | frame {i} | all-match residual check"); ax.axis("off")
    fig.tight_layout(); fig.savefig(dst/"rectified_stereo_preview.png",dpi=140); plt.show()
    fig,ax=plt.subplots(2,2,figsize=(12,7))
    ax[0,0].hist(counts,bins=np.arange(counts.min()-.5,counts.max()+1.5,1))
    ax[0,0].set(title="IMU measurements inside camera intervals",xlabel="Original interior samples")
    ax[0,1].plot((cam-cam[0])*1e-9,valid.astype(int),lw=.6)
    ax[0,1].set(title="Reference availability",xlabel="Time (s)",yticks=[0,1])
    ax[1,0].hist(rr,bins=60); ax[1,0].axvline(2,color="r",ls="--")
    ax[1,0].set(title="All mutual-match vertical residuals",xlabel="Pixels")
    ax[1,1].plot(df.camera_index,df.median_vertical_px,"o-",ms=3)
    ax[1,1].axhline(2,color="r",ls="--"); ax[1,1].set(title="Median per-frame residual",xlabel="Camera index",ylabel="Pixels")
    fig.tight_layout(); fig.savefig(dst/"synchronization_summary.png",dpi=150); plt.show()
    print("STAGE 07B TUM VI CHECKS: "+("PASS" if geom_ok and sync_ok else "REVIEW REQUIRED"))

if __name__=="__main__":
    main()
