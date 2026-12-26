"""SpatialSense 07C-R: targeted offline, camera-only cross-gap relocalization.
Reuses the frozen 07C visual estimates. Does not overwrite 07C or use GT
to select a bridge. Untracked frames remain missing. No full-sequence rerun.
"""
from pathlib import Path
import hashlib, json, runpy, time
from datetime import datetime, timezone
from collections import Counter
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

SEQ = "room4_512_16"
ARCHIVE_SHA = "2c3633407693988cf24faef5f874cba08bbc3c2d2ec1168c86b6da55ae9f2e68"
VO_SCRIPT_SHA = "2071f118a49f0b93189cbe79f5c83e963e35a5bd49058b344cf37eb8da3fe382"
FROZEN_VO_SHA = "0c2dbe6f030adbde6fcef3ff175359e51b271a7808ee109c92622302406d2afd"
CFG = dict(near_offsets=[0,1,2,4,8,12,20,30],wider_offsets=[40,60,80],
           max_interval_s=9.,minimum_inliers_each_direction=30,
           minimum_ratio=.40,max_median_virtual_px=2.5,
           max_cycle_translation_m=.15,max_cycle_rotation_deg=5.,
           consensus_translation_m=.20,consensus_rotation_deg=5.,
           min_consensus_pairs=4,min_distinct_frames_each_side=3,
           connected_coverage_target=.90)

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(4*1024**2),b""): h.update(block)
    return h.hexdigest()

def atomic_json(path,d):
    tmp=path.with_suffix(path.suffix+".part")
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False))
    tmp.replace(path)

def atomic_npz(path,**d):
    tmp=path.with_suffix(path.suffix+".part")
    with tmp.open("wb") as f: np.savez_compressed(f,**d)
    tmp.replace(path)

def rigid(R,t):
    T=np.eye(4); T[:3,:3]=R; T[:3,3]=t
    return T

def inv(T):
    r=T[:3,:3];return rigid(r.T,-r.T@T[:3,3])

def diff(A,B):
    E=inv(A)@B
    return float(np.linalg.norm(E[:3,3])),float(np.degrees(Rotation.from_matrix(E[:3,:3]).magnitude()))

def world_join(T_A_Ci,T_B_Cj,T_Cj_Ci):
    # C_i visible in disconnected world A; C_j visible in world B.
    # OpenCV PnP maps C_i coordinates to C_j. The bridge maps world B into A.
    return T_A_Ci@inv(T_Cj_Ci)@inv(T_B_Cj)

def accepts(info):
    return (info["inliers"]>=CFG["minimum_inliers_each_direction"]
            and info["ratio"]>=CFG["minimum_ratio"]
            and np.isfinite(info["median_px"])
            and info["median_px"]<=CFG["max_median_virtual_px"])

def consensus(candidates):
    """Return a measured medoid edge and its mutually consistent neighborhood.
    Reject a single match or cluster that only reuses one/two frames.
    No ground truth and no "best ATE" criterion.
    """
    if not candidates:return None,[]
    scores=[]
    for n,c in enumerate(candidates):
        neigh=[]
        for k,v in enumerate(candidates):
            tr,rot=diff(c["T_A_B"],v["T_A_B"])
            if tr<=CFG["consensus_translation_m"] and rot<=CFG["consensus_rotation_deg"]:
                neigh.append(k)
        pre=len({candidates[k]["i"] for k in neigh})
        post=len({candidates[k]["j"] for k in neigh})
        if len(neigh)<CFG["min_consensus_pairs"] or min(pre,post)<CFG["min_distinct_frames_each_side"]:
            continue
        # Prefer broad support, then smaller transform dispersion and strong bidirectional inliers.
        dispersion=sum(diff(c["T_A_B"],candidates[k]["T_A_B"])[0]/CFG["consensus_translation_m"]
                       +diff(c["T_A_B"],candidates[k]["T_A_B"])[1]/CFG["consensus_rotation_deg"] for k in neigh)
        scores.append(((min(pre,post),len(neigh),-dispersion/len(neigh),c["support"]),n,neigh))
    if not scores:return None,[]
    _,n,neigh=max(scores,key=lambda q:q[0])
    # Cluster support is not a loop-closure proof: if a second inconsistent
    # hypothesis has comparable coverage, abstain rather than choose it.
    chosen=candidates[n]
    for sc,k,alt in scores:
        if k==n:continue
        tr,ro=diff(chosen["T_A_B"],candidates[k]["T_A_B"])
        if (tr>2*CFG["consensus_translation_m"] or ro>2*CFG["consensus_rotation_deg"]) and len(alt)>=.8*len(neigh):
            return None,[]
    return chosen,neigh

def tests():
    rng=np.random.default_rng(42)
    A=rigid(Rotation.from_euler("xyz",[.2,-.1,.35]).as_matrix(),[.7,-.3,.4])
    pre=rigid(Rotation.from_euler("x",.1).as_matrix(),[.2,.4,.1])
    post=rigid(Rotation.from_euler("y",.4).as_matrix(),[.3,-.5,.6])
    measured=inv(A@post)@pre
    assert np.allclose(world_join(pre,post,measured),A)
    assert np.allclose(A@post,pre@inv(measured))
    candidates=[]
    for k in range(6):
        D=rigid(Rotation.from_rotvec(rng.normal(0,.006,3)).as_matrix(),rng.normal(0,.008,3))
        candidates.append(dict(i=k%3,j=10+k//2,T_A_B=A@D,support=50+k))
    candidates.append(dict(i=3,j=16,T_A_B=rigid(np.eye(3),[5,2,1]),support=999))
    selected,ids=consensus(candidates)
    assert selected is not None and len(ids)==6 and diff(A,selected["T_A_B"])[0]<.05
    assert consensus(candidates[:1])[0] is None
    ambiguous=[dict(c,T_A_B=c["T_A_B"]@rigid(np.eye(3),[2,0,0])) for c in candidates[:6]]
    assert consensus(candidates+ambiguous)[0] is None
    print("Cross-gap SE(3) direction / consensus / ambiguous-bridge rejection tests: PASS")

def report_info(info):
    r={}
    for k,v in info.items():
        if isinstance(v,(np.integer,int)):r[k]=int(v)
        elif isinstance(v,(np.floating,float)):r[k]=float(v) if np.isfinite(v) else None
        else:r[k]=v
    return r

def candidate_search(pre_ids,post_ids,ts,pose,reader,old):
    cache={}; tried=set(); rows=[]; candidates=[]
    def collect(offsets):
        pre=sorted({int(pre_ids[-1-o]) for o in offsets if o<len(pre_ids)},reverse=True)
        post=sorted({int(post_ids[o]) for o in offsets if o<len(post_ids)})
        print(f"Candidate windows: {len(pre)} before x {len(post)} after",flush=True)
        for i in pre+post:
            if i not in cache:cache[i]=reader.get(i)
        pairs=sorted([(i,j) for i in pre for j in post if (i,j) not in tried],key=lambda p:p[1]-p[0])
        for k,(i,j) in enumerate(pairs,1):
            tried.add((i,j))
            dt=(int(ts[j])-int(ts[i]))*1e-9
            row=dict(reference_index=i,current_index=j,dt_s=dt,decision="rejected",
                     f_matches=0,f_inliers=0,f_ratio=None,f_median_px=None,
                     r_matches=0,r_inliers=0,r_ratio=None,r_median_px=None,
                     cycle_translation_m=None,cycle_rotation_deg=None)
            rows.append(row)
            if not 0<dt<=CFG["max_interval_s"]:
                row["decision"]="outside_time_window"; continue
            F,fi,_=old["track"](cache[i],cache[j],dt,reader,123+i+j)
            fi=report_info(fi)
            for key in ("matches","inliers","ratio","median_px"):row["f_"+key]=fi.get(key)
            if F is None or not accepts({**fi,"median_px":float("nan") if fi["median_px"] is None else fi["median_px"]}):
                row["decision"]="forward_not_supported";continue
            R,ri,_=old["track"](cache[j],cache[i],dt,reader,123+i+j+1)
            ri=report_info(ri)
            for key in ("matches","inliers","ratio","median_px"):row["r_"+key]=ri.get(key)
            if R is None or not accepts({**ri,"median_px":float("nan") if ri["median_px"] is None else ri["median_px"]}):
                row["decision"]="reverse_not_supported";continue
            tr,ro=diff(np.eye(4),R@F)
            row["cycle_translation_m"],row["cycle_rotation_deg"]=tr,ro
            if tr>CFG["max_cycle_translation_m"] or ro>CFG["max_cycle_rotation_deg"]:
                row["decision"]="cycle_inconsistent";continue
            B=world_join(pose[i],pose[j],F)
            row["decision"]="cycle_pass"
            candidates.append(dict(i=i,j=j,T_Cj_Ci=F,T_A_B=B,
                                   support=min(fi["inliers"],ri["inliers"]),row=row))
            if len(tried)%16==0: print(f"Pair attempts: {len(tried)} | cycle-passing: {len(candidates)}",flush=True)
        print(f"Pair attempts: {len(tried)} | cycle-passing: {len(candidates)}",flush=True)
    collect(CFG["near_offsets"])
    chosen,neigh=consensus(candidates)
    if chosen is None:
        print("No unambiguous near-window cluster. Checking expanded local windows.",flush=True)
        collect(CFG["near_offsets"]+CFG["wider_offsets"])
        chosen,neigh=consensus(candidates)
    return chosen,neigh,candidates,rows

def main():
    from google.colab import drive
    import cv2
    import matplotlib.pyplot as plt
    drive.mount("/content/drive")
    cv2.setNumThreads(2)
    tests()
    root=Path("/content/drive/MyDrive/SpatialSense")
    out=root/"outputs"/"tum_vi"/SEQ
    syn=out/"synchronization"; ori=out/"stereo_vo"; dst=out/"stereo_vo_recovery"
    dst.mkdir(parents=True,exist_ok=True)
    oldscript=root/"scripts"/"07C_tum_vi_stereo_vo.py"
    assert sha(oldscript)==VO_SCRIPT_SHA,"Original 07C script missing or modified"
    old=runpy.run_path(str(oldscript))
    sa=json.loads((out/"stage07a_status.json").read_text())
    sb=json.loads((syn/"stage07b_status.json").read_text())
    sc=json.loads((ori/"stage07c_status.json").read_text())
    assert sa["stage_07A"]=="CHECKS_PASS" and sb["stage_07B"]=="CHECKS_PASS"
    assert sa["archive_sha256"]==sb["archive_sha256"]==sc["archive_sha256"]==ARCHIVE_SHA
    assert sc["stage_07C"]=="REVIEW_REQUIRED" and sc["reference_used_for_estimation"] is False
    vofile=ori/"visual_measurements.npz"
    assert sha(vofile)==sc["visual_measurements_sha256"]==FROZEN_VO_SHA,"Frozen 07C results mismatch"
    with np.load(vofile,allow_pickle=False) as z: vo={k:z[k].copy() for k in z.files}
    ts=vo["t_ns"]; pose=vo["T_W_Crect"]; seg=vo["segment"]; C=vo["T_Crect_I"]
    assert ts.dtype==np.int64 and len(ts)==2227 and np.all(np.diff(ts)>0)
    good=seg>=0
    assert np.isfinite(pose[good]).all()
    with np.load(syn/"camera_imu_windows.npz",allow_pickle=False) as d:
        assert np.array_equal(d["camera_t_ns"],ts)
    # Conservative recovery scope: observed two temporal segments and the actual gap.
    groups=np.unique(seg[good]); assert np.array_equal(groups,[0,1]),"Unexpected segmentation; review separately"
    pre=np.flatnonzero(seg==0);post=np.flatnonzero(seg==1)
    assert len(pre)==1132 and len(post)==1085 and pre[-1]<post[0]
    assert np.all(seg[pre[-1]+1:post[0]]==-1)
    gap=int(post[0]-pre[-1]-1)
    print(f"Original: {len(pre)} + {len(post)} connected frames | gap {gap} frames",flush=True)
    print(f"Gap from last tracked pose to new origin: {(int(ts[post[0]])-int(ts[pre[-1]]))*1e-9:.3f} s",flush=True)
    rt=old["verify_runtime"](root,out,sa)
    cal=json.loads((out/"calibration_reference.json").read_text())
    with np.load(syn/"rectification.npz",allow_pickle=False) as rect:
        cams,B,valid_C=old["read_calibration"](cal,rect)
    assert np.allclose(valid_C,C,atol=1e-8)
    old["opencv_tests"](cams,B,cv2)
    reader=old["FrameReader"](rt,ts,cams,B,cv2)
    atomic_json(dst/"recovery_config.json",dict(config=CFG,source_visual_sha256=FROZEN_VO_SHA,
               source_script_sha256=VO_SCRIPT_SHA,source_archive_sha256=ARCHIVE_SHA,
               method="offline, local camera-only bidirectional PnP and independent-pair pose consensus"))
    tic=time.perf_counter()
    chosen,neigh,candidates,rows=candidate_search(pre,post,ts,pose,reader,old)
    pd.DataFrame(rows).to_csv(dst/"bridge_attempts.csv",index=False)
    diag=[]
    for k,c in enumerate(candidates):
        diag.append(dict(reference_index=c["i"],current_index=c["j"],min_inlier_support=c["support"],
                        cycle_translation_m=c["row"]["cycle_translation_m"],cycle_rotation_deg=c["row"]["cycle_rotation_deg"],
                        in_consensus=k in neigh,
                        medoid_translation_difference_m=diff(chosen["T_A_B"],c["T_A_B"])[0] if chosen else None,
                        medoid_rotation_difference_deg=diff(chosen["T_A_B"],c["T_A_B"])[1] if chosen else None))
    pd.DataFrame(diag,columns=["reference_index","current_index","min_inlier_support","cycle_translation_m","cycle_rotation_deg",
                               "in_consensus","medoid_translation_difference_m","medoid_rotation_difference_deg"]).to_csv(dst/"bridge_candidates.csv",index=False)
    report=dict(stage_07C_recovery="REVIEW_REQUIRED",dataset="TUM VI",sequence=SEQ,source_archive_sha256=ARCHIVE_SHA,
                source_visual_measurements_sha256=FROZEN_VO_SHA,original_primary_coverage_pct=100*len(pre)/len(ts),
                original_segments={"0":len(pre),"1":len(post)},untracked_frames=gap,attempted_pairs=len(rows),
                candidate_decisions=dict(Counter(r["decision"] for r in rows)),cycle_passing_pairs=len(candidates),
                consensus_pairs=len(neigh),reference_used_for_estimation=False,imu_used_for_estimation=False,
                offline_relocalization=True,full_sequence_recomputed=False,search_seconds=time.perf_counter()-tic,
                verified_at_utc=datetime.now(timezone.utc).isoformat())
    if chosen is None:
        report.update(bridge_accepted=False,reason="No unambiguous multi-frame visual bridge met fixed gates",
                      connected_coverage_pct=report["original_primary_coverage_pct"])
        atomic_json(dst/"stage07c_recovery_status.json",report)
        print(json.dumps(report,indent=2))
        print("STAGE 07C RECOVERY: REVIEW REQUIRED — no artificial bridge inserted")
        return
    i,j=chosen["i"],chosen["j"]; A=chosen["T_A_B"]; F=chosen["T_Cj_Ci"]
    T_Ij_Ii=inv(C)@F@C
    # Rigidly transfer all segment 1 poses to segment 0 world; no change to local edges.
    merged=pose.copy(); merged[post]=A@pose[post]
    merged_I=np.full_like(merged,np.nan);merged_I[good]=merged[good]@C
    merged_seg=seg.copy();merged_seg[post]=0
    assert np.allclose(merged[j],merged[i]@inv(F),atol=1e-7)
    assert np.allclose(merged_I[j],merged_I[i]@inv(T_Ij_Ii),atol=1e-7)
    assert np.array_equal(merged[pre],pose[pre]) and np.isnan(merged[~good]).all()
    for k in np.flatnonzero(vo["status"]=="tracked"):
        r=int(vo["reference_index"][k])
        assert np.allclose(merged[k],merged[r]@inv(vo["T_Ccur_Cref"][k]),atol=1e-6)
        assert np.allclose(merged_I[k],merged_I[r]@inv(vo["T_Icur_Iref"][k]),atol=1e-6)
    # Freeze the camera-only recovery before reading any reference. Keep the bridge
    # as an additional edge, not as a fake consecutive observation or overwrite.
    data={**vo,"original_segment":seg,"segment":merged_seg,"T_W_Crect":merged,"T_W_I":merged_I,
          "bridge_reference_index":np.array([i],np.int64),"bridge_current_index":np.array([j],np.int64),
          "bridge_T_Ccur_Cref":F[None],"bridge_T_Icur_Iref":T_Ij_Ii[None],
          "bridge_T_W0_W1":A,"bridge_min_inlier_support":np.array([chosen["support"]]),
          "bridge_consensus_pairs":np.array([len(neigh)]),"offline_relocalization":np.array(True)}
    recovered=dst/"visual_measurements_recovered.npz"
    atomic_npz(recovered,**data)
    report.update(bridge_accepted=True,bridge_reference_index=i,bridge_current_index=j,
        bridge_dt_s=(int(ts[j])-int(ts[i]))*1e-9,bridge_min_inliers=chosen["support"],
        bridge_cycle_translation_m=chosen["row"]["cycle_translation_m"],
        bridge_cycle_rotation_deg=chosen["row"]["cycle_rotation_deg"],
        consensus_distinct_pre_frames=len({candidates[k]["i"] for k in neigh}),
        consensus_distinct_post_frames=len({candidates[k]["j"] for k in neigh}),
        connected_coverage_pct=float(good.mean()*100),
        visual_measurements_recovered_sha256=sha(recovered),
        T_W0_W1=A.tolist(),untracked_frames=int((~good).sum()))
    # Separate evaluation only: retain missing GT and missing VO as gaps.
    with np.load(syn/"reference_evaluation_only.npz",allow_pickle=False) as g:
        assert np.array_equal(ts,g["camera_t_ns"]);gp=g["position_m"];gq=g["quaternion_wxyz"];gv=g["valid"]
    aligned,error,ev=old["evaluate"](ts,merged_I,merged_seg,0,gp,gq,gv)
    # Same-support baseline sanity check (segment 0 unchanged by recovery).
    _,_,ev0=old["evaluate"](ts,vo["T_W_I"],seg,0,gp,gq,gv)
    same_seg=np.where(seg==0,0,-1)
    _,_,ev_same=old["evaluate"](ts,merged_I,same_seg,0,gp,gq,gv)
    assert ev0 is not None and ev_same is not None and np.isclose(ev0["ate_position_m"]["rmse"],ev_same["ate_position_m"]["rmse"],atol=1e-8)
    quality=bool(good.mean()>=CFG["connected_coverage_target"] and ev is not None and ev["matched_reference_frames"]>=100)
    report.update(stage_07C_recovery="CHECKS_PASS" if quality else "REVIEW_REQUIRED",
        quality_gate=quality,evaluation_full_connected=ev,
        original_primary_same_support_ATE_RMSE_m=ev0["ate_position_m"]["rmse"],
        recovered_primary_same_support_ATE_RMSE_m=ev_same["ate_position_m"]["rmse"],
        comparison_note="Full connected ATE and original partial ATE use different support/alignment, not a direct error-improvement comparison.")
    atomic_npz(dst/"evaluation_only.npz",t_ns=ts,aligned_T_W_I=aligned,position_error_m=error,
               reference_position=gp,reference_valid=gv,connected=good)
    frames=pd.DataFrame(dict(t_ns=ts,time_s=(ts-ts[0])*1e-9,original_segment=seg,recovered_segment=merged_seg,
             status=vo["status"],reference_valid=gv,position_error_m=error))
    for k,a in enumerate("xyz"):
        frames[f"estimated_{a}_m"]=merged_I[:,k,3];frames[f"aligned_{a}_m"]=aligned[:,k,3]
        frames[f"reference_{a}_m"]=np.where(gv,gp[:,k],np.nan)
    frames.to_csv(dst/"recovered_frames.csv",index=False)
    atomic_json(dst/"stage07c_recovery_status.json",report)
    print(json.dumps(report,indent=2))
    # Show the camera-only connected result, retaining the 10 missing poses.
    fig=plt.figure(figsize=(13,9))
    gtplot=np.where(gv[:,None],gp,np.nan); est=aligned[:,:3,3]
    ax=fig.add_subplot(221,projection="3d");ax.plot(*gtplot.T,color="black",label="Reference",lw=1)
    for ids,col,lab in [(pre,"tab:blue","Original segment 0"),(post,"tab:orange","Relocalized segment 1")]:
        p=np.full_like(est,np.nan);p[ids]=est[ids];ax.plot(*p.T,color=col,label=lab,lw=1)
    ax.set(xlabel="X (m)",ylabel="Y (m)",zlabel="Z (m)",title="Recovered trajectory, evaluation alignment only");ax.legend(fontsize=8)
    ax=fig.add_subplot(222);ax.plot(gtplot[:,0],gtplot[:,1],color="black",label="Reference",lw=1)
    ax.plot(est[:,0],est[:,1],color="tab:orange",label="Recovered stereo VO",lw=1)
    ax.set(xlabel="X (m)",ylabel="Y (m)",title="XY trajectory");ax.axis("equal");ax.legend();ax.grid()
    ax=fig.add_subplot(223);ax.plot(frames.time_s,error,lw=.8);ax.axvspan(frames.time_s.iloc[pre[-1]],frames.time_s.iloc[post[0]],color="red",alpha=.12,label="Missing poses")
    ax.set(xlabel="Time (s)",ylabel="Error (m)",title="Absolute position error (valid reference only)");ax.legend()
    ax=fig.add_subplot(224);ax.plot(frames.time_s,good.astype(int),label="Recovered connected coverage",lw=1)
    ax.plot(frames.time_s,(seg==0).astype(int)*.8,label="Original primary",lw=1)
    ax.plot(frames.time_s,gv.astype(int)*.6,label="Reference available",lw=.8)
    ax.set(xlabel="Time (s)",ylabel="Availability",title="No gap interpolation",yticks=[0,.6,.8,1]);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(dst/"recovered_trajectory.png",dpi=160);plt.show()
    print("STAGE 07C RECOVERY: "+("PASS" if quality else "REVIEW REQUIRED"))

if __name__=="__main__":
    main()
