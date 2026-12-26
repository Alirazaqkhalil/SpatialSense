"""SpatialSense 09C: visual replay of the verified TUM VI ESKF experiment.
No estimation, retraining, new alignment, camera download, or KITTI data used.
Reuses Stage 08B's frozen evaluation transforms and explicitly preserves invalid masks.
"""
from pathlib import Path
from datetime import datetime, timezone
from io import BytesIO
import hashlib, json, math, subprocess, shutil, sys
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw, ImageFont

ROOT=Path("/content/drive/MyDrive/SpatialSense")
SEQ="room4_512_16"
WIDTH,HEIGHT=1440,1000
FPS=15
SPEED=3.0
BG=(11,17,29); PANEL=(18,28,43); LINE=(47,65,83); MUTED=(164,180,199)
WHITE=(237,243,250); BLUE=(75,178,255); ORANGE=(255,180,75); REF=(225,232,240); GREEN=(88,225,168)
ARCHIVE_SHA="2c3633407693988cf24faef5f874cba08bbc3c2d2ec1168c86b6da55ae9f2e68"
VO_SHA="0c2dbe6f030adbde6fcef3ff175359e51b271a7808ee109c92622302406d2afd"

def digest(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(4*1024**2),b""): h.update(b)
    return h.hexdigest()
def load(p): return json.loads(Path(p).read_text())
def save(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+".part")
    q.write_text(json.dumps(data,indent=2,allow_nan=False));q.replace(p)
def npz(p):
    with np.load(p,allow_pickle=False) as f: return {k:f[k].copy() for k in f.files}
def rigid(T):
    T=np.asarray(T); R=T[...,:3,:3]
    return (np.isfinite(T).all() and np.allclose(T[...,3,:],[0,0,0,1],atol=1e-7)
            and np.allclose(np.swapaxes(R,-1,-2)@R,np.eye(3),atol=1e-6)
            and np.allclose(np.linalg.det(R),1,atol=1e-6))
def equal(a,b): return np.allclose(a,b,rtol=1e-8,atol=1e-8,equal_nan=True)
def rmse(x): return float(np.sqrt(np.mean(np.asarray(x)**2)))

# 1. Verify the frozen filter output and the exact evaluation coordinate transforms.
def read_sources(root):
    b=root/"outputs"/"tum_vi"/SEQ; s=b/"synchronization"; v=b/"stereo_vo"; e=b/"visual_inertial_eskf"
    rep=load(e/"stage08b_status.json"); cfg=load(e/"config.json")
    sv=load(v/"stage07c_status.json"); ss=load(s/"stage07b_status.json")
    assert rep["stage_08B"]=="CHECKS_PASS" and rep["dataset"]=="TUM VI" and rep["sequence"]==SEQ
    assert rep["reference_used_for_estimation"] is False and rep["artificial_visual_bridge"] is False
    assert ss["stage_07B"]=="CHECKS_PASS" and sv["stage_07C"]=="REVIEW_REQUIRED"
    ident=cfg.pop("identity")
    assert ident==rep["identity"]==hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    assert cfg["archive_sha256"]==ss["archive_sha256"]==sv["archive_sha256"]==ARCHIVE_SHA
    estp=e/"estimated_trajectory.npz"; vp=v/"visual_measurements.npz"
    rp=s/"reference_evaluation_only.npz"; ep=e/"evaluation_only.npz"
    assert digest(estp)==rep["estimated_trajectory_sha256"]
    assert digest(vp)==cfg["visual_sha256"]==sv["visual_measurements_sha256"]==VO_SHA
    raw,vis,ref,ev=map(npz,(estp,vp,rp,ep))
    assert str(raw["identity"].item())==ident
    t=raw["t_ns"]; n=int(rep["initialization_index"]); N=len(t)
    assert N==2227 and 0<n<N-1 and np.all(np.diff(t)>0) and t.dtype.kind in "iu"
    assert np.array_equal(t,vis["t_ns"]) and np.array_equal(t,ref["camera_t_ns"]) and np.array_equal(t,ev["t_ns"])
    seg=raw["segment"]; assert np.array_equal(seg,vis["segment"])
    assert np.array_equal(np.unique(seg),[-1,0,1])
    est=raw["T_W_I"]; vo=vis["T_W_I"]; gv=ref["valid"].astype(bool)
    assert est.shape==vo.shape==(N,4,4) and rigid(est[n:]) and rigid(vo[seg>=0])
    assert not np.isfinite(est[:n]).any() and not np.isfinite(vo[seg<0]).any()
    assert raw["velocity"].shape==(N,3) and np.isfinite(raw["velocity"][n:]).all()
    assert raw["state_std"].shape==(N,15) and np.isfinite(raw["state_std"][n:]).all() and np.all(raw["state_std"][n:]>=0)
    gt=np.full_like(est,np.nan); gt[gv]=np.eye(4)
    gt[gv,:3,3]=ref["position_m"][gv]
    gt[gv,:3,:3]=Rotation.from_quat(ref["quaternion_wxyz"][gv][:,[1,2,3,0]]).as_matrix()
    assert rigid(gt[gv])
    A=np.array(rep["evaluation"]["T_reference_eskf_world"])
    B=np.array(rep["evaluation"]["T_reference_visual_world"])
    assert rigid(A) and rigid(B)
    # No new fit. No correction fed to the filter. The transforms are for evaluation replay only.
    ea=A@est; va=np.full_like(vo,np.nan); va[seg==0]=B@vo[seg==0]
    post=np.arange(N)>n; full=post&gv; common=full&(seg==0)
    assert np.array_equal(ev["common_mask"],common) and np.array_equal(ev["full_mask"],full)
    assert equal(ea,ev["eskf_aligned"]) and equal(va,ev["visual_aligned"]) and equal(gt,ev["reference_T"])
    et=np.full(N,np.nan); vt=np.full(N,np.nan)
    et[full]=np.linalg.norm(ea[full,:3,3]-gt[full,:3,3],axis=1)
    vt[common]=np.linalg.norm(va[common,:3,3]-gt[common,:3,3],axis=1)
    assert equal(et,ev["eskf_error_m"]) and equal(vt,ev["visual_error_m"])
    metrics=rep["evaluation"]
    assert common.sum()==metrics["common_frame_count"] and full.sum()==metrics["full_evaluated_frames"]
    assert post.sum()==metrics["post_initialization_frames"]
    for name,x in (("common_eskf",et[common]),("common_visual_only",vt[common]),("full_eskf_primary_alignment",et[full])):
        assert np.isclose(rmse(x),metrics[name]["ATE_m"]["rmse"],rtol=1e-8)
    # Replay primary VO only. Never plot the disconnected second visual origin as a global path.
    va[:n]=np.nan; gt[~full]=np.nan
    decisions=raw["update_status"]
    assert len(decisions)==N and decisions[n]=="initialized" and np.all(decisions[:n]=="before_init")
    assert np.isin(decisions[n+1:],["accepted","imu_only","segment_origin_imu","rejected_nis","missing_clone"]).all()
    assert np.all(decisions[seg<0]=="imu_only")
    assert np.isfinite(ea[n:]).all() and not np.isfinite(va[seg!=0]).any()
    assert np.isfinite(vt[seg==0]).sum()==common.sum()
    hashes={"estimated_trajectory":digest(estp),"evaluation_only":digest(ep),"visual_measurements":digest(vp),
            "reference_evaluation_only":digest(rp),"stage08b_report":digest(e/"stage08b_status.json")}
    print("Frozen estimates / timestamps / SE(3) transforms / masks / ATE: PASS",flush=True)
    return dict(t=t,init=n,seg=seg,ea=ea,va=va,gt=gt,et=et,vt=vt,full=full,common=common,
                status=decisions,velocity=raw["velocity"],std=raw["state_std"],nis=raw["nis"],
                filter_ms=raw["time_ms"],report=rep,hashes=hashes)

# 2. Sample past recorded states at a fixed playback rate, not interpolated or invented poses.
def sample_indices(t,n,fps=FPS,speed=SPEED):
    rel=(t-t[n])*1e-9
    target=np.arange(0,rel[-1],speed/fps)
    ids=np.searchsorted(rel,target,side="right")-1
    ids=np.unique(np.r_[ids,len(t)-1]).astype(int)
    assert ids[0]==n and ids[-1]==len(t)-1 and np.all(np.diff(ids)>0)
    return ids

def paths_with_breaks(x):
    """Return contiguous finite runs: never connect missing data across a gap."""
    x=np.asarray(x)
    good=np.isfinite(x).all(axis=1)
    jumps=np.flatnonzero(np.diff(np.r_[False,good,False].astype(int)))
    return [x[a:b] for a,b in zip(jumps[::2],jumps[1::2])]

# 3. Original trajectory dashboard, equal-scale metric plots and true 3D orientation triad.
def font(size,bold=False):
    # Colab may use a minimal fonts installation. DejaVu/Liberation fallback, ASCII text only.
    candidates=[
      "/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if bold else "")+".ttf",
      "/usr/share/fonts/truetype/liberation2/LiberationSans-"+("Bold" if bold else "Regular")+".ttf"]
    for p in candidates:
        try:return ImageFont.truetype(p,size)
        except OSError:pass
    return ImageFont.load_default(size=size)
F14,F16,F18,F20,F24=[font(k) for k in (14,16,18,20,24)]
B18,B20,B24,B30,B34=[font(k,True) for k in (18,20,24,30,34)]
def text(d,xy,s,f=F18,color=WHITE,anchor=None): d.text(xy,str(s),font=f,fill=color,anchor=anchor)
def panel(d,rect):d.rounded_rectangle(rect,15,fill=PANEL,outline=LINE,width=1)
def fnum(x,n=2):return f"{x:.{n}f}" if np.isfinite(x) else "N/A"
def dot(d,p,c,r=5):
    if np.isfinite(p).all():
        x,y=map(float,p);d.ellipse((x-r,y-r,x+r,y+r),fill=c,outline=BG,width=1)
def line_path(d,points,col,width=2):
    for a in paths_with_breaks(points):
        if len(a)>1: d.line([tuple(x) for x in a],fill=col,width=width,joint="curve")
        elif len(a)==1:dot(d,a[0],col,2)
def scale2(points,rect,padding=12):
    ok=points[np.isfinite(points).all(1)]
    mn,mx=ok.min(0),ok.max(0);center=(mn+mx)/2;span=np.maximum(mx-mn,.05)
    x0,y0,x1,y1=rect;scale=min((x1-x0-2*padding)/span[0],(y1-y0-2*padding)/span[1])
    mid=np.array([(x0+x1)/2,(y0+y1)/2])
    return lambda a: (np.asarray(a)-center)*np.array([scale,-scale])+mid

class View:
    def __init__(self,data):
        self.data=data
        self.rel=(data["t"]-data["t"][0])*1e-9;self.n=data["init"]
        self.tra=[data[k][:,:3,3] for k in ("gt","va","ea")]
        all3=np.concatenate([p[np.isfinite(p).all(1)] for p in self.tra])
        self.mn=all3.min(0);self.mx=all3.max(0)
        # Orthonormal viewing directions: fixed orthographic projection of XYZ in metres.
        az=math.radians(35);el=math.radians(29)
        self.basis=np.array([[math.cos(az),-math.sin(az),0],
            [math.sin(el)*math.sin(az),math.sin(el)*math.cos(az),math.cos(el)]])
        assert np.allclose(self.basis@self.basis.T,np.eye(2))
        zbase=float(self.mn[2]-.10)
        gmin=np.floor(self.mn[:2]);gmax=np.ceil(self.mx[:2])
        self.grid=[]
        for x in np.arange(gmin[0],gmax[0]+.1,.5): self.grid.append(np.array([[x,gmin[1],zbase],[x,gmax[1],zbase]]))
        for y in np.arange(gmin[1],gmax[1]+.1,.5): self.grid.append(np.array([[gmin[0],y,zbase],[gmax[0],y,zbase]]))
        self.anchor=np.array([gmin[0],gmin[1],zbase])
        self.axes=np.array([self.anchor,self.anchor+[.5,0,0],self.anchor+[0,.5,0],self.anchor+[0,0,.5]])
        proj=np.concatenate([all3@self.basis.T,np.concatenate(self.grid)@self.basis.T,self.axes@self.basis.T])
        self.map3=scale2(proj,(56,143,865,597),padding=28)
        self.p3=[self.map3(p@self.basis.T) for p in self.tra]
        xy_extent=np.vstack((all3[:,:2],gmin,gmax))
        self.mapxy=scale2(xy_extent,(926,150,1382,463),padding=26)
        self.pxy=[self.mapxy(p[:,:2]) for p in self.tra]
        self.t0=self.rel[self.n]; self.t1=self.rel[-1]
        self.errmax=max(.5,float(np.ceil(np.nanmax(np.r_[data["et"],data["vt"]])*2)/2))
        self.gap=(int(np.flatnonzero(data["seg"]==0)[-1]),int(np.flatnonzero(data["seg"]==1)[0]))
        self.cols=(REF,ORANGE,BLUE)
        self.labels=("Reference (valid only)","Visual-only (primary segment)","ESKF (all saved states)")
    def xyerr(self,t,e):
        return np.column_stack((64+(np.asarray(t)-self.t0)/(self.t1-self.t0)*842,
                                915-np.asarray(e)/self.errmax*216))
    def render(self,i,index,total):
        a=self.data;can=Image.new("RGB",(WIDTH,HEIGHT),BG);d=ImageDraw.Draw(can)
        text(d,(26,15),"SpatialSense",B34);text(d,(305,27),"VISUAL-INERTIAL ESTIMATION / TUM VI",F20,MUTED)
        text(d,(1412,26),f"{SEQ}  |  {SPEED:g}x REPLAY",B18,GREEN,"ra")
        panel(d,(24,72,890,617));panel(d,(905,72,1416,617))
        text(d,(45,85),"3D TRAJECTORY",B24)
        text(d,(865,89),"SE(3)-aligned, evaluation only  |  metres",F16,MUTED,"ra")
        # Metric floor grid is an orientation aid; not a recovered floor map.
        for g in self.grid:
            d.line([tuple(p) for p in self.map3(g@self.basis.T)],fill=LINE,width=1)
        origin,*ends=self.map3(self.axes@self.basis.T)
        for e,col,l in zip(ends,[(255,106,106),GREEN,BLUE],"XYZ"):
            d.line([tuple(origin),tuple(e)],fill=col,width=3);text(d,tuple(e),l,B18,col)
        for p,c in zip(self.p3,self.cols):
            line_path(d,p[self.n:i+1],c,2 if c==REF else 3);dot(d,p[i],c,5)
        T=a["ea"][i];p=T[:3,3]
        # Actual aligned IMU axis vectors at the current pose; .24 m visual glyph.
        curr=self.map3(p@self.basis.T)
        for axis,col in zip(T[:3,:3].T,[(255,105,105),GREEN,BLUE]):
            e=self.map3((p+.24*axis)@self.basis.T);d.line([tuple(curr),tuple(e)],fill=col,width=3)
        dot(d,curr,BLUE,5)
        for j,(name,col) in enumerate(zip(self.labels,self.cols)):
            bx=53+j*270; d.line((bx,122,bx+26,122),fill=col,width=3);text(d,(bx+34,114),name,F14,col)
        text(d,(45,587),"IMU axes at ESKF pose; floor grid is a coordinate aid, not a map.",F14,MUTED)
        # True XY view, same fixed metric scale on both axes; path grows over time.
        text(d,(926,85),"TOP VIEW / XY",B24)
        text(d,(1392,94),"metres",F16,MUTED,"ra")
        lo=np.floor(self.mn[:2]);hi=np.ceil(self.mx[:2])
        for x in np.arange(lo[0],hi[0]+.1,1.):
            z=self.mapxy([[x,lo[1]],[x,hi[1]]])
            d.line([tuple(q) for q in z],fill=LINE,width=1)
            text(d,(float(z[0,0]),float(z[0,1])+4),f"{x:g}",F14,MUTED,"ma")
        for y in np.arange(lo[1],hi[1]+.1,1.):
            z=self.mapxy([[lo[0],y],[hi[0],y]])
            d.line([tuple(q) for q in z],fill=LINE,width=1)
            text(d,(float(z[0,0])-5,float(z[0,1])),f"{y:g}",F14,MUTED,"rm")
        for p,c in zip(self.pxy,self.cols):
            line_path(d,p[self.n:i+1],c,2 if c==REF else 3);dot(d,p[i],c,4)
        text(d,(1390,466),"X right on plot  /  Y up on plot",F14,MUTED,"ra")
        d.line((926,492,1395,492),fill=LINE,width=1)
        status=a["status"][i]
        description={"initialized":"Visual-aided initialization","accepted":"Visual relative pose + IMU",
              "imu_only":"IMU prediction only","segment_origin_imu":"New visual segment; IMU origin",
              "rejected_nis":"Visual update rejected","missing_clone":"IMU; missing visual clone"}[status]
        color=GREEN if status=="accepted" else ORANGE
        text(d,(926,508),"FILTER UPDATE",F14,MUTED)
        text(d,(926,532),description,B20,color)
        state="Primary VO connected" if a["seg"][i]==0 else ("Visual tracking gap" if a["seg"][i]<0 else "VO segment 2: disconnected from primary")
        text(d,(926,566),state,F16,MUTED)
        # Time-series error: actual available samples only, full time axis fixed.
        panel(d,(24,632,935,965));panel(d,(950,632,1416,965))
        text(d,(45,645),"ABSOLUTE POSITION ERROR",B24)
        text(d,(911,653),"Reference required; gaps remain empty",F14,MUTED,"ra")
        x0,x1=self.xyerr([self.rel[self.gap[0]],self.rel[self.gap[1]]],[0,0])[:,0]
        d.rectangle((x0,699,x1,915),fill=(65,44,32))
        for ee in np.linspace(0,self.errmax,5):
            yy=self.xyerr([self.t0],[ee])[0,1]
            d.line((64,yy,906,yy),fill=LINE,width=1);text(d,(56,yy),f"{ee:.2g}",F14,MUTED,"rm")
        for tt in np.linspace(self.t0,self.t1,6):
            xx=self.xyerr([tt],[0])[0,0];d.line((xx,699,xx,915),fill=LINE,width=1)
            text(d,(xx,925),f"{tt:.0f}s",F14,MUTED,"ma")
        text(d,(65,681),"m",F14,MUTED)
        for e,col in ((a["et"],BLUE),(a["vt"],ORANGE)):
            p=self.xyerr(self.rel[self.n:i+1],e[self.n:i+1]);line_path(d,p,col,3)
            dot(d,p[-1],col,4)
        x=self.xyerr([self.rel[i]],[0])[0,0];d.line((x,699,x,915),fill=WHITE,width=1)
        text(d,(96,683),"ESKF",F14,BLUE);text(d,(162,683),"Visual-only (common times)",F14,ORANGE)
        text(d,(896,683),"Shaded: tracking gap",F14,ORANGE,"ra")
        text(d,(972,645),"STATE & EVALUATION",B24)
        text(d,(972,685),f"t = {self.rel[i]:.2f} s",B30)
        text(d,(1394,692),f"{index+1:03d}/{total:03d}",F18,MUTED,"ra")
        def metric(y,k,v,col=WHITE):
            text(d,(972,y),k,F16,MUTED);text(d,(1394,y),v,B18,col,"ra")
        metric(733,"Speed (m/s)",fnum(np.linalg.norm(a["velocity"][i])))
        metric(762,"ESKF position error (m)",fnum(a["et"][i]),BLUE)
        metric(791,"Visual-only error (m)",fnum(a["vt"][i]),ORANGE)
        metric(820,"Reference availability","Valid" if a["full"][i] else "No evaluation sample")
        metric(849,"Filter-only time (ms)",fnum(a["filter_ms"][i],1))
        d.line((972,879,1395,879),fill=LINE,width=1)
        e=a["report"]["evaluation"]
        metric(895,"Common ATE RMSE: ESKF",f"{e['common_eskf']['ATE_m']['rmse']:.3f} m",BLUE)
        metric(923,"Common ATE RMSE: VO",f"{e['common_visual_only']['ATE_m']['rmse']:.3f} m",ORANGE)
        text(d,(26,976),"Frozen TUM VI estimate | ground truth used for evaluation alignment only | no live estimation",F14,MUTED)
        text(d,(1414,976),"Visual-only gap preserved",F14,MUTED,"ra")
        return can

# 4. Render to local temporary file, verify frame count, then atomically copy to Drive.
def video_info(p,count):
    q=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
       "-show_entries","stream=codec_name,width,height,avg_frame_rate,nb_read_frames,duration","-of","json",str(p)]))
    s=q["streams"][0];a,b=map(int,s["avg_frame_rate"].split("/"))
    assert int(s["nb_read_frames"])==count and s["codec_name"]=="h264"
    assert (s["width"],s["height"])==(WIDTH,HEIGHT) and a/b==FPS
    return dict(frames=count,fps=FPS,codec="h264",width=WIDTH,height=HEIGHT,duration_s=float(s["duration"]))

def encode(data,ids,out,local):
    view=View(data);local.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    f=local/"trajectory.partial.mp4"
    assert shutil.which("ffmpeg") and shutil.which("ffprobe"),"Install FFmpeg in this runtime."
    with (local/"ffmpeg.log").open("wb") as err:
        proc=subprocess.Popen(["ffmpeg","-nostdin","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24",
             "-s",f"{WIDTH}x{HEIGHT}","-r",str(FPS),"-i","pipe:0","-an","-c:v","libx264",
             "-preset","fast","-crf","21","-pix_fmt","yuv420p","-movflags","+faststart","-threads","2",str(f)],
             stdin=subprocess.PIPE,stderr=err)
        try:
            gap_frames=np.flatnonzero(data["seg"][ids]<0)
            previews={0,len(ids)//2,len(ids)-1}
            if len(gap_frames):previews.add(int(gap_frames[0]))
            for j,i in enumerate(ids):
                im=view.render(int(i),j,len(ids))
                if j in previews:
                    name="preview_gap.png" if data["seg"][i]<0 else f"preview_{j:04d}.png"
                    p=out/name;tmp=p.with_name(p.name+".part")
                    im.save(tmp,format="PNG");tmp.replace(p)
                proc.stdin.write(im.tobytes())
                if (j+1)%50==0 or j+1==len(ids):print(f"Rendering trajectory: {j+1}/{len(ids)}",flush=True)
            proc.stdin.close()
            assert proc.wait()==0,f"Encoding failed; see {local/'ffmpeg.log'}."
        except BaseException:
            if proc.stdin and not proc.stdin.closed:
                try:proc.stdin.close()
                except OSError:pass
            if proc.poll() is None:proc.kill()
            proc.wait();raise
    v=video_info(f,len(ids));dst=out/"SpatialSense_TUM_VI_replay.mp4"
    assert shutil.disk_usage(out).free>f.stat().st_size+64*1024**2
    tmp=dst.with_name(dst.name+".part");shutil.copyfile(f,tmp)
    assert digest(f)==digest(tmp);tmp.replace(dst)
    v.update(path=str(dst),bytes=dst.stat().st_size,sha256=digest(dst),playback_speed=SPEED,
             timeline="fixed cadence; last recorded state at or before each sample; final state included")
    return v

# 5. Verify rendering logic with missing reference and a disconnected visual trajectory.
def self_test():
    t=np.arange(100,dtype=np.int64)*50_000_000+1_000_000_000_000
    ids=sample_indices(t,4);assert ids[0]==4 and ids[-1]==99
    assert len(paths_with_breaks([[0,1],[1,2],[np.nan,np.nan],[4,5]]))==2
    assert not rigid(np.diag([-1.,1.,1.,1.]))
    assert rigid(np.eye(4))
    p=np.array([[0.,0.],[2,1],[np.nan,np.nan]])
    m=scale2(p,(0,0,200,200))
    assert abs(m(p)[1,0]-m(p)[0,0])/2==abs(m(p)[1,1]-m(p)[0,1])
    print("Replay timestamp sampling / missing-data path breaks / metric plot scale: PASS",flush=True)

def main(root=ROOT):
    self_test();data=read_sources(root);ids=sample_indices(data["t"],data["init"])
    assert np.any(data["seg"][ids]<0),"Replay must include visual gap samples."
    print("Sampled",len(ids),"video frames; visual gap represented at",int(np.sum(data["seg"][ids]<0)),"samples.",flush=True)
    output=root/"outputs"/"tum_vi"/SEQ/"trajectory_replay_v1";output.mkdir(parents=True,exist_ok=True)
    config=dict(revision=1,sequence=SEQ,source_hashes=data["hashes"],script_sha256=digest(Path(__file__)),
                fps=FPS,speed=SPEED,start=int(data["init"]),last=int(ids[-1]),sample_indices=ids.tolist())
    identity=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    cp=output/"replay_config.json"
    if cp.exists():assert load(cp)==config,"Replay input/config differs; preserve existing run."
    else:save(cp,config)
    # Small playback state file for the future interactive viewer; no original camera or archive copied.
    payload=output/"replay_states.npz";tmp=payload.with_name(payload.name+".part")
    keys=("t","seg","ea","va","gt","et","vt","full","common","status","velocity","std","nis","filter_ms")
    with tmp.open("wb") as f:np.savez_compressed(f,**{k:data[k] for k in keys},sample_indices=ids,
                  initialization_index=np.array(data["init"]),identity=np.array(identity))
    tmp.replace(payload)
    report=output/"stage09c_status.json"
    old=load(report) if report.exists() else None
    video=None
    if old and old["identity"]==identity and old["stage_09C"]=="CHECKS_PASS":
        vv=old["video"];p=Path(vv["path"])
        if p.exists() and digest(p)==vv["sha256"]:
            video_info(p,len(ids));video=vv;print("Verified saved replay reused.",flush=True)
    if video is None:video=encode(data,ids,output,Path("/content/spatialsense_09c")/identity[:16])
    m=data["report"]["evaluation"]
    rep=dict(stage_09C="CHECKS_PASS",dataset="TUM VI",sequence=SEQ,identity=identity,
         inputs=data["hashes"],camera_frames=len(data["t"]),post_init_frames=m["post_initialization_frames"],
         output_frames=len(ids),common_reference_frames=m["common_frame_count"],
         full_reference_frames=m["full_evaluated_frames"],gap_source_frames=int((data["seg"]<0).sum()),
         gap_video_samples=int((data["seg"][ids]<0).sum()),visual_connected_coverage_pct=m["visual_connected_coverage_pct"],
         eskf_numerical_coverage_pct=m["eskf_output_coverage_pct"],
         common_eskf_ate_rmse_m=m["common_eskf"]["ATE_m"]["rmse"],common_vo_ate_rmse_m=m["common_visual_only"]["ATE_m"]["rmse"],
         full_eskf_ate_rmse_m=m["full_eskf_primary_alignment"]["ATE_m"]["rmse"],
         common_ate_change_pct=m["common_ATE_change_pct"],reference_used_for_estimation=False,
         estimator_recomputed=False,alignment_recomputed=False,visual_gap_preserved=True,
         scope="evaluation-aligned offline replay of frozen states, not online VIO or a new accuracy experiment",
         data_path=str(payload),data_sha256=digest(payload),video=video,
         previews=[str(p) for p in sorted(output.glob("preview_*.png"))],
         visual_review="PENDING",verified_at_utc=datetime.now(timezone.utc).isoformat())
    save(report,rep);print(json.dumps(rep,indent=2),flush=True)
    print("STAGE 09C CHECKS: PASS — video saved, no embedded display",flush=True)

if __name__=="__main__":
    if "--self-test" in sys.argv:self_test()
    else:
        from google.colab import drive
        drive.mount("/content/drive");main()
