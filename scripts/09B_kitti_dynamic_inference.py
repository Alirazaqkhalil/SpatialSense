"""SpatialSense 09B - independent recorded KITTI sequence inference and synchronized replay.
No training, GT, tracking, 3D bounding boxes or new accuracy evaluation.
Per-frame positions, timings and model identity persist to Drive; video encoding is offline.
"""
from pathlib import Path
from io import BytesIO
from datetime import datetime, timezone
from collections import Counter
import hashlib, json, math, shutil, subprocess, sys, time, runpy, importlib.util
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/content/drive/MyDrive/SpatialSense")
SCRIPT_09A_SHA = "b253da633a017e98aa13e4832f12dd62aaf79808fad1aa67caf07fd9dd0b1e0d"
NAMES = ["Car", "Pedestrian", "Cyclist"]
CFG = dict(revision=1, imgsz=640, batch=8, confidence=.25, nms_iou=.7, max_det=300)
COLORS = [(70, 230, 160), (255, 190, 80), (72, 190, 255)]
WIDTH, HEIGHT = 1440, 1000
XMIN, XMAX, ZMIN, ZMAX = -30., 30., 0., 75.
TIMES = ["local_cloud_read_ms", "preprocess_ms", "inference_ms", "postprocess_ms",
         "batch_wall_per_image_ms", "projection_ms", "association_estimation_ms"]

def sha(data): return hashlib.sha256(data).hexdigest()
def digest(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(4*1024**2), b""): h.update(b)
    return h.hexdigest()
def load(p): return json.loads(Path(p).read_text())
def atomic(p, b):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + ".part")
    temp.write_bytes(b); temp.replace(p)
def save(p, obj):
    atomic(p, json.dumps(obj, indent=2, allow_nan=False).encode())
def check_bytes(p, info):
    b = Path(p).read_bytes()
    assert len(b) == info["bytes"] and sha(b) == info["sha256"], f"Integrity mismatch: {p}"
    return b

# 1. Load previous scientific decisions. Reuse the EXACT projection and localization code.
def inputs(root):
    out = root/"outputs"
    a,b,d,g,c,f = [load(out/f"stage{s}_status.json") for s in
                    ("05a","05b","05d","06b","06c","06d")]
    assert a["stage_05A"] == b["stage_05B"] == d["stage_05D"] == "PASS"
    assert g["stage_06B"] == c["stage_06C"] == f["stage_06D"] == "CHECKS_PASS"
    assert a["classes"] == NAMES
    assert d["fixed_threshold"]["confidence"] == CFG["confidence"]
    assert d["fixed_threshold"]["nms_iou"] == CFG["nms_iou"]
    oldcfg = load(g["config"])
    assert sha(json.dumps(oldcfg,sort_keys=True).encode()) == g["identity"]
    for k in ("imgsz","batch","confidence","nms_iou","max_det"):
        assert CFG[k] == oldcfg[k]
    assert oldcfg["ultralytics"] == b["ultralytics"]
    src = root/"scripts/09A_kitti_sequence_preparation.py"
    assert digest(src) == SCRIPT_09A_SHA, "Original Stage 09A code differs."
    geom = runpy.run_path(str(src), run_name="spatialsense_09a_geometry")
    _,_,provenance = geom["get_sources"](root)
    status = load(out/"kitti/raw_demo/stage09a_status.json")
    assert status["stage_09A"] == "PASS" and status["dataset"] == "KITTI Raw synced+rectified"
    assert not any(status[k+"_drive_overlap"] for k in ("train","val","test","pilot"))
    manifest = Path(status["manifest"])
    assert digest(manifest) == status["manifest_sha256"]
    m = load(manifest)
    assert m["provenance"] == provenance
    assert m["drive"] == status["drive"] and m["raw_zip_sha256"] == status["raw_zip_sha256"]
    base = Path(status["data_root"])
    cp = base/m["calibration_file"]
    assert digest(cp) == m["calibration_sha256"]
    cal = load(cp)
    assert cal["image_wh"] == status["image_wh"]
    fs = m["frames"]
    assert len(fs) == status["sequence_frames"] == 250
    ids = np.array([int(r["frame_id"]) for r in fs])
    t = np.array([r["camera_timestamp_ns"] for r in fs], dtype=np.int64)
    l = np.array([r["lidar_timestamp_ns"] for r in fs], dtype=np.int64)
    assert np.all(np.diff(ids)==1) and np.all(np.diff(t)>0) and np.all(np.diff(l)>0)
    assert np.allclose((t-t[0])*1e-9,[r["relative_time_s"] for r in fs],rtol=0,atol=1e-9)
    assert np.allclose((t-l)*1e-6,[r["camera_lidar_delta_ms"] for r in fs],rtol=0,atol=1e-9)
    assert np.max(abs(t-l))*1e-6 <= m["config"]["max_cam_lidar_delta_ms"]
    for times in (t,l):
        dt=np.diff(times)*1e-6
        assert np.all((dt>=m["config"]["min_frame_period_ms"]) & (dt<=m["config"]["max_frame_period_ms"]))
    policy_p = Path(c["frozen_config"]); policy=load(policy_p)
    assert digest(policy_p) == status["frozen_policy_sha256"] == provenance["frozen_policy_sha256"]
    assert policy["method"] == c["selected_method"] == f["selected_method"] == "median_all"
    assert policy["selection_split"] == "val" and policy["test_used"] is False
    assert policy["association_identity"] == g["identity"]
    weights = Path(d["weights"])
    assert digest(weights) == policy["weights_sha256"] == d["weights_sha256"] == status["weights_sha256"]
    kernel = Path(policy["kernel"]).read_bytes()
    assert sha(kernel) == policy["kernel_sha256"] == provenance["kernel_sha256"]
    ns = {}; exec(compile(kernel,policy["kernel"],"exec"),ns)
    estimate = ns["estimate_position"]
    assert policy["parameters"]["min_points"] == 3
    config = dict(**CFG, classes=NAMES, ultralytics=b["ultralytics"], drive=m["drive"],
                  manifest_sha256=status["manifest_sha256"], weights_sha256=d["weights_sha256"],
                  script_sha256=digest(Path(__file__)),
                  policy_sha256=digest(policy_p), kernel_sha256=sha(kernel),
                  projection_sha256=SCRIPT_09A_SHA, method=policy["method"],
                  parameters=policy["parameters"], coordinates="rectified cam0: X right, Y down, Z forward",
                  inference_precision="FP32 requested", input_lidar="raw")
    return status, m, cal, base, weights, geom, estimate, config

# 2. Local restore uses the manifest checksums, not any previously cached unrelated data.
def restore(base, fs, local, geom, cal):
    local.mkdir(parents=True, exist_ok=True)
    for i,r in enumerate(fs,1):
        fid = r["frame_id"]
        for key,ext in [("image","png"),("lidar","bin")]:
            src=base/r[key]["file"]; dst=local/f"{fid}.{ext}"
            data=check_bytes(src,r[key])
            if key=="image": geom["validate_image"](data,cal["image_wh"])
            else: assert len(geom["points_from"](data))==r["lidar_points"]
            if not dst.exists() or dst.stat().st_size!=len(data) or digest(dst)!=r[key]["sha256"]:
                atomic(dst,data)
        if i%50==0: print(f"Verified local input pairs: {i}/{len(fs)}",flush=True)

# 3. Associate projected points with predicted 2D boxes; call the validation-selected estimator.
def localize(uv, xyz, boxes, estimate, cfg):
    detections=[]
    for j,box in enumerate(boxes):
        mask=np.all((uv>=box[:2]) & (uv<box[2:4]),axis=1)
        p,n=estimate(cfg["method"],xyz[mask],uv[mask],box,cfg["parameters"])
        if p is not None:
            assert np.isfinite(p).all() and p.shape==(3,) and p[2]>0
        detections.append(dict(detection_id=j,class_id=int(box[5]),class_name=NAMES[int(box[5])],
            confidence=float(box[4]),box=box[:4].tolist(),candidate_count=int(mask.sum()),
            used_points=int(n),position_m=None if p is None else p.tolist(),
            depth_m=None if p is None else float(p[2]),
            distance_m=None if p is None else float(np.linalg.norm(p))))
    return detections

def boxes_valid(boxes,w,h):
    assert boxes.ndim==2 and boxes.shape[1]==6 and np.isfinite(boxes).all()
    assert np.all(boxes[:,:2]>=0) and np.all(boxes[:,2:4]<=[w,h])
    assert np.all(boxes[:,2:4]>boxes[:,:2])
    assert np.isin(boxes[:,5],list(range(3))).all()
    assert np.all((boxes[:,4]>=CFG["confidence"]-1e-6)&(boxes[:,4]<=1.))

def boxes_from(dets):
    return np.asarray([d["box"]+[d["confidence"],d["class_id"]] for d in dets],float).reshape(-1,6)

def verify_record(rec,r,ident,cal,cfg):
    assert rec["identity"]==ident and rec["frame_id"]==r["frame_id"]
    assert rec["camera_timestamp_ns"]==r["camera_timestamp_ns"]
    assert rec["projected_points"]==r["projected_points"]
    assert rec["raw_points"]==r["lidar_points"]
    w,h=cal["image_wh"]; det=rec["detections"]; boxes_valid(boxes_from(det),w,h)
    assert len(det)<=cfg["max_det"]
    for j,d in enumerate(det):
        assert d["detection_id"]==j and d["class_name"]==NAMES[d["class_id"]]
        assert 0<=d["used_points"]==d["candidate_count"]<=rec["projected_points"]
        if d["position_m"] is None:
            assert d["used_points"]<cfg["parameters"]["min_points"] and d["depth_m"] is None and d["distance_m"] is None
        else:
            p=np.asarray(d["position_m"])
            assert p.shape==(3,) and np.isfinite(p).all() and p[2]>0
            assert d["used_points"]>=cfg["parameters"]["min_points"]
            assert np.isclose(p[2],d["depth_m"]) and np.isclose(np.linalg.norm(p),d["distance_m"])
    assert set(rec["times_ms"])==set(TIMES)
    assert all(math.isfinite(v) and v>=0 for v in rec["times_ms"].values())
    return rec

def read_record(p,r,ident,cal,cfg):
    return verify_record(load(p),r,ident,cal,cfg)

def run_inference(fs,local,cache,ident,cal,geom,estimate,cfg,weights):
    cache.mkdir(parents=True,exist_ok=True)
    done={}
    for r in fs:
        p=cache/(r["frame_id"]+".json")
        if p.exists():
            # Reject corrupt or foreign checkpoint, never silently overwrite.
            done[r["frame_id"]]=read_record(p,r,ident,cal,cfg)
    print(f"Recovered {len(done)}/{len(fs)} frame checkpoints.",flush=True)
    if len(done)==len(fs): return [done[r["frame_id"]] for r in fs]
    if importlib.util.find_spec("ultralytics") is None:
        subprocess.check_call([sys.executable,"-m","pip","install","ultralytics=="+cfg["ultralytics"]])
    import torch, ultralytics
    from ultralytics import YOLO
    assert ultralytics.__version__==cfg["ultralytics"],"Match the Stage 05B Ultralytics version."
    assert torch.cuda.is_available(),"Choose a GPU runtime in Colab."
    model=YOLO(str(weights)); assert model.names==dict(enumerate(NAMES))
    device=torch.cuda.get_device_name(0)
    print("Inference device:",device,"| Ultralytics:",ultralytics.__version__,flush=True)
    for start in range(0,len(fs),cfg["batch"]):
        group=fs[start:start+cfg["batch"]]
        if all(r["frame_id"] in done for r in group): continue
        paths=[str(local/(r["frame_id"]+".png")) for r in group]
        torch.cuda.synchronize()
        t=time.perf_counter()
        results=list(model.predict(source=paths,stream=True,batch=cfg["batch"],imgsz=cfg["imgsz"],
                    device=0,conf=cfg["confidence"],iou=cfg["nms_iou"],max_det=cfg["max_det"],
                    half=False,verbose=False,save=False))
        torch.cuda.synchronize()
        batch_ms=(time.perf_counter()-t)*1000/len(group)
        assert len(results)==len(group)
        assert [Path(q.path).stem for q in results]==[r["frame_id"] for r in group]
        for r,result in zip(group,results):
            fid=r["frame_id"]
            if fid in done: continue
            h,w=result.orig_shape; assert [w,h]==cal["image_wh"]
            boxes=np.column_stack((result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy(),
                                  result.boxes.cls.cpu().numpy())).astype(float)
            boxes[:,:4]=np.clip(boxes[:,:4],0,[w,h,w,h])
            boxes_valid(boxes,w,h)
            tick=time.perf_counter()
            raw=geom["points_from"]((local/(fid+".bin")).read_bytes())
            load_ms=(time.perf_counter()-tick)*1000
            tick=time.perf_counter()
            uv,xyz,_=geom["project"](raw[:,:3],cal)
            projection_ms=(time.perf_counter()-tick)*1000
            assert len(raw)==r["lidar_points"] and len(uv)==r["projected_points"]
            tick=time.perf_counter()
            detections=localize(uv,xyz,boxes,estimate,cfg)
            association_ms=(time.perf_counter()-tick)*1000
            rec=dict(identity=ident,frame_id=fid,camera_timestamp_ns=r["camera_timestamp_ns"],
                raw_points=len(raw),projected_points=len(uv),detections=detections,
                device=device,torch_version=str(torch.__version__),
                times_ms=dict(local_cloud_read_ms=load_ms,
                  **{k+"_ms":float(result.speed[k]) for k in ("preprocess","inference","postprocess")},
                  batch_wall_per_image_ms=batch_ms,projection_ms=projection_ms,
                  association_estimation_ms=association_ms))
            verify_record(rec,r,ident,cal,cfg)
            p=cache/(fid+".json"); save(p,rec); done[fid]=read_record(p,r,ident,cal,cfg)
        print(f"Inference checkpoints: {len(done)}/{len(fs)}",flush=True)
    return [done[r["frame_id"]] for r in fs]

# 4. Render an original camera + BEV dashboard. Visual thinning ONLY; estimator sees all points.
def font(n,bold=False):
    p=Path("/usr/share/fonts/truetype/dejavu")/("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    try: return ImageFont.truetype(str(p),n)
    except OSError: return ImageFont.load_default(size=n)

F12,F14,F16,F18,F20,F24,F28,F32 = [font(n) for n in (12,14,16,18,20,24,28,32)]
B16,B18,B20,B24,B28,B32 = [font(n,True) for n in (16,18,20,24,28,32)]
BG=(10,16,27); PANEL=(17,27,43); LINE=(46,64,83); MUTED=(159,177,196); WHITE=(234,242,250)
def label(draw,xy,s,f=F18,fill=WHITE,anchor=None):
    draw.text(xy,str(s),font=f,fill=fill,anchor=anchor)
def panel(draw,rect):
    draw.rounded_rectangle(rect, radius=15, fill=PANEL, outline=LINE,width=1)
def point_colors(z):
    t=np.clip(np.asarray(z)/75.,0,1)
    return np.stack((70+150*t,210-80*t,245-100*t),axis=1).astype(np.uint8)
def draw_points(canvas,uv,xyz,rect,original_wh):
    # camera layer: one pixel per selected point, blending into original image.
    x0,y0,x1,y1=rect; w,h=original_wh
    p=uv[::3]; z=xyz[::3,2]
    px=np.clip((p[:,0]*(x1-x0)/w).astype(int),0,x1-x0-1)
    py=np.clip((p[:,1]*(y1-y0)/h).astype(int),0,y1-y0-1)
    crop=np.asarray(canvas.crop(rect)).copy()
    crop[py,px]=(.50*crop[py,px]+.50*point_colors(z)).astype(np.uint8)
    canvas.paste(Image.fromarray(crop),(x0,y0))

def dashboard(image,uv,xyz,rec,meta,index,total,drive):
    canvas=Image.new("RGB",(WIDTH,HEIGHT),BG); d=ImageDraw.Draw(canvas)
    label(d,(26,19),"SpatialSense",B32)
    label(d,(290,30),"RGB + LiDAR   /   KITTI Raw",F20,MUTED)
    label(d,(1413,25),f"RECORDED REPLAY  •  {index+1:03d}/{total:03d}",B18,(100,224,202),"ra")
    # Camera view preserves native aspect ratio, with a centered letterbox if needed.
    panel(d,(24,72,1416,529))
    label(d,(43,85),"CAMERA  /  YOLO + depth",B20)
    label(d,(1395,87),f"{drive}  |  t = {meta['relative_time_s']:.2f} s",F18,MUTED,"ra")
    imw,imh=image.size
    scale=min(1352/imw,405/imh)
    w,h=int(imw*scale),int(imh*scale); ox=(WIDTH-w)//2; oy=112+(405-h)//2
    canvas.paste(image.resize((w,h),Image.Resampling.BILINEAR),(ox,oy))
    draw_points(canvas,uv,xyz,(ox,oy,ox+w,oy+h),(imw,imh))
    d=ImageDraw.Draw(canvas)
    for item in rec["detections"]:
        color=COLORS[item["class_id"]]
        x1,y1,x2,y2=item["box"]
        box=(ox+round(x1*w/imw),oy+round(y1*h/imh),ox+round(x2*w/imw),oy+round(y2*h/imh))
        d.rectangle(box,outline=color,width=3)
        depth="no depth" if item["depth_m"] is None else f"Z {item['depth_m']:.1f} m"
        s=f"{item['class_name']} {item['confidence']:.2f} | {depth}"
        tw=int(d.textlength(s,font=B16))+12
        lx=max(ox,min(box[0],ox+w-tw)); ly=max(oy,min(box[1]-23,oy+h-23))
        d.rectangle((lx,ly,lx+tw,ly+22),fill=(8,15,24))
        label(d,(lx+6,ly+2),s,B16,color)
    # BEV plotted in exactly the coordinate frame of the estimated positions.
    panel(d,(24,541,880,965)); panel(d,(895,541,1416,965))
    label(d,(43,554),"BIRD'S-EYE VIEW",B20)
    label(d,(857,558),"Rectified cam0   |   visible points",F16,MUTED,"ra")
    # Equal scales: 4.5 px/m; 60 x 75 m, centered inside left panel.
    px_per_m=4.5; cx=449.; bottom=927.; left=cx+XMIN*px_per_m; right=cx+XMAX*px_per_m
    top=bottom-ZMAX*px_per_m
    d.rectangle((left,top,right,bottom),fill=(10,19,32),outline=LINE)
    def xy(x,z): return cx+x*px_per_m,bottom-z*px_per_m
    for z in range(0,76,15):
        _,yy=xy(0,z); d.line((left,yy,right,yy),fill=LINE,width=1)
        label(d,(left-8,yy),str(z),F14,MUTED,"rm")
    for x in range(-30,31,10):
        xx,_=xy(x,0); d.line((xx,top,xx,bottom),fill=LINE,width=1)
        label(d,(xx,bottom+6),str(x),F14,MUTED,"ma")
    label(d,(right+20,top+7),"Z forward (m)",F14,MUTED)
    label(d,(right+20,bottom-18),"X right (m)",F14,MUTED)
    mask=(xyz[:,0]>=XMIN)&(xyz[:,0]<=XMAX)&(xyz[:,2]>=ZMIN)&(xyz[:,2]<=ZMAX)
    points=xyz[mask][::2]
    for p,color in zip(points,point_colors(points[:,2])):
        xx,yy=xy(p[0],p[2]); d.point((round(xx),round(yy)),fill=tuple(int(c) for c in color))
    d.polygon([(cx,bottom-8),(cx-6,bottom),(cx+6,bottom)],fill=WHITE)
    outside=0
    for item in rec["detections"]:
        if item["position_m"] is None: continue
        x,_,z=item["position_m"]
        if not(XMIN<=x<=XMAX and ZMIN<=z<=ZMAX): outside+=1; continue
        xx,yy=xy(x,z); color=COLORS[item["class_id"]]
        d.ellipse((xx-5,yy-5,xx+5,yy+5),outline=color,width=2,fill=BG)
        d.line((xx-8,yy,xx+8,yy),fill=color,width=2)
        d.line((xx,yy-8,xx,yy+8),fill=color,width=2)
    label(d,(42,619),"+  Estimated position",F16,WHITE)
    label(d,(42,643),"No size / orientation inferred",F14,MUTED)
    label(d,(42,667),"Display bounds: ±30 × 75 m",F14,MUTED)
    if outside: label(d,(42,691),f"{outside} estimates outside view",F14,MUTED)
    # Per-frame metrics (no GT accuracy is claimed)
    det=rec["detections"]; good=[q for q in det if q["position_m"] is not None]
    label(d,(916,554),"SCENE TELEMETRY",B20)
    label(d,(916,592),"Detections",F16,MUTED); label(d,(916,615),len(det),B28)
    label(d,(1156,592),"With depth",F16,MUTED); label(d,(1156,615),len(good),B28)
    counts=Counter(q["class_name"] for q in det)
    for i,n in enumerate(NAMES):
        y=661+i*29; color=COLORS[i]
        d.ellipse((918,y+4,928,y+14),fill=color)
        label(d,(939,y),n,F18); label(d,(1394,y),counts[n],B18,WHITE,"ra")
    d.line((916,752,1395,752),fill=LINE,width=1)
    label(d,(916,766),"Raw LiDAR",F16,MUTED)
    label(d,(1394,766),f"{rec['raw_points']:,}",B18,WHITE,"ra")
    label(d,(916,794),"In camera view",F16,MUTED)
    label(d,(1394,794),f"{rec['projected_points']:,}",B18,WHITE,"ra")
    label(d,(916,822),"Camera / LiDAR Δt",F16,MUTED)
    label(d,(1394,822),f"{abs(meta['camera_lidar_delta_ms']):.2f} ms",B18,WHITE,"ra")
    label(d,(916,850),"YOLO inference",F16,MUTED)
    label(d,(1394,850),f"{rec['times_ms']['inference_ms']:.1f} ms",B18,WHITE,"ra")
    ms=rec["times_ms"]["projection_ms"]+rec["times_ms"]["association_estimation_ms"]
    label(d,(916,878),"Geometry + localization",F16,MUTED)
    label(d,(1394,878),f"{ms:.1f} ms",B18,WHITE,"ra")
    near=min(good,key=lambda q:q["distance_m"],default=None)
    label(d,(916,914),"Nearest estimate (range)",F16,MUTED)
    label(d,(1394,914),"—" if near is None else f"{near['distance_m']:.1f} m",B20,WHITE,"ra")
    label(d,(26,976),"Frozen YOLO11n + median_all  •  raw LiDAR estimation  •  display-only thinning",F14,MUTED)
    label(d,(1414,976),"Frame-wise inference  |  Not tracking or live streaming",F14,MUTED,"ra")
    return canvas

# 5. Offline H.264 replay; one output image for each recorded pair, in original order.
def verify_video(p,expected,fps):
    r=subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
          "-show_entries","stream=codec_name,width,height,nb_read_frames,avg_frame_rate,duration",
          "-of","json",str(p)])
    s=json.loads(r)["streams"][0]
    a,b=map(int,s["avg_frame_rate"].split("/"))
    assert s["codec_name"]=="h264" and int(s["width"])==WIDTH and int(s["height"])==HEIGHT
    assert int(s["nb_read_frames"])==expected and abs(a/b-fps)<1e-4
    return dict(frames=expected,fps=a/b,duration_seconds=float(s["duration"]),
                codec="h264",width=WIDTH,height=HEIGHT)

def encode_video(fs,recs,local,res,cal,geom,estimate,cfg):
    assert shutil.which("ffmpeg") and shutil.which("ffprobe"),"ffmpeg and ffprobe required."
    fps=1/float(np.median(np.diff(np.array([r["camera_timestamp_ns"] for r in fs],dtype=np.int64))*1e-9))
    target=local/"spatialsense_replay.partial.mp4"
    log=local/"ffmpeg_09b.log"
    preview_indices={0,len(fs)//2,len(fs)-1}
    with log.open("wb") as err:
        proc=subprocess.Popen(["ffmpeg","-nostdin","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24",
            "-s",f"{WIDTH}x{HEIGHT}","-r",f"{fps:.8f}","-i","pipe:0","-an","-c:v","libx264",
            "-preset","fast","-crf","21","-pix_fmt","yuv420p","-movflags","+faststart",
            "-threads","2",str(target)],stdin=subprocess.PIPE,stderr=err)
        try:
            for i,(r,rec) in enumerate(zip(fs,recs)):
                fid=r["frame_id"]
                with Image.open(local/(fid+".png")) as im: image=im.convert("RGB")
                raw=geom["points_from"]((local/(fid+".bin")).read_bytes())
                uv,xyz,_=geom["project"](raw[:,:3],cal)
                assert len(uv)==rec["projected_points"]
                # Recompute positions from the stored predictions and verified raw geometry.
                # This validates recovered records without running the network again.
                again=localize(uv,xyz,boxes_from(rec["detections"]),estimate,cfg)
                assert len(again)==len(rec["detections"])
                for a,b in zip(again,rec["detections"]):
                    assert a["candidate_count"]==b["candidate_count"] and a["used_points"]==b["used_points"]
                    if a["position_m"] is None: assert b["position_m"] is None
                    else: assert b["position_m"] is not None and np.allclose(a["position_m"],b["position_m"],atol=1e-9,rtol=1e-9)
                frame=dashboard(image,uv,xyz,rec,r,i,len(fs),cfg["drive"])
                if i in preview_indices:
                    buf=BytesIO(); frame.save(buf,format="PNG"); atomic(res/f"preview_{fid}.png",buf.getvalue())
                proc.stdin.write(frame.tobytes())
                if (i+1)%25==0 or i+1==len(fs): print(f"Rendering replay: {i+1}/{len(fs)}",flush=True)
            proc.stdin.close()
            assert proc.wait()==0,"Encoding failed; inspect "+str(log)
        except BaseException:
            if proc.stdin and not proc.stdin.closed:
                try: proc.stdin.close()
                except OSError: pass
            if proc.poll() is None: proc.kill()
            proc.wait()
            raise
    info=verify_video(target,len(fs),fps)
    output=res/"SpatialSense_KITTI_replay.mp4"
    assert shutil.disk_usage(res).free>target.stat().st_size+64*1024**2,"Free Drive space for replay MP4."
    temp=output.with_name(output.name+".part")
    shutil.copyfile(target,temp)
    assert digest(temp)==digest(target)
    temp.replace(output)
    info.update(path=str(output),bytes=output.stat().st_size,sha256=digest(output),
                playback_timing="constant rate from median camera period; actual timestamp shown per frame")
    print("Replay video verified:",output,flush=True)
    return info

# 6. Export prediction and processing reports. These are not accuracy metrics without annotations.
def tables(fs,recs,res):
    rows=[]; fr=[]
    for r,rec in zip(fs,recs):
        det=rec["detections"]; good=sum(d["position_m"] is not None for d in det)
        fr.append(dict(frame_id=r["frame_id"],timestamp_ns=r["camera_timestamp_ns"],
                    relative_time_s=r["relative_time_s"],camera_lidar_delta_ms=r["camera_lidar_delta_ms"],
                    raw_points=rec["raw_points"],projected_points=rec["projected_points"],
                    detections=len(det),localized=good,device=rec["device"],**rec["times_ms"]))
        for d in det:
            pos=d["position_m"] or [None,None,None]
            rows.append(dict(frame_id=r["frame_id"],timestamp_ns=r["camera_timestamp_ns"],
                relative_time_s=r["relative_time_s"],detection_id=d["detection_id"],class_name=d["class_name"],
                class_id=d["class_id"],confidence=d["confidence"],x1=d["box"][0],y1=d["box"][1],
                x2=d["box"][2],y2=d["box"][3],candidate_count=d["candidate_count"],used_points=d["used_points"],
                success=d["position_m"] is not None,est_x=pos[0],est_y=pos[1],est_z=pos[2],
                depth_m=d["depth_m"],distance_m=d["distance_m"]))
    cols=["frame_id","timestamp_ns","relative_time_s","detection_id","class_name","class_id","confidence",
          "x1","y1","x2","y2","candidate_count","used_points","success","est_x","est_y","est_z","depth_m","distance_m"]
    p=pd.DataFrame(rows,columns=cols); f=pd.DataFrame(fr)
    assert len(f)==len(fs) and f.detections.sum()==len(p)
    atomic(res/"detections.csv",p.to_csv(index=False).encode())
    atomic(res/"frame_metrics.csv",f.to_csv(index=False).encode())
    summary=[]
    for n in ["All"]+NAMES:
        q=p if n=="All" else p[p.class_name==n]
        n_good=int(q.success.sum())
        summary.append(dict(class_name=n,detections=len(q),localized=n_good,
                            support_pct=100*n_good/len(q) if len(q) else None))
    atomic(res/"coverage.csv",pd.DataFrame(summary).to_csv(index=False).encode())
    f["compute_component_sum_ms"]=f.preprocess_ms+f.inference_ms+f.postprocess_ms+f.projection_ms+f.association_estimation_ms
    f["local_pipeline_allocated_ms"]=f.batch_wall_per_image_ms+f.local_cloud_read_ms+f.projection_ms+f.association_estimation_ms
    keys=TIMES+["compute_component_sum_ms","local_pipeline_allocated_ms"]
    stats={k:dict(median=float(f[k].median()),p95=float(f[k].quantile(.95))) for k in keys}
    atomic(res/"timing_summary.csv",pd.DataFrame(stats).T.rename_axis("metric").to_csv().encode())
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
    print(pd.DataFrame(stats).T.round(3).to_string(),flush=True)
    return summary,stats,int((f.detections==0).sum())

def self_test(geom,estimate,cfg):
    cal=dict(P2=[[100.,0,50,-10],[0,100,40,0],[0,0,1,0]],
        T_rect0_velo=[[1.,0,0,.2],[0,1,0,0],[0,0,1,0],[0,0,0,1]],image_wh=[100,80])
    uv,xyz,idx=geom["project"](np.array([[0,0,2],[0,0,-1],[100,0,2]],float),cal)
    assert np.allclose(uv,[[55,40]]) and idx.tolist()==[0] and np.allclose(xyz,[[.2,0,2]])
    uv=np.array([[10.,10.],[11,11],[12,12],[50,50],[30,30]])
    xyz=np.array([[1.,0,8],[1,1,10],[1,2,12],[10,0,80],[5,0,50]])
    boxes=np.array([[0,0,30,30,.9,0],[10,10,12,12,.8,1],[70,70,80,80,.7,2]])
    a=localize(uv,xyz,boxes,estimate,cfg)
    assert a[0]["position_m"]==[1.,1.,10.] and a[0]["candidate_count"]==3
    assert a[1]["position_m"] is None and a[1]["candidate_count"]==2
    assert a[2]["position_m"] is None and a[2]["candidate_count"]==0
    assert localize(uv,xyz,np.empty((0,6)),estimate,cfg)==[]
    assert np.isclose(a[0]["distance_m"],np.sqrt(102.))
    print("Projection / 2D box boundaries / raw median / missing support: PASS",flush=True)

def main(root=ROOT):
    status,m,cal,base,weights,geom,estimate,cfg=inputs(root)
    self_test(geom,estimate,cfg)
    fs=m["frames"]; drive=m["drive"]; out=root/"outputs/kitti/raw_demo"
    res=out/drive/"dynamic_inference_v1"; res.mkdir(parents=True,exist_ok=True)
    ident=sha(json.dumps(cfg,sort_keys=True).encode())
    config=res/"inference_config.json"; cache=res/"frames"
    if config.exists(): assert load(config)==cfg,"Existing inference config differs; preserve old run."
    else:
        assert not cache.exists() or not any(cache.glob("*.json")),"Unidentified checkpoints."
        save(config,cfg)
    local=Path("/content/datasets/spatialsense_09b")/ident[:16]
    restore(base,fs,local,geom,cal)
    recs=run_inference(fs,local,cache,ident,cal,geom,estimate,cfg,weights)
    summary,stats,empty=tables(fs,recs,res)
    assert summary[0]["detections"]>0,"No detections in sequence; review."
    assert summary[0]["localized"]>0,"No supported 3D positions; review."
    report_path=res/"stage09b_status.json"
    # Reuse only a complete, independently verified video associated with this exact run.
    cache_sha=sha("".join(digest(cache/(r["frame_id"]+".json")) for r in fs).encode())
    old=load(report_path) if report_path.exists() else None
    if old and old.get("stage_09B")=="CHECKS_PASS" and old.get("identity")==ident and old.get("frame_checkpoints_sha256")==cache_sha:
        v=old["video"]
        p=Path(v["path"])
        if p.is_file() and digest(p)==v["sha256"]:
            verify_video(p,len(fs),v["fps"]); video=v
            print("Existing verified replay reused.",flush=True)
        else: video=encode_video(fs,recs,local,res,cal,geom,estimate,cfg)
    else: video=encode_video(fs,recs,local,res,cal,geom,estimate,cfg)
    report=dict(stage_09B="CHECKS_PASS",dataset="KITTI Raw",drive=drive,
        frames=len(fs),recording_duration_seconds=status["duration_seconds"],identity=ident,
        frame_checkpoints_sha256=cache_sha,config=str(config),manifest=status["manifest"],
        weights_sha256=cfg["weights_sha256"],frozen_policy_sha256=cfg["policy_sha256"],
        method=cfg["method"],input_lidar="raw",classes=NAMES,summary=summary,frames_no_detections=empty,
        frame_csv=str(res/"frame_metrics.csv"),detections_csv=str(res/"detections.csv"),checkpoint_dir=str(cache),
        timing_summary_ms=stats,devices=sorted({r["device"] for r in recs}),video=video,
        preview_images=[str(res/f"preview_{fs[i]['frame_id']}.png") for i in (0,len(fs)//2,len(fs)-1)],
        timing_scope="batched YOLO timings and geometry; allocated batch wall includes local image loading and warmup; excludes Drive restore, display, encoding, and checkpoint I/O",
        alignment_visual_review="three Stage 09A samples visually consistent in supplied preview; not measured reprojection accuracy",
        ground_truth_used=False,depth_error="NOT_MEASURED",mAP="NOT_MEASURED",
        full_3d_detection=False,tracking=False,real_time_live=False,
        playback_scope="offline replay of fresh inference on independent recording; no object identities or dimensions",
        visual_review="PENDING",verified_at_utc=datetime.now(timezone.utc).isoformat())
    save(report_path,report); save(out/"stage09b_status.json",report)
    print(json.dumps(report,indent=2),flush=True)
    print("STAGE 09B CHECKS: PASS — inspect the video and previews",flush=True)
    try:
        from IPython.display import display, Video
        with Image.open(report["preview_images"][1]) as im: display(im.copy())
        # Embed only a bounded-size video to avoid a huge notebook.
        if video["bytes"] < 35*1024**2:
            display(Video(video["path"],embed=True,width=1100))
        else: print("Video saved in Drive. Open MP4 from the output folder.")
    except Exception as e:
        print("Notebook preview unavailable; saved results are intact:",type(e).__name__)

if __name__=="__main__":
    from google.colab import drive
    drive.mount("/content/drive")
    main()
