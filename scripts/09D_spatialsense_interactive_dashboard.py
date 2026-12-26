"""SpatialSense 09D — private offline interactive dashboard.
Run in Colab after 09A/B/C. No network, training, inference, filter rerun, or new alignment.
Input: original checked RGB/LiDAR pairs, frozen detections and trajectories.
Output: a standalone HTML (contains dataset excerpts; keep private) and audit JSON.
"""
from pathlib import Path
from io import BytesIO
from datetime import datetime, timezone
import base64, hashlib, json, math, runpy, shutil, sys
import numpy as np
from PIL import Image

ROOT = Path("/content/drive/MyDrive/SpatialSense")
SCRIPT_B = "c081d58348a71e946664e429a9d9a4722b81c196e7bd04d6dcc8ec8e3105d0db"
SCRIPT_C = "1cf7800d07426f8b06f2cdf9b2ffd08859068f7d4d5850d4a5a576736c7b6fe0"
DISPLAY_MAX = 3500
REVISION = 1

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def digest(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(4*1024**2), b""): h.update(b)
    return h.hexdigest()

def sha(b): return hashlib.sha256(b).hexdigest()
def load(p): return json.loads(Path(p).read_text())
def canonical(o): return json.dumps(o, sort_keys=True, allow_nan=False).encode()
def atomic(p, blob):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    part = p.with_name(p.name + ".part")
    part.write_bytes(blob)
    require(digest(part)==sha(blob), "Write checksum failed.")
    part.replace(p)
def b64(b): return base64.b64encode(b).decode("ascii")

def checked_script(root, name, expected):
    p = root/"scripts"/name
    require(p.is_file() and digest(p)==expected, f"Missing or modified original script: {p}")
    return runpy.run_path(str(p), run_name="spatialsense_dashboard_"+name[:3])

# 1. Load verified source state. Use the exact calibration and prediction policy from 09B.
def scene_sources(root):
    b = checked_script(root, "09B_kitti_dynamic_inference.py", SCRIPT_B)
    a, m, cal, base, _, geom, estimate, cfg = b["inputs"](root)
    r = load(root/"outputs/kitti/raw_demo/stage09b_status.json")
    ident = sha(canonical(cfg))
    require(r["stage_09B"]=="CHECKS_PASS" and r["identity"]==ident, "09B not verified.")
    require(r["drive"]==m["drive"] and r["frames"]==len(m["frames"]), "Drive mismatch.")
    require(r["ground_truth_used"] is False and r["tracking"] is False, "Unexpected inference scope.")
    require(r["weights_sha256"]==cfg["weights_sha256"] and r["frozen_policy_sha256"]==cfg["policy_sha256"], "Frozen policy mismatch.")
    require(load(r["config"])==cfg, "Inference configuration mismatch.")
    files = [Path(r["checkpoint_dir"])/(f["frame_id"]+".json") for f in m["frames"]]
    require(sha("".join(digest(p) for p in files).encode())==r["frame_checkpoints_sha256"], "Prediction checkpoints changed.")
    return b,a,m,cal,base,geom,estimate,cfg,r,files

def scene_header(a,r,cal):
    return dict(sequence=r["drive"], image_wh=cal["image_wh"], summary=r["summary"],
                timing=r["timing_summary_ms"], sync_max_ms=a["max_camera_lidar_delta_ms"],
                duration=a["duration_seconds"], method=r["method"], weights=r["weights_sha256"],
                scope="Recorded KITTI Raw; no tracking, full 3D boxes, or ground-truth accuracy.",
                cloud="Camera-visible raw points, display sample only (max 3500 per frame).")

def encode_points(uv, xyz, limit=DISPLAY_MAX):
    require(uv.shape==(len(xyz),2) and xyz.shape==(len(xyz),3), "Point shape mismatch.")
    require(np.isfinite(uv).all() and np.isfinite(xyz).all(), "Nonfinite point.")
    # Uniform deterministic sample of the camera-visible scan, NOT the estimation input.
    n=min(len(xyz),limit)
    ids=np.linspace(0,len(xyz)-1,n,dtype=int) if n else np.empty(0,dtype=int)
    values=np.column_stack((xyz[ids],uv[ids])).astype("<f4")
    return b64(values.tobytes()), n

def extract_scene(s):
    b,a,m,cal,base,geom,estimate,cfg,r,files=s
    frames=[]; total=0; localized=0
    for i,(f,p) in enumerate(zip(m["frames"],files),1):
        rec=b["read_record"](p,f,r["identity"],cal,cfg)
        image_bytes=b["check_bytes"](base/f["image"]["file"],f["image"])
        raw_bytes=b["check_bytes"](base/f["lidar"]["file"],f["lidar"])
        raw=geom["points_from"](raw_bytes)
        uv, xyz, _=geom["project"](raw[:,:3],cal)
        require(len(raw)==rec["raw_points"] and len(xyz)==rec["projected_points"], "Point count mismatch.")
        # Geometry-only consistency check against the frozen detections. Never call YOLO.
        checked=b["localize"](uv,xyz,b["boxes_from"](rec["detections"]),estimate,cfg)
        for old,new in zip(rec["detections"],checked,strict=True):
            require(old["candidate_count"]==new["candidate_count"] and old["used_points"]==new["used_points"], "Association mismatch.")
            x,y=old["position_m"],new["position_m"]
            require((x is None and y is None) or (x is not None and y is not None and np.allclose(x,y,rtol=1e-9,atol=1e-9)), "Stored location mismatch.")
        with Image.open(BytesIO(image_bytes)) as img:
            require(list(img.size)==cal["image_wh"], "Image dimensions changed.")
            buf=BytesIO(); img.convert("RGB").save(buf,format="JPEG",quality=85,optimize=True)
        pc,n=encode_points(uv,xyz)
        frames.append(dict(id=f["frame_id"], t=f["relative_time_s"], sync=f["camera_lidar_delta_ms"],
            rgb=b64(buf.getvalue()), cloud=pc, sample_count=n, raw=rec["raw_points"],
            visible=rec["projected_points"], detections=rec["detections"], timings=rec["times_ms"]))
        total+=len(rec["detections"]); localized+=sum(d["position_m"] is not None for d in rec["detections"])
        if i%10==0 or i==len(files): print(f"KITTI verified / packed: {i}/{len(files)}",flush=True)
    require(total==r["summary"][0]["detections"] and localized==r["summary"][0]["localized"], "Detection summary mismatch.")
    return dict(**scene_header(a,r,cal),frames=frames)

# 2. Frozen ESKF and disconnected VO; copy saved alignment and validity masks, not new poses.
def nullable(a):
    a=np.asarray(a)
    return np.where(np.isfinite(a),a,None).tolist()

def motion_sources(root):
    c=checked_script(root,"09C_tum_vi_trajectory_replay.py",SCRIPT_C)
    d=c["read_sources"](root)
    p=root/"outputs/tum_vi/room4_512_16/trajectory_replay_v1"
    r=load(p/"stage09c_status.json"); cfg=load(p/"replay_config.json")
    require(r["stage_09C"]=="CHECKS_PASS" and r["inputs"]==d["hashes"],"09C inputs changed.")
    require(sha(canonical(cfg))==r["identity"] and cfg["script_sha256"]==SCRIPT_C,"09C replay identity mismatch.")
    require(r["reference_used_for_estimation"] is False and r["visual_gap_preserved"] is True,"Invalid replay scope.")
    data=Path(r["data_path"])
    require(digest(data)==r["data_sha256"], "09C replay states changed.")
    with np.load(data,allow_pickle=False) as saved:
        require(str(saved["identity"].item())==r["identity"],"Replay state identity mismatch.")
        for k in ("t","seg","ea","va","gt","et","vt","full","common","status","velocity","std","nis","filter_ms"):
            x,y=saved[k],d[k]
            require(np.array_equal(x,y) if x.dtype.kind in "USbiu" else np.allclose(x,y,equal_nan=True,atol=1e-9,rtol=1e-9),f"Replay content differs: {k}")
    return d,r

def extract_motion(d,r):
    n=int(d["init"]); t=(d["t"]-d["t"][0])*1e-9
    mask=slice(n,None)
    # A null is never drawn as zero. Non-primary VO resumes only as relative filter updates.
    e,v,g=[nullable(d[k][mask,:3,3]) for k in ("ea","va","gt")]
    rows=[]
    for j,i in enumerate(range(n,len(t))):
        rows.append(dict(id=i,t=float(t[i]),segment=int(d["seg"][i]),status=str(d["status"][i]),
           e=e[j],v=v[j],g=g[j],ee=nullable(d["et"][i]),ve=nullable(d["vt"][i]),
           speed=float(np.linalg.norm(d["velocity"][i])),ms=nullable(d["filter_ms"][i]),
           ref=bool(d["full"][i]),common=bool(d["common"][i]),
           rot=nullable(d["ea"][i,:3,:3])))
    require(sum(x["segment"]<0 for x in rows)==r["gap_source_frames"],"Gap lost.")
    require(sum(x["ref"] for x in rows)==r["full_reference_frames"],"Reference mask lost.")
    require(sum(x["common"] for x in rows)==r["common_reference_frames"],"Common mask lost.")
    metrics={k:r[k] for k in ("common_eskf_ate_rmse_m","common_vo_ate_rmse_m","full_eskf_ate_rmse_m",
          "common_reference_frames","full_reference_frames","gap_source_frames","visual_connected_coverage_pct",
          "eskf_numerical_coverage_pct","common_ate_change_pct")}
    return dict(sequence=r["sequence"], metrics=metrics, frames=rows,
                scope="Evaluation-aligned recorded states. Not online VIO or a new accuracy experiment.")

HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark"><title>SpatialSense | Interactive replay</title>
<style>
:root{--bg:#090f18;--panel:#111c2a;--line:#26394a;--muted:#a2b4c4;--text:#edf5fb;--cyan:#58baff;--green:#55e4b0;--amber:#ffba66}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px system-ui,-apple-system,Segoe UI,sans-serif}
header{padding:19px 28px;display:flex;align-items:center;justify-content:space-between;gap:16px;border-bottom:1px solid var(--line)}
.brand{font-weight:750;font-size:25px;letter-spacing:-.7px}.sub{font-size:12px;color:var(--muted);margin-top:4px}
.private{color:var(--green);font-size:12px;border:1px solid #285345;padding:8px 12px;border-radius:6px}
main{padding:18px 26px 28px;max-width:1600px;margin:auto}.tabs,.controls,.legends{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
button,select{font:inherit;color:var(--text);background:#1a2a3b;border:1px solid #385067;border-radius:6px;padding:8px 13px;cursor:pointer}button:hover,select:hover{background:#263d53}button.active{background:#154965;border-color:#59baff;color:white}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--cyan);outline-offset:2px}
.heading{display:flex;justify-content:space-between;align-items:end;gap:12px;margin:18px 0 12px;flex-wrap:wrap}h1{font-size:23px;letter-spacing:-.4px;margin:0 0 5px}h2{font-size:15px;margin:0;font-weight:700}.note{color:var(--muted);font-size:12px;line-height:1.5}
.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:12px 0}.kpi,.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.kpi{padding:13px 15px}.kpi span{display:block;color:var(--muted);font-size:12px}.kpi strong{margin:5px 0 1px;font-size:23px;font-weight:650;display:block;font-variant-numeric:tabular-nums}
.controls{padding:12px 14px;background:var(--panel);border:1px solid var(--line);border-radius:9px;margin-bottom:12px}.controls input[type=range]{flex:1;min-width:130px;accent-color:var(--cyan)}.clock{min-width:114px;font-variant-numeric:tabular-nums}
.top-grid{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:12px}.below{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-top:12px}.card-head{padding:12px 15px;border-bottom:1px solid var(--line);display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}.card-body{padding:12px 15px}.card footer{padding:9px 15px;border-top:1px solid var(--line)}
canvas{display:block;width:100%;background:#0b1420;touch-action:none}.rgb{aspect-ratio:1226/370;height:auto;background:#080c12}.view{height:350px}.bird{height:350px}.error{height:265px}.motion3{height:415px}
.toggle{display:inline-flex;gap:5px;align-items:center;font-size:12px;color:var(--muted);cursor:pointer}.toggle input{accent-color:var(--cyan)}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}
.table-scroll{max-height:255px;overflow:auto;min-width:0}table{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:8px 9px;border-bottom:1px solid var(--line);white-space:nowrap}th{position:sticky;top:0;background:#19283a;color:var(--muted)}tbody tr:hover{background:#1b2d42;cursor:pointer}
.state{font-weight:650;color:var(--green);font-size:14px}.warn{color:var(--amber)}.muted{color:var(--muted)}.legend-line{font-size:12px;color:var(--muted);white-space:nowrap}.detail{display:grid;grid-template-columns:1fr auto;gap:9px;font-size:13px}.detail b{font-variant-numeric:tabular-nums}
#motion[hidden],#scene[hidden]{display:none}#error-banner{padding:14px;background:#491e25;color:#ffd9dd;display:none}.footer{margin:16px 0 0;color:var(--muted);font-size:12px;line-height:1.65}
@media(max-width:900px){main{padding:12px}header{padding:14px}.top-grid,.below{grid-template-columns:minmax(0,1fr)}.kpis{grid-template-columns:repeat(2,1fr)}.view,.bird,.motion3{height:330px}}
</style></head><body>
<header><div><div class="brand">SpatialSense<span style="color:var(--cyan)">.</span></div><div class="sub">3D robotic perception &amp; multi-sensor fusion</div></div><span class="private">PRIVATE / OFFLINE REPLAY</span></header>
<div id="error-banner" role="alert"></div>
<main>
<div class="tabs" role="tablist" aria-label="Independent experiments"><button id="tab-scene" class="active" role="tab" aria-selected="true">A · Scene perception / KITTI</button><button id="tab-motion" role="tab" aria-selected="false">B · State estimation / TUM VI</button></div>
<div class="heading"><div><h1 id="head-title"></h1><div class="note" id="head-sub"></div></div><div class="note" id="head-status"></div></div>
<div id="kpis" class="kpis"></div>
<div class="controls"><button id="prev" aria-label="Previous frame">Prev</button><button id="play">Play</button><button id="next" aria-label="Next frame">Next</button><input type="range" id="seek" min="0" value="0" aria-label="Replay frame"><span class="clock" id="clock"></span><select id="speed" aria-label="Playback speed"><option value=".25">0.25x</option><option value=".5">0.5x</option><option value="1" selected>1x</option><option value="2">2x</option><option value="3">3x</option></select></div>
<section id="scene">
<div class="top-grid"><div class="card"><div class="card-head"><h2>RGB / 2D detections</h2><div class="legends"><label class="toggle"><input id="overlay" type="checkbox">LiDAR overlay</label><label class="toggle"><input id="boxes" type="checkbox" checked>Boxes</label></div></div><canvas id="rgb" class="rgb" aria-label="RGB camera and detection boxes"></canvas><div class="card-body"><div id="classes" class="legends"></div><p class="note">D1, D2... identify detections in the current frame only. Select any table row to highlight it across views.</p><div class="table-scroll"><table><thead><tr><th>Detection</th><th>Conf.</th><th>Z (m)</th><th>Range (m)</th><th>XYZ (m)</th><th>Pts</th></tr></thead><tbody id="det-table"></tbody></table></div></div></div>
<div class="card"><div class="card-head"><h2>3D scene / camera-visible cloud</h2><button id="reset-a">Reset view</button></div><canvas class="view" id="scene3" aria-label="Interactive 3D point cloud"></canvas><footer class="note">Drag to orbit · scroll to zoom · cyan points are measured LiDAR · colored markers are estimated positions, not 3D boxes.</footer></div></div>
<div class="below"><div class="card"><div class="card-head"><h2>Bird's-eye view (X / Z)</h2><span class="note">Metres · fixed scale</span></div><canvas class="bird" id="bev" aria-label="Birds eye view"></canvas><footer class="note">Rectified cam0: X right, Y down, Z forward. Display ROI: X ±30 m, Z 0–75 m. Estimates outside ROI remain in table.</footer></div>
<div class="card"><div class="card-head"><h2>Frame diagnostics</h2><span class="note">Frozen Stage 09B</span></div><div class="card-body"><div class="detail" id="scene-detail"></div></div><footer class="note">Raw LiDAR was used for the estimates; point thinning is for display only. Timing excludes storage restoration and browser rendering. This is not a live robot.</footer></div></div>
</section>
<section id="motion" hidden>
<div class="top-grid"><div class="card"><div class="card-head"><h2>3D trajectory / SE(3) evaluation frame</h2><button id="reset-b">Reset view</button></div><canvas class="motion3" id="motion3" aria-label="Interactive three dimensional trajectory"></canvas><footer class="note">Drag to rotate · scroll to zoom · axes at current ESKF pose · reference alignment is evaluation-only.</footer></div>
<div class="card"><div class="card-head"><h2>XY trajectory</h2><span class="note">Metres · equal axis scale</span></div><canvas class="motion3" id="xy" aria-label="XY trajectory"></canvas><footer><div id="motion-legend" class="legends"></div></footer></div></div>
<div class="below"><div class="card"><div class="card-head"><h2>Absolute position error</h2><span class="note">Reference-valid times only</span></div><canvas class="error" id="error" aria-label="Position error over time"></canvas><footer class="note">Missing values are not interpolated. Shaded band marks loss of visual tracking.</footer></div>
<div class="card"><div class="card-head"><h2>State &amp; evaluation</h2><span id="update" class="state"></span></div><div class="card-body"><p id="segment" class="note"></p><div class="detail" id="motion-detail"></div></div><footer class="note">VO after the gap has a disconnected origin and is not drawn as a global trajectory. ESKF numerical coverage is not accuracy.</footer></div></div>
</section>
<div class="footer">Independent recordings. KITTI and TUM VI are never synchronized with one another. No network calls; no new inference or filter execution. Source point and image excerpts are included for private non-public review only.</div>
</main>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
"use strict";
const D=JSON.parse(document.getElementById("payload").textContent);
const $=id=>document.getElementById(id), C=["#55e4b0","#ffba66","#58baff"], PC=["#e4ecf4","#ffba66","#58baff"];
const names=["Car","Pedestrian","Cyclist"], paths=["g","v","e"];
let tab="scene", index={scene:0,motion:0}, playing=false, base=0, started=0, selected=null, lastFrame=-1, imageToken=0;
let enabled=[true,true,true], motionEnabled=[true,true,true], sceneView={yaw:-.43,pitch:.55,zoom:1}, motionView={yaw:.58,pitch:.63,zoom:1};
let cachedCloud=null, cloudId=-1, rgbImage=null;
let errorBanner=e=>{$("error-banner").style.display="block";$("error-banner").textContent="Viewer error: "+e; console.error(e);};
window.addEventListener("error",e=>errorBanner(e.message));
function f(x,n=2){return x===null||x===undefined||!Number.isFinite(x)?"N/A":Number(x).toFixed(n)}
function ok(p){return Array.isArray(p)&&p.length===3&&p.every(x=>x!==null&&Number.isFinite(x))}
function current(){return D[tab].frames[index[tab]]}
function fitCanvas(el){const r=el.getBoundingClientRect(),w=Math.max(1,r.width),h=Math.max(1,r.height),d=Math.min(2,window.devicePixelRatio||1);if(el.width!==Math.round(w*d)||el.height!==Math.round(h*d)){el.width=Math.round(w*d);el.height=Math.round(h*d)}let cx=el.getContext("2d");cx.setTransform(el.width/w,0,0,el.height/h,0,0);cx.clearRect(0,0,w,h);return [cx,w,h]}
function line(c,a,b,col="#26394a",width=1){c.strokeStyle=col;c.lineWidth=width;c.beginPath();c.moveTo(...a);c.lineTo(...b);c.stroke()}
function dot(c,p,col,r=3){c.fillStyle=col;c.beginPath();c.arc(p[0],p[1],r,0,Math.PI*2);c.fill()}
function label(c,p,s,col="#a2b4c4",size=11){c.font=size+"px system-ui";c.fillStyle=col;c.fillText(s,p[0],p[1])}
function details(id,arr){$(id).replaceChildren(...arr.flatMap(([k,v])=>{let a=document.createElement("span"),b=document.createElement("b");a.className="muted";a.textContent=k;b.textContent=v;return[a,b]}))}
function kpis(rows){$("kpis").replaceChildren(...rows.map(([k,v])=>{let a=document.createElement("div");a.className="kpi";let s=document.createElement("span"),b=document.createElement("strong");s.textContent=k;b.textContent=v;a.append(s,b);return a}))}
function setSeek(){let fs=D[tab].frames,i=index[tab];$("seek").max=fs.length-1;$("seek").value=i;$("clock").textContent=f(fs[i].t,2)+" s · "+(i+1)+"/"+fs.length}
function pause(){playing=false;$("play").textContent="Play"}
function rebased(){base=current().t;started=performance.now()}
function choose(i){let x=Math.max(0,Math.min(D[tab].frames.length-1,Math.trunc(i)));if(x!==index[tab]){index[tab]=x;selected=null;render()}else setSeek()}
function switchTab(t){pause();tab=t;selected=null;$("scene").hidden=t!=="scene";$("motion").hidden=t!=="motion";for(let k of ["scene","motion"]){$("tab-"+k).classList.toggle("active",k===t);$("tab-"+k).setAttribute("aria-selected",String(k===t))}render()}
function tick(now){if(playing){const fs=D[tab].frames,t=base+(now-started)*.001*Number($("speed").value);let l=0,h=fs.length;while(l<h){let m=(l+h)>>1;if(fs[m].t<=t)l=m+1;else h=m}choose(l-1);if(t>=fs.at(-1).t)pause()}requestAnimationFrame(tick)}
$("play").onclick=()=>{if(playing){pause();return}if(index[tab]===D[tab].frames.length-1)choose(0);playing=true;$("play").textContent="Pause";rebased()};
$("seek").oninput=e=>{pause();choose(Number(e.target.value))};$("prev").onclick=()=>{pause();choose(index[tab]-1)};$("next").onclick=()=>{pause();choose(index[tab]+1)};$("speed").onchange=()=>{if(playing)rebased()};$("tab-scene").onclick=()=>switchTab("scene");$("tab-motion").onclick=()=>switchTab("motion");
function toggles(container,labels,cols,values,callback){labels.forEach((s,i)=>{let l=document.createElement("label"),a=document.createElement("input"),b=document.createElement("span");l.className="toggle";a.type="checkbox";a.checked=true;b.style.color=cols[i];b.textContent=s;a.onchange=()=>{values[i]=a.checked;callback()};l.append(a,b);$(container).append(l)})}
toggles("classes",names,C,enabled,()=>render());toggles("motion-legend",["Reference","Visual-only primary","ESKF"],PC,motionEnabled,()=>render());
function pc(fr){if(cloudId!==index.scene){let b=atob(fr.cloud),bytes=Uint8Array.from(b,x=>x.charCodeAt(0)),dv=new DataView(bytes.buffer),a=new Float32Array(bytes.length/4);for(let i=0;i<a.length;i++)a[i]=dv.getFloat32(i*4,true);cachedCloud=a;cloudId=index.scene}return cachedCloud}
function marked(fr){return fr.detections.filter(d=>enabled[d.class_id])}
function drawRGB(fr){const canvas=$("rgb"),[c,w,h]=fitCanvas(canvas),sx=w/D.scene.image_wh[0],sy=h/D.scene.image_wh[1];if(!rgbImage||!rgbImage.complete||!rgbImage.naturalWidth)return;c.drawImage(rgbImage,0,0,w,h);
 if($("overlay").checked){let a=pc(fr);c.fillStyle="rgba(88,186,255,.65)";for(let i=0;i<a.length;i+=5)c.fillRect(a[i+3]*sx,a[i+4]*sy,1.5,1.5)}
 if(!$("boxes").checked)return;let occupied=[],ds=marked(fr).slice().sort((a,b)=>(a.detection_id===selected?1:0)-(b.detection_id===selected?1:0));
 for(const d of ds){let [x,y,x2,y2]=d.box.map((v,i)=>v*(i%2?sy:sx));c.strokeStyle=C[d.class_id];c.lineWidth=d.detection_id===selected?3:1.4;c.strokeRect(x,y,x2-x,y2-y);let s="D"+(d.detection_id+1);c.font="bold 11px system-ui";let tw=c.measureText(s).width+7;let candidates=[[x,y-15],[x,y+1],[x2-tw,y-15],[x,y2-14],[x2-tw,y2-14]];let p=candidates.map(([a,b])=>[Math.max(0,Math.min(w-tw,a)),Math.max(0,Math.min(h-15,b))]).find(([a,b])=>!occupied.some(([u,v,ww,hh])=>a<u+ww&&a+tw>u&&b<v+hh&&b+15>v));if(!p)continue;occupied.push([...p,tw,15]);c.fillStyle="#09111c";c.fillRect(...p,tw,15);label(c,[p[0]+3,p[1]+11],s,C[d.class_id],11)}}
function loadRGB(fr){const token=++imageToken;const im=new Image();rgbImage=null;fitCanvas($("rgb"));im.onload=()=>{if(token===imageToken&&tab==="scene"){rgbImage=im;drawRGB(fr)}};im.onerror=()=>errorBanner("Embedded camera frame could not be decoded.");im.src="data:image/jpeg;base64,"+fr.rgb}
$("overlay").onchange=$("boxes").onchange=()=>drawRGB(current());
function projector(w,h,center,span,view){const cy=Math.cos(view.yaw),sy=Math.sin(view.yaw),cp=Math.cos(view.pitch),sp=Math.sin(view.pitch),s=Math.min(w,h)/span*view.zoom;return p=>{let x=p[0]-center[0],y=p[1]-center[1],z=p[2]-center[2];return[w/2+s*(cy*x-sy*y),h/2-s*(sp*(sy*x+cy*y)+cp*z)]}}
function cameraSpace(p){return[p[0],p[2],-p[1]]}
function inROI(p){return Math.abs(p[0])<=30&&p[2]>=0&&p[2]<=75}
function grid(c,proj,xmin,xmax,ymin,ymax,z,step){for(let x=xmin;x<=xmax+1e-8;x+=step)line(c,proj([x,ymin,z]),proj([x,ymax,z]));for(let y=ymin;y<=ymax+1e-8;y+=step)line(c,proj([xmin,y,z]),proj([xmax,y,z]))}
function axes(c,p,pr,scale,labels=["X","Y","Z"]){for(let j=0;j<3;j++){let e=p.slice();e[j]+=scale;let q=pr(e);line(c,pr(p),q,["#ff7272","#55e4b0","#58baff"][j],2);label(c,q,labels[j],["#ff7272","#55e4b0","#58baff"][j])}}
function scene3(fr){const [c,w,h]=fitCanvas($("scene3")),pr=projector(w,h,[0,35,0],80,sceneView);grid(c,pr,-30,30,0,75,-1.6,5);axes(c,[0,0,0],pr,7,["X right","Z forward","Up"]);let a=pc(fr);for(let i=0;i<a.length;i+=5){let p=[a[i],a[i+1],a[i+2]];if(!inROI(p))continue;let q=pr(cameraSpace(p));c.fillStyle="rgba(88,186,255,.65)";c.fillRect(q[0],q[1],1.5,1.5)}for(let d of marked(fr)){let p=d.position_m;if(!ok(p)||!inROI(p))continue;let q=pr(cameraSpace(p));dot(c,q,C[d.class_id],d.detection_id===selected?7:4);if(d.detection_id===selected)label(c,[q[0]+6,q[1]-8],"D"+(d.detection_id+1),C[d.class_id])}}
function bev(fr){let[c,w,h]=fitCanvas($("bev")),s=Math.min((w-58)/60,(h-45)/75),ox=w/2,oy=h-20,pr=p=>[ox+p[0]*s,oy-p[2]*s];for(let x=-30;x<=30;x+=10){line(c,pr([x,0,0]),pr([x,0,75]));label(c,[ox+x*s-6,h-5],String(x))}for(let z=0;z<=75;z+=15){line(c,pr([-30,0,z]),pr([30,0,z]));label(c,[ox-30*s-24,oy-z*s+4],String(z))}let a=pc(fr);c.fillStyle="rgba(88,186,255,.55)";for(let i=0;i<a.length;i+=5){let p=[a[i],a[i+1],a[i+2]];if(inROI(p)){let q=pr(p);c.fillRect(q[0],q[1],1.4,1.4)}}dot(c,pr([0,0,0]),"#edf5fb",4);for(let d of marked(fr)){if(ok(d.position_m)&&inROI(d.position_m)){let q=pr(d.position_m);dot(c,q,C[d.class_id],d.detection_id===selected?7:4);if(d.detection_id===selected)label(c,[q[0]+6,q[1]-6],"D"+(d.detection_id+1),C[d.class_id])}}}
function sceneRender(){let fr=current(),ds=fr.detections,loc=ds.filter(d=>ok(d.position_m)).length,t=fr.timings;
 $("head-title").textContent="3D scene perception";$("head-sub").textContent="KITTI Raw · "+D.scene.sequence+" · synchronized camera + LiDAR";$("head-status").textContent="Frozen YOLO + "+D.scene.method;
 kpis([["Detections in frame",ds.length],["With estimated position",loc],["Projected points",fr.visible.toLocaleString()],["Camera–LiDAR offset",f(Math.abs(fr.sync),2)+" ms"]]);
 if(lastFrame!==index.scene||!rgbImage){lastFrame=index.scene;loadRGB(fr)}else drawRGB(fr);scene3(fr);bev(fr);
 $("det-table").replaceChildren(...marked(fr).map(d=>{let tr=document.createElement("tr");if(selected===d.detection_id)tr.style.background="#28405a";let p=d.position_m;["D"+(d.detection_id+1)+" · "+d.class_name,f(d.confidence,2),f(d.depth_m),f(d.distance_m),ok(p)?p.map(x=>f(x,1)).join(", "):"No depth",d.used_points].forEach((v,i)=>{let td=document.createElement("td");td.textContent=v;if(i===0)td.style.color=C[d.class_id];tr.append(td)});tr.onclick=()=>{selected=selected===d.detection_id?null:d.detection_id;render()};return tr}));
 details("scene-detail",[["Frame ID",fr.id],["Raw scan points",fr.raw.toLocaleString()],["Display sample",fr.sample_count.toLocaleString()],["YOLO inference",f(t.inference_ms)+" ms"],["Projection",f(t.projection_ms)+" ms"],["Association + position",f(t.association_estimation_ms)+" ms"],["Sequence detections",D.scene.summary[0].detections],["Sequence positions",D.scene.summary[0].localized],["Maximum sync offset",f(D.scene.sync_max_ms)+" ms"]]);}
const MF=D.motion.frames;const all=MF.flatMap(r=>paths.map(k=>r[k]).filter(ok)),lo=[0,1,2].map(j=>Math.min(...all.map(p=>p[j]))),hi=[0,1,2].map(j=>Math.max(...all.map(p=>p[j]))),center=lo.map((v,j)=>(v+hi[j])/2),span=Math.max(...hi.map((v,j)=>v-lo[j]),.1)*1.35;
function trail(c,rows,k,pr,color,i){let active=false,last=null;c.strokeStyle=color;c.lineWidth=1.5;c.beginPath();for(let j=0;j<=i;j++){let p=rows[j][k];if(!ok(p)){active=false;continue}let q=pr(p);if(active)c.lineTo(...q);else c.moveTo(...q);active=true;if(j===i)last=q}c.stroke();if(last)dot(c,last,color,4)}
function motion3d(i){let[c,w,h]=fitCanvas($("motion3")),pr=projector(w,h,center,span,motionView),floor=lo[2]-.1,step=Math.max(.25,Math.ceil(span/10*4)/4);grid(c,pr,Math.floor(lo[0]/step)*step,Math.ceil(hi[0]/step)*step,Math.floor(lo[1]/step)*step,Math.ceil(hi[1]/step)*step,floor,step);paths.forEach((k,j)=>{if(motionEnabled[j])trail(c,MF,k,pr,PC[j],i)});let r=MF[i];if(motionEnabled[2]&&ok(r.e)&&r.rot){for(let j=0;j<3;j++){let end=r.e.map((v,k)=>v+r.rot[k][j]*span*.06);line(c,pr(r.e),pr(end),["#ff7272","#55e4b0","#58baff"][j],2);label(c,pr(end),"XYZ"[j])}}}
function xy(i){let[c,w,h]=fitCanvas($("xy")),s=Math.min((w-54)/(Math.max(hi[0]-lo[0],.1)+.5),(h-46)/(Math.max(hi[1]-lo[1],.1)+.5)),pr=p=>[w/2+(p[0]-center[0])*s,h/2-(p[1]-center[1])*s],step=Math.max(.25,Math.ceil(span/10*4)/4);for(let x=Math.floor(lo[0]/step)*step;x<=hi[0]+step;x+=step){let q=pr([x,0,0]);if(q[0]<20||q[0]>w-10)continue;line(c,[q[0],12],[q[0],h-20]);label(c,[q[0]-8,h-5],f(x,1))}for(let y=Math.floor(lo[1]/step)*step;y<=hi[1]+step;y+=step){let q=pr([0,y,0]);if(q[1]<10||q[1]>h-20)continue;line(c,[25,q[1]],[w-10,q[1]]);label(c,[2,q[1]+3],f(y,1))}paths.forEach((k,j)=>{if(motionEnabled[j])trail(c,MF,k,pr,PC[j],i)})}
const maxErr=Math.max(.5,...MF.flatMap(r=>[r.ee,r.ve]).filter(x=>x!==null&&Number.isFinite(x)));
function errorPlot(i){let[c,w,h]=fitCanvas($("error")),ml=44,mr=14,mt=14,mb=30,t0=MF[0].t,t1=MF.at(-1).t,ymax=Math.ceil(maxErr*2)/2,pr=(t,v)=>[ml+(t-t0)/(t1-t0)*(w-ml-mr),h-mb-v/ymax*(h-mt-mb)];for(let k=0;k<=4;k++){let v=ymax*k/4,q=pr(t0,v);line(c,q,[w-mr,q[1]]);label(c,[6,q[1]+3],f(v,2))}for(let k=0;k<=5;k++){let t=t0+(t1-t0)*k/5,q=pr(t,0);line(c,[q[0],mt],q);label(c,[q[0]-8,h-9],f(t,0)+"s")}let gaps=MF.filter(r=>r.segment<0);if(gaps.length){let a=pr(gaps[0].t,0)[0],b=pr(gaps.at(-1).t,0)[0];c.fillStyle="rgba(255,186,102,.22)";c.fillRect(a,mt,Math.max(2,b-a),h-mt-mb)}for(let [k,j] of [["ee",2],["ve",1]]){if(!motionEnabled[j])continue;let p=null;for(let z=0;z<=i;z++){let r=MF[z],v=r[k];if(v===null||!Number.isFinite(v)){p=null;continue}let q=pr(r.t,v);if(p)line(c,p,q,PC[j],1.7);p=q}}let q=pr(MF[i].t,0);line(c,[q[0],mt],q,"#edf5fb",1)}
function motionRender(){let r=current(),m=D.motion.metrics;$("head-title").textContent="Visual-inertial state estimation";$("head-sub").textContent="TUM VI · "+D.motion.sequence+" · stereo + IMU";$("head-status").textContent="Frozen ESKF / evaluation-aligned";
 kpis([["ESKF numerical coverage",f(m.eskf_numerical_coverage_pct,1)+"%"],["Primary VO coverage",f(m.visual_connected_coverage_pct,1)+"%"],["ESKF common ATE RMSE",f(m.common_eskf_ate_rmse_m,3)+" m"],["VO common ATE RMSE",f(m.common_vo_ate_rmse_m,3)+" m"]]);motion3d(index.motion);xy(index.motion);errorPlot(index.motion);
 const statuses={initialized:"Initialized",accepted:"Visual relative pose + IMU",imu_only:"IMU only",segment_origin_imu:"IMU only / new VO segment",rejected_nis:"Visual update rejected",missing_clone:"IMU only / missing clone"};$("update").textContent=statuses[r.status]||r.status;$("update").className="state"+(r.status==="accepted"?"":" warn");$("segment").textContent=r.segment<0?"Visual tracking gap — no visual pose":r.segment===0?"Primary visual segment connected":"Second visual segment is disconnected from primary";
 details("motion-detail",[["Source camera index",r.id],["Speed",f(r.speed)+" m/s"],["ESKF position error",r.ee===null?"N/A":f(r.ee)+" m"],["Primary VO position error",r.ve===null?"N/A":f(r.ve)+" m"],["Evaluation reference",r.ref?"Valid":"Unavailable"],["Filter-only timing",f(r.ms)+" ms"],["Full ESKF ATE RMSE",f(m.full_eskf_ate_rmse_m,3)+" m"],["Common-time error change",f(m.common_ate_change_pct,1)+"%"],["Common reference frames",m.common_reference_frames],["Lost visual frames",m.gap_source_frames]]);}
function render(){setSeek();if(tab==="scene")sceneRender();else motionRender()}
function orbit(el,v,redraw){let down=false,x=0,y=0;el.addEventListener("pointerdown",e=>{down=true;x=e.clientX;y=e.clientY;el.setPointerCapture(e.pointerId)});el.addEventListener("pointermove",e=>{if(!down)return;v.yaw+=(e.clientX-x)*.008;v.pitch=Math.max(-1.45,Math.min(1.45,v.pitch+(e.clientY-y)*.008));x=e.clientX;y=e.clientY;redraw()});for(let k of ["pointerup","pointercancel","lostpointercapture"])el.addEventListener(k,()=>down=false);el.addEventListener("wheel",e=>{e.preventDefault();v.zoom=Math.max(.4,Math.min(4,v.zoom*Math.exp(-e.deltaY*.001)));redraw()},{passive:false})}
orbit($("scene3"),sceneView,()=>scene3(current()));orbit($("motion3"),motionView,()=>motion3d(index.motion));$("reset-a").onclick=()=>{Object.assign(sceneView,{yaw:-.43,pitch:.55,zoom:1});scene3(current())};$("reset-b").onclick=()=>{Object.assign(motionView,{yaw:.58,pitch:.63,zoom:1});motion3d(index.motion)};
window.addEventListener("resize",()=>render());render();requestAnimationFrame(tick);
</script></body></html>'''

def build_html(scene,motion):
    data=dict(scene=scene,motion=motion)
    for key in data:
        t=np.array([x["t"] for x in data[key]["frames"]])
        require(len(t)>1 and np.isfinite(t).all() and np.all(np.diff(t)>0),f"Invalid {key} timeline.")
    # Escape closing-tag characters so embedded JSON cannot introduce executable HTML.
    payload=json.dumps(data,ensure_ascii=True,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    return HTML.replace("__PAYLOAD__",payload,1).encode("utf-8")

def self_test():
    xyz=np.array([[1,2,3],[4,5,6],[-1,1,2]],float);uv=np.array([[10,20],[30,40],[50,60]],float)
    b,n=encode_points(uv,xyz,2)
    assert n==2 and np.array_equal(np.frombuffer(base64.b64decode(b),dtype="<f4").reshape(-1,5),np.column_stack((xyz[[0,2]],uv[[0,2]])))
    assert encode_points(uv[:0],xyz[:0])==("",0)
    assert nullable(np.array([1.,np.nan,np.inf]))==[1.,None,None]
    assert nullable(np.float64(np.nan)) is None
    x=build_html(dict(frames=[dict(t=0),dict(t=1)]),dict(frames=[dict(t=4),dict(t=5)]))
    assert b"__PAYLOAD__" not in x and b'"motion"' in x
    print("Point packing / missing values / independent timelines: PASS",flush=True)

def main(root=ROOT):
    self_test()
    s=scene_sources(root); d,r=motion_sources(root)
    b,a,m,cal,base,geom,estimate,cfg,k,files=s
    out=root/"outputs/deployment/interactive_dashboard_v1"
    out.mkdir(parents=True,exist_ok=True)
    html=out/"SpatialSense_Interactive.html"; report=out/"stage09d_status.json"
    sources=dict(scene_identity=k["identity"],scene_checkpoints=k["frame_checkpoints_sha256"],
                 scene_manifest=a["manifest_sha256"],motion_identity=r["identity"],motion_states=r["data_sha256"],
                 script_sha256=digest(__file__),display_points_max=DISPLAY_MAX,revision=REVISION)
    ident=sha(canonical(sources))
    if report.exists():
        old=load(report)
        if old.get("identity")==ident and old.get("stage_09D")=="CHECKS_PASS" and html.exists() and digest(html)==old.get("html_sha256"):
            print("Existing verified dashboard reused.",flush=True);print(json.dumps(old,indent=2),flush=True);return
        require(old.get("identity")==ident,"Existing dashboard has different inputs. Preserve it before creating a new version.")
    require(shutil.disk_usage(out).free>180*1024**2,"Free at least 180 MiB on Drive before exporting.")
    scene=extract_scene(s); motion=extract_motion(d,r)
    blob=build_html(scene,motion)
    require(shutil.disk_usage(out).free>len(blob)+16*1024**2,"Insufficient Drive space for HTML.")
    atomic(html,blob)
    rep=dict(stage_09D="CHECKS_PASS",identity=ident,inputs=sources,scene_frames=len(scene["frames"]),
       motion_frames=len(motion["frames"]),scene_detections=k["summary"][0]["detections"],
       scene_localized=k["summary"][0]["localized"],motion_metrics=motion["metrics"],
       html=str(html),html_bytes=len(blob),html_sha256=digest(html),
       training_recomputed=False,yolo_inference_recomputed=False,filter_recomputed=False,
       alignment_recomputed=False,geometry_consistency_rechecked=True,visual_gap_preserved=True,
       interactive_browser_review="PENDING_USER_REVIEW",scope="Private offline recorded replay; not live deployment.",
       verified_at_utc=datetime.now(timezone.utc).isoformat())
    atomic(report,json.dumps(rep,indent=2,allow_nan=False).encode())
    print(json.dumps(rep,indent=2),flush=True)
    print("STAGE 09D CHECKS: PASS — download the HTML from Drive and open it locally. No embedded notebook display.",flush=True)

if __name__=="__main__":
    if "--self-test" in sys.argv: self_test()
    else:
        from google.colab import drive
        drive.mount("/content/drive")
        main()
