# SpatialSense — Stage 07A (TUM VI replacement)
# Run this as a single Python cell in Google Colab.
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from datetime import datetime, timezone
import hashlib, json, re, shutil, tarfile, time, http.client
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

SEQ = "room4_512_16"
NAME = f"dataset-{SEQ}.tar"
BASES = [
    "https://cdn3.vision.in.tum.de/tumvi/exported/euroc/512_16/",
    "https://vision.in.tum.de/tumvi/exported/euroc/512_16/",
]
LOCAL_TAR = ""  # Optional official downloaded TAR on Google Drive.
SENSORS = ("cam0", "cam1", "imu0", "mocap0")
MIB = 1024**2
SOURCE_PAGE = "https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset"
CALIB_SOURCE = "https://github.com/HTLife/tumvi_fisheye_calib/blob/master/pinhole-equi-512/camchain-imucam-imucalib.yaml"

def atomic_json(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".part")
    tmp.write_text(json.dumps(d, indent=2))
    tmp.replace(p)

def digest(p, algo="sha256"):
    h = hashlib.new(algo)
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4*MIB), b""):
            h.update(b)
    return h.hexdigest()

def official_md5(url):
    try:
        with urlopen(Request(url+".md5", headers={"Accept-Encoding":"identity"}), timeout=15) as r:
            s = r.read(4096).decode("ascii", errors="replace")
        m = re.search(r"(?im)^([0-9a-f]{32})(?:\s|$)",s)
        return m.group(1).lower() if m else None
    except (OSError, ValueError, http.client.HTTPException):
        return None

# 1. Download a single TAR; preserve an interrupted transfer on Drive.
def download_one(cache, urls, local=""):
    cache.mkdir(parents=True,exist_ok=True)
    final, part = cache/NAME, cache/(NAME+".part")
    meta_path = cache/"download_state.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if final.exists():
        if not meta.get("sha256") or digest(final) != meta["sha256"]:
            raise RuntimeError("Existing TAR has no matching SHA-256 record; inspect before reuse.")
        print("Persistent TAR integrity: PASS",flush=True)
        return final,meta
    if local:
        src=Path(local)
        assert src.is_file() and src.name==NAME, f"Expected local {NAME}"
        # Keep the remote partial intact; use a separate local-copy temporary.
        tmp=cache/(NAME+".local.part")
        shutil.copyfile(src,tmp)
        assert digest(src)==digest(tmp), "Local copy mismatch"
        tmp.replace(final)
        meta={"source":str(src),"bytes":final.stat().st_size,
              "sha256":digest(final),"official_md5":"NOT_VERIFIED_LOCAL_COPY"}
        atomic_json(meta_path,meta)
        return final,meta

    if part.exists() and part.stat().st_size > 0:
        if not meta.get("source"): raise RuntimeError("Partial archive has no source metadata.")
        urls=[meta["source"]]
    for url in urls:
        checksum=meta.get("expected_md5") if meta.get("source")==url else official_md5(url)
        for attempt in range(3):
            try:
                start=part.stat().st_size if part.exists() else 0
                if start and meta.get("source")!=url:
                    raise RuntimeError("Do not append bytes from a different source.")
                total=meta.get("bytes") if meta.get("source")==url else None
                if total and start==total:
                    break
                headers={"Accept-Encoding":"identity","User-Agent":"SpatialSense-research/1.0"}
                if start: headers["Range"]=f"bytes={start}-"
                if start and meta.get("validator"):
                    headers["If-Range"]=meta["validator"]
                with urlopen(Request(url,headers=headers),timeout=90) as r:
                    if "text/html" in r.headers.get("Content-Type","").lower():
                        raise RuntimeError("Server returned HTML instead of the TAR.")
                    if start:
                        m=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",r.headers.get("Content-Range",""))
                        if r.status!=206 or not m or int(m.group(1))!=start or int(m.group(2))!=int(m.group(3))-1:
                            raise RuntimeError("Server refused exact resume; partial retained.")
                        new_total=int(m.group(3))
                    else:
                        if r.status!=200 or not r.headers.get("Content-Length","").isdigit():
                            raise RuntimeError("No verifiable full archive length.")
                        new_total=int(r.headers["Content-Length"])
                    if total is not None and total!=new_total: raise RuntimeError("Archive length changed.")
                    validator=r.headers.get("ETag") or r.headers.get("Last-Modified")
                    if start and meta.get("validator") and validator!=meta["validator"]:
                        raise RuntimeError("Remote archive identity changed.")
                    total=new_total
                    if total<=0 or start>total: raise RuntimeError("Invalid total size.")
                    if shutil.disk_usage(cache).free < total-start+64*MIB:
                        raise RuntimeError("Insufficient reported Drive space.")
                    meta={"source":url,"bytes":total,"validator":validator,"expected_md5":checksum}
                    atomic_json(meta_path,meta)
                    done=start
                    next_log=start
                    print(f"Downloading {NAME}: {start/MIB:.1f}/{total/MIB:.1f} MiB",flush=True)
                    with part.open("ab" if start else "wb") as f:
                        while True:
                            b=r.read(2*MIB)
                            if not b: break
                            if done+len(b)>total: raise IOError("Server sent excess bytes.")
                            f.write(b); done+=len(b)
                            if done>=next_log or done==total:
                                f.flush()
                                print(f"{done/MIB:.1f}/{total/MIB:.1f} MiB ({100*done/total:.1f}%)",flush=True)
                                next_log=done+64*MIB
                    if done!=total: raise IOError("Incomplete transfer.")
                break
            except (OSError, http.client.HTTPException, RuntimeError) as e:
                print(f"Attempt {attempt+1}/3: {e}",flush=True)
                if isinstance(e,HTTPError) and e.code in (403,404): break
                if attempt<2: time.sleep(3*(2**attempt))
        # Only switch hosts before any bytes have been stored.
        if not part.exists() or part.stat().st_size==0:
            meta={}; continue
        if part.stat().st_size!=meta.get("bytes"):
            raise RuntimeError("Download incomplete; rerun to resume the same host.")
        if checksum and digest(part,"md5")!=checksum:
            raise RuntimeError("Official MD5 mismatch. Partial kept for inspection; do not use.")
        if not tarfile.is_tarfile(part): raise RuntimeError("Downloaded bytes are not a TAR.")
        meta.update({"sha256":digest(part),
                     "official_md5":"PASS" if checksum else "NOT_AVAILABLE"})
        # Persist identity first so a reset after rename can restore safely.
        atomic_json(meta_path,meta)
        part.replace(final)
        print("Archive download: PASS",flush=True)
        return final,meta
    raise RuntimeError("Official hosts unavailable. Download the individual TAR manually and set LOCAL_TAR.")

# 2. Extract only required regular files. No symlinks or unsafe paths.
def extract_mav(archive, runtime, archive_sha, manifest_path):
    runtime.mkdir(parents=True,exist_ok=True)
    old=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    prior=old.get("files",{}) if old.get("archive_sha256")==archive_sha else {}
    members={}
    with tarfile.open(archive,"r:*") as tar:
        for info in tar.getmembers():
            p=PurePosixPath(info.name)
            if not info.isfile() or p.is_absolute() or ".." in p.parts or "mav0" not in p.parts: continue
            rest=p.parts[p.parts.index("mav0")+1:]
            if not rest or rest[0] not in SENSORS: continue
            if len(rest)==2 and rest[1] in ("data.csv","sensor.yaml"): pass
            elif len(rest)==3 and rest[0] in ("cam0","cam1") and rest[1]=="data" and rest[2].endswith(".png"): pass
            else: continue
            name="/".join(rest)
            if name in members: raise ValueError(f"Duplicate member: {name}")
            members[name]=info
        assert all(f"{s}/data.csv" in members for s in SENSORS), "Missing sensor CSV"
        result={}
        for i,(name,info) in enumerate(members.items(),1):
            dst=runtime/name
            existing=prior.get(name,{})
            if dst.is_file() and dst.stat().st_size==info.size and existing.get("sha256")==digest(dst):
                result[name]=existing
            else:
                dst.parent.mkdir(parents=True,exist_ok=True)
                tmp=dst.with_suffix(dst.suffix+".part")
                with tar.extractfile(info) as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src,out,2*MIB)
                assert tmp.stat().st_size==info.size, f"Truncated member {name}"
                result[name]={"size":info.size,"sha256":digest(tmp)}
                tmp.replace(dst)
            if i%500==0 or i==len(members): print(f"Extracted/checked {i}/{len(members)} members",flush=True)
    atomic_json(manifest_path,{"archive_sha256":archive_sha,"files":result})
    return result

# 3. Validate integer timestamps, grayscale 16-bit PNGs, IMU and ground truth.
def inspect(runtime):
    times,tables,stats,filenames={},{},{},{}
    for s in SENSORS:
        d=pd.read_csv(runtime/s/"data.csv",skipinitialspace=True)
        t=pd.to_numeric(d.iloc[:,0],errors="raise")
        assert pd.api.types.is_integer_dtype(t), f"{s}: noninteger timestamps"
        t=t.to_numpy(np.int64)
        assert len(t)>1 and np.all(t>0) and np.all(np.diff(t)>0), f"{s}: invalid ordering"
        times[s],tables[s]=t,d
        dt=np.diff(t)*1e-9
        stats[s]={"rows":len(t),"median_hz":float(1/np.median(dt)),
                  "max_gap_ms":float(dt.max()*1e3),"duration_s":float((t[-1]-t[0])*1e-9),
                  "columns":list(map(str,d.columns))}
        if s.startswith("cam"):
            cols=[c for c in d.columns[1:] if d[c].astype(str).str.strip().str.endswith(".png").all()]
            names=d[cols[0]].astype(str).str.strip().tolist() if cols else [f"{v}.png" for v in t]
            assert len(set(names))==len(names)
            assert set(names)=={p.name for p in (runtime/s/"data").glob("*.png")}
            for j,(stamp,name) in enumerate(zip(t,names),1):
                assert Path(name).name==name and int(Path(name).stem)==stamp
                p=runtime/s/"data"/name
                with p.open("rb") as f: header=f.read(26)
                assert header[:8]==b"\x89PNG\r\n\x1a\n" and header[24]==16 and header[25]==0, "Expected 16-bit grayscale PNG"
                with Image.open(p) as im:
                    assert im.size==(512,512)
                    im.verify()
                if j%1000==0: print(f"{s}: {j}/{len(names)} PNGs verified",flush=True)
            filenames[s]=dict(zip(t,names))
            assert 15<stats[s]["median_hz"]<25
        else:
            a=d.iloc[:,1:].to_numpy(float)
            assert np.isfinite(a).all(),f"{s}: nonfinite measurements"
            if s=="imu0":
                assert a.shape[1]>=6 and 150<stats[s]["median_hz"]<250
            else:
                assert a.shape[1]>=7 and 80<stats[s]["median_hz"]<150
                assert np.allclose(np.linalg.norm(a[:,3:7],axis=1),1,atol=.02), "Invalid quaternion norm"
    stereo=np.intersect1d(times["cam0"],times["cam1"])
    lo=max(v[0] for v in times.values()); hi=min(v[-1] for v in times.values())
    assert hi>lo and len(stereo)>.95*max(len(times["cam0"]),len(times["cam1"]))
    common=stereo[(stereo>=lo)&(stereo<=hi)]
    assert len(common)>.90*len(stereo), "Insufficient shared room-sequence coverage"
    return times,tables,stats,filenames,stereo,common,int(lo),int(hi)

# 4. Published 512px pinhole-equidistant calibration reference.
def calibration_reference():
    # Kalibr convention: T_cam_imu maps IMU-frame coordinates into camera.
    t0=np.array([[-.9995250378696743,.029615343885863205,-.008522328211654736,.04727988224914392],
                 [.0075019185074052044,-.03439736061393144,-.9993800792498829,-.047443232143367084],
                 [-.02989013031643309,-.998969345370175,.03415885127385616,-.0681999605066297],[0,0,0,1]])
    t1=np.array([[-.9995110484978581,.030299116376600627,-.0077218830287333565,-.053697434688869734],
                 [.008104079263822521,.012511643720192351,-.9998888851620987,-.046131737923635924],
                 [-.030199136245891378,-.9994625667418545,-.012751072573940885,-.07149261284195751],[0,0,0,1]])
    ks=[[190.97847715128717,190.9733070521226,254.93170605935475,256.8974428996504],
        [190.44236969414825,190.4344384721956,252.59949716835982,254.91723064636983]]
    ds=[[.0034823894022493434,.0007150348452162257,-.0020532361418706202,.00020293673591811182],
        [.0034003170790442797,.001766278153469831,-.00266312569781606,.0003299517423931039]]
    for t,k,d in zip((t0,t1),ks,ds):
        assert np.allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=1e-8)
        assert np.isclose(np.linalg.det(t[:3,:3]),1) and min(k[:2])>0 and np.isfinite(d).all()
    rel=t1@np.linalg.inv(t0)
    baseline=float(np.linalg.norm(rel[:3,3]))
    assert .08<baseline<.13
    return {"source":CALIB_SOURCE,"status":"REFERENCE_NUMERICAL_PASS; rectify and validate in 07B",
            "camera_model":"pinhole","distortion_model":"equidistant","resolution":[512,512],
            "cam0":{"intrinsics":ks[0],"distortion_coeffs":ds[0],"T_C_I":t0.tolist()},
            "cam1":{"intrinsics":ks[1],"distortion_coeffs":ds[1],"T_C_I":t1.tolist()},
            "T_C1_C0":rel.tolist(),"baseline_m":baseline,
            "imu_noise_source":SOURCE_PAGE,"imu_noise":{"accelerometer_noise_density":.0028,
            "accelerometer_random_walk":.00086,"gyroscope_noise_density":.00016,"gyroscope_random_walk":.000022}}

def main():
    from google.colab import drive
    drive.mount("/content/drive")
    root=Path("/content/drive/MyDrive/SpatialSense")
    assert root.is_dir(), "Existing SpatialSense project not found."
    cache=root/"data_archives"/"tum_vi"/SEQ
    runtime=Path("/content/datasets/tum_vi")/SEQ/"mav0"
    out=root/"outputs"/"tum_vi"/SEQ
    out.mkdir(parents=True,exist_ok=True)
    archive,meta=download_one(cache,[b+NAME for b in BASES],LOCAL_TAR)
    manifest=extract_mav(archive,runtime,meta["sha256"],out/"acquisition_manifest.json")
    times,tables,stats,names,stereo,common,lo,hi=inspect(runtime)
    cal=calibration_reference()
    atomic_json(out/"calibration_reference.json",cal)
    report={"stage_07A":"CHECKS_PASS","dataset":"TUM VI","sequence":SEQ,
            "license":"CC BY 4.0; Schubert et al., IROS 2018","source_page":SOURCE_PAGE,
            "archive":str(archive),"archive_sha256":meta["sha256"],"official_md5":meta["official_md5"],
            "source":meta["source"],"files":len(manifest),"runtime":str(runtime),
            "streams":stats,"stereo_exact_pairs":len(stereo),"shared_stereo_pairs":len(common),
            "common_interval_ns":[lo,hi],"common_duration_s":(hi-lo)*1e-9,
            "image_format":"512x512 grayscale 16-bit PNG","baseline_m":cal["baseline_m"],
            "calibration":"reference numerical checks only; rectification pending 07B",
            "ground_truth":"mocap0, reference only; IMU frame, no estimator run",
            "synchronization":"PENDING_07B","verified_at_utc":datetime.now(timezone.utc).isoformat()}
    atomic_json(out/"stage07a_status.json",report)
    print(pd.DataFrame({s:{k:v for k,v in x.items() if k!="columns"} for s,x in stats.items()}).T.round(3))
    print(json.dumps(report,indent=2))
    print("STAGE 07A TUM VI CHECKS: PASS",flush=True)
    # 5. Display one exact stereo pair, raw IMU and reference position path.
    stamp=int(common[len(common)//2])
    fig,ax=plt.subplots(1,2,figsize=(9,4))
    for i,s in enumerate(("cam0","cam1")):
        with Image.open(runtime/s/"data"/names[s][stamp]) as im: a=np.asarray(im)
        ax[i].imshow(a,cmap="gray",vmin=np.percentile(a,1),vmax=np.percentile(a,99))
        ax[i].set_title(s+" | 16-bit source"); ax[i].axis("off")
    fig.tight_layout(); fig.savefig(out/"stereo_preview.png",dpi=150); plt.show()
    imu=tables["imu0"].iloc[:,1:7].to_numpy(float)
    ts=(times["imu0"]-times["imu0"][0])*1e-9
    fig,ax=plt.subplots(2,1,figsize=(12,6),sharex=True)
    for j,n in enumerate("xyz"):
        ax[0].plot(ts,imu[:,j],label=n,lw=.5); ax[1].plot(ts,imu[:,j+3],label=n,lw=.5)
    ax[0].set_ylabel("Gyro (rad/s)"); ax[1].set_ylabel("Accel (m/s²)"); ax[1].set_xlabel("Time (s)")
    for a in ax: a.legend(); a.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(out/"imu_preview.png",dpi=150); plt.show()
    p=tables["mocap0"].iloc[:,1:4].to_numpy(float)
    fig=plt.figure(figsize=(8,6)); a=fig.add_subplot(projection="3d")
    a.plot(*p.T); a.set(xlabel="X (m)",ylabel="Y (m)",zlabel="Z (m)",title="MoCap reference only")
    fig.tight_layout(); fig.savefig(out/"reference_preview.png",dpi=150); plt.show()

if __name__=="__main__":
    main()
