"""SpatialSense 09A: acquire a real, independent, synchronized KITTI Raw clip.
No training/inference and no score changes. Run in Colab. Use official authorized
synced+rectified ZIP and date-specific calibration ZIP, or a local ZIP path.
Resume downloads on Drive with byte ranges + server validators; cache verified frames.
"""
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
from urllib.parse import urlsplit, unquote
from io import BytesIO
import re, os, sys, json, hashlib, zipfile, time, getpass
import shutil
import numpy as np
import pandas as pd
from PIL import Image

ROOT=Path('/content/drive/MyDrive/SpatialSense')
CFG=dict(target_frames=250,min_frames=100,max_cam_lidar_delta_ms=75.,
         min_frame_period_ms=50.,max_frame_period_ms=200.,max_zip_gib=20,
         preview_indices=3,download_chunk_mib=4,checkpoint_every=10)
DRIVE_RE=re.compile(r'20\d{2}_\d{2}_\d{2}_drive_\d{4}')
# Advisory discovery only: names in public Monodepth2 raw-archive list.
# https://github.com/nianticlabs/monodepth2/blob/master/splits/kitti_archives_to_download.txt
KNOWN={f'2011_09_26_drive_{x:04d}' for x in [1,2,5,9,11,13,14,15,17,18,19,20,22,23,27,28,29,32,35,36,39,46,48,51,52,56,57,59,60,61,64,70,79,84,86,87,91,93,95,96,101,104,106,113,117]}
for date,ids in [('2011_09_28',[1,2]),('2011_09_29',[4,26,71]),('2011_09_30',[16,18,20,27,28,33,34]),('2011_10_03',[27,34,42,47])]:
    KNOWN.update(f'{date}_drive_{x:04d}' for x in ids)


def digest_bytes(data):return hashlib.sha256(data).hexdigest()
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def read_json(p):return json.loads(Path(p).read_text())
def atomic(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.part');tmp.write_bytes(data);tmp.replace(p)
def write_json(p,obj):atomic(p,json.dumps(obj,indent=2,allow_nan=False).encode())

def normalize_drive(s):
    found=DRIVE_RE.findall(str(s));assert len(set(found))==1,'Expected one KITTI raw drive name'
    return found[0]

# 1. Reconstruct raw drive identities using the SAME official mapping as 05A.
def read_mapping(devkit,expected_count=7481):
    with zipfile.ZipFile(devkit) as z:
        def member(n):
            m=[x for x in z.namelist() if Path(x).name==n]
            assert len(m)==1,f'Expected exactly one {n}'
            return z.read(m[0]).decode()
        lines=member('train_mapping.txt').splitlines()
        order=[int(x) for x in re.findall(r'\d+',member('train_rand.txt'))]
    assert len(order)==expected_count and len(set(order))==expected_count and min(order)>=1 and max(order)<=len(lines)
    out={}
    for i,k in enumerate(order):
        fields=lines[k-1].split();assert len(fields)>=3,f'Unmapped object frame {i}'
        drive=normalize_drive(fields[1]);assert drive.startswith(fields[0]+'_drive_')
        out[f'{i:06d}']=drive
    return out


def overlap_for(d,groups):
    return [s for s,drives in groups.items() if d in drives]


def get_sources(root):
    out=root/'outputs';a=read_json(out/'stage05a_status.json');p=read_json(out/'stage02_status.json')
    d=read_json(out/'stage05d_status.json');f=read_json(out/'stage06d_status.json')
    assert a['stage_05A']=='PASS' and p['stage_02']=='PASS' and d['stage_05D']=='PASS' and f['stage_06D']=='CHECKS_PASS'
    assert a['classes']==['Car','Pedestrian','Cyclist'] and f['selected_method']=='median_all'
    splitpath=Path(a['split_manifest']);split=read_json(splitpath);devkit=Path(a['cache'])/'devkit_object.zip'
    dsha=digest(devkit);assert dsha==split['devkit_sha256'],'Mapping differs from 05A'
    mapping=read_mapping(devkit)
    manifest=read_json(Path(p['sample_cache'])/'manifest.json');pilot=set(manifest['ids'])
    assert len(pilot)==100 and pilot==set(split['excluded_pilot_ids'])
    ids={s:set(split['splits'][s]) for s in ('train','val','test')};ids['pilot']=pilot
    assert all(len(ids[s])==a['sizes'][s] for s in ('train','val','test'))
    assert not any(ids[a]&ids[b] for i,a in enumerate(ids) for b in list(ids)[i+1:])
    groups={s:{mapping[i] for i in v} for s,v in ids.items()}
    assert all(len(groups[s])==a['drive_counts'][s] for s in ('train','val','test'))
    policyfile=Path(f['frozen_config']);policy=read_json(policyfile);w=Path(d['weights'])
    assert policy['selection_split']=='val' and policy['test_used'] is False and d['weights_sha256']==policy['weights_sha256']
    assert digest(w)==d['weights_sha256'] and digest(Path(policy['kernel']))==policy['kernel_sha256']==f['kernel_sha256']
    prov=dict(devkit_sha256=dsha,split_manifest_sha256=digest(splitpath),pilot_manifest_sha256=digest(Path(p['sample_cache'])/'manifest.json'),
              weights=str(w),weights_sha256=d['weights_sha256'],frozen_policy=str(policyfile),frozen_policy_sha256=digest(policyfile),kernel_sha256=policy['kernel_sha256'],method=policy['method'])
    print('Stage 02/05A/05D/06D mapping, model and frozen policy: PASS',flush=True)
    print('Previous drive counts:',{s:len(g) for s,g in groups.items()},flush=True)
    return mapping,groups,prov

# 2. Acquire official archives; no URLs or credentials written to disk/logs.
def official_url(url,name):
    p=urlsplit(url);host=(p.hostname or '').lower()
    approved=(host=='s3.eu-central-1.amazonaws.com' or host=='avg-kitti.s3.eu-central-1.amazonaws.com'
              or host=='avg-kitti.s3.amazonaws.com' or host in ['www.cvlibs.net','cvlibs.net','kitti.is.tue.mpg.de','s3.amazonaws.com'])
    assert p.scheme=='https' and approved and not p.username and not p.password,'Use authorized official HTTPS KITTI ZIP link'
    assert Path(unquote(p.path)).name==name,f'Wrong ZIP. Expected {name}'
    if 'amazonaws.com' in host and not host.startswith('avg-kitti.'):
        assert p.path.startswith('/avg-kitti/'),'Not the official KITTI bucket'


def read_zip_ok(p):
    assert zipfile.is_zipfile(p),f'Not a completed ZIP: {p.name}'
    with zipfile.ZipFile(p) as z:assert len(z.infolist())>0


def downloaded_file(root,dst,name):
    import requests
    dst.mkdir(parents=True,exist_ok=True);final=dst/name
    if final.is_file():read_zip_ok(final);print(f'{name}: completed archive reused',flush=True);return final
    for folder in [Path('/content/kitti_zips'),root/'data_archives/kitti/original_zips',Path('/content/drive/MyDrive')]:
        x=folder/name
        if x.is_file():read_zip_ok(x);print(f'{name}: existing ZIP reused',flush=True);return x
    print(f'Need {name}. Paste authorized direct URL, or absolute path to ZIP already in Colab/Drive.',flush=True)
    value=getpass.getpass('URL or local path: ').strip()
    if not value.startswith('https://'):
        p=Path(value);assert p.is_absolute() and p.name==name and p.is_file(),'File not found or incorrect ZIP name'
        read_zip_ok(p);return p
    official_url(value,name)
    part=dst/(name+'.download.part');meta=dst/(name+'.download.json')
    # Resume only if server identifies the same object and exact range.
    # On expired link, rerun and paste renewed official link; preserve existing bytes.
    for attempt in range(1,5):
        n=part.stat().st_size if part.exists() else 0
        previous=read_json(meta) if meta.exists() else None
        if n:
            assert previous and previous['bytes_total']>=n and previous['validator'],'Cannot safely resume partial archive; use a complete local ZIP.'
            if n==previous['bytes_total']:
                read_zip_ok(part);part.replace(final);return final
        headers={'Accept-Encoding':'identity'}
        if n:headers.update({'Range':f'bytes={n}-','If-Range':previous['validator']})
        try:
            with requests.get(value,headers=headers,stream=True,timeout=(20,60),allow_redirects=True) as r:
                if r.status_code in (401,403,404):raise RuntimeError(f'Official link returned HTTP {r.status_code}; check link/login and rerun. Partial data preserved.')
                r.raise_for_status();official_url(r.url,name)
                assert r.headers.get('Content-Encoding','identity') in ('identity',''),'Unexpected transfer encoding'
                validator=r.headers.get('ETag') or r.headers.get('Last-Modified')
                if validator and validator.startswith('W/'):validator=r.headers.get('Last-Modified')
                if n:
                    assert r.status_code==206,'Server did not resume with HTTP 206; supply complete local ZIP (partial preserved).'
                    m=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',r.headers.get('Content-Range',''))
                    assert m and int(m[1])==n and int(m[3])==previous['bytes_total'] and int(m[2])+1==int(m[3])
                    assert validator==previous['validator'],'Remote object changed. Partial preserved.'
                    total=int(m[3])
                else:
                    assert r.status_code==200,'Expected complete response when starting download'
                    total=int(r.headers.get('Content-Length','0'))
                    assert 0<total<=CFG['max_zip_gib']*1024**3,'Unexpected file size; obtain a smaller drive or local ZIP'
                    write_json(meta,dict(name=name,bytes_total=total,validator=validator))
                    print(f'Archive size: {total/1024**3:.2f} GiB',flush=True)
                assert shutil.disk_usage(dst).free>total-n,'Insufficient reported disk space; use local ZIP or free space'
                done=n;last=done
                with part.open('ab' if n else 'wb') as f:
                    for b in r.iter_content(CFG['download_chunk_mib']*1024**2):
                        if not b:continue
                        f.write(b);done+=len(b)
                        assert done<=total,'Server sent more data than advertised'
                        if done-last>=64*1024**2 or done==total:
                            f.flush();print(f'{name}: {done/1024**2:.0f}/{total/1024**2:.0f} MiB ({100*done/total:.1f}%)',flush=True);last=done
                if done!=total:raise requests.exceptions.ConnectionError('Incomplete response')
                read_zip_ok(part);part.replace(final);return final
        except requests.exceptions.RequestException as e:
            print(f'{name}: transfer interrupted ({type(e).__name__}); bytes saved, attempt {attempt}/4',flush=True)
            if attempt==4:raise RuntimeError('Download interrupted; rerun with a fresh official URL or local ZIP.') from None
            time.sleep(min(2**attempt,10))
    raise RuntimeError('No completed ZIP')

# 3. Parse the RAW calibration format, preserving P_rect_02's translation.
def calib_dict(data):
    out={}
    for line in data.decode().splitlines():
        if ':' not in line:continue
        k,v=line.split(':',1)
        try:out[k.strip()]=np.array([float(x) for x in v.split()])
        except ValueError:continue
    return out


def unique_suffix(z,suffix):
    m=[x for x in z.namelist() if x==suffix or x.endswith('/'+suffix)]
    assert len(m)==1,f'Expected exactly one archive member ending with {suffix}; got {len(m)}'
    return m[0]


def calibration(z,date):
    c=z.read(unique_suffix(z,date+'/calib_cam_to_cam.txt'));v=z.read(unique_suffix(z,date+'/calib_velo_to_cam.txt'))
    C=calib_dict(c);V=calib_dict(v)
    P=C['P_rect_02'].reshape(3,4);R=C['R_rect_00'].reshape(3,3)
    T=np.eye(4);T[:3,:3]=V['R'].reshape(3,3);T[:3,3]=V['T'].reshape(3)
    RR=np.eye(4);RR[:3,:3]=R;size=C['S_rect_02']
    for M in [R,T[:3,:3]]:
        assert np.isfinite(M).all() and np.allclose(M.T@M,np.eye(3),atol=1e-5) and abs(np.linalg.det(M)-1)<1e-5
    assert np.isfinite(T).all() and np.isfinite(P).all() and P[0,0]>0 and P[1,1]>0 and np.allclose(P[2,:3],[0.,0.,1.],atol=1e-7)
    assert size.shape==(2,) and np.allclose(size,np.round(size)) and 300<size[0]<3000 and 100<size[1]<1500
    return dict(P2=P.tolist(),R0_rect=R.tolist(),Tr_velo_to_cam=T[:3].tolist(),T_rect0_velo=(RR@T).tolist(),image_wh=list(map(int,size)),convention='P_rect_02 @ R_rect_00_4x4 @ Tr_velo_to_cam_4x4; XYZ in rectified cam0 coordinates; image_02 pixels'),c,v


def project(xyz,cal):
    xyz=np.asarray(xyz,float);T=np.asarray(cal['T_rect0_velo']);P=np.asarray(cal['P2']);w,h=cal['image_wh']
    cam=xyz@T[:3,:3].T+T[:3,3];q=cam@P[:,:3].T+P[:,3]
    good=np.isfinite(q).all(1)&np.isfinite(cam).all(1)&(cam[:,2]>0)&(q[:,2]>1e-9)
    ids=np.flatnonzero(good);uv=q[ids,:2]/q[ids,2:3]
    inside=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    return uv[inside],cam[ids[inside]],ids[inside]

# 4. Exact frame matching and nanosecond timestamps, not sorting independent subsets.
def parse_time(data):
    s=[x.strip().replace(' ','T') for x in data.decode().splitlines() if x.strip()]
    assert s and all(re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{1,9}',x) for x in s)
    t=np.array(s,dtype='datetime64[ns]').astype('int64');assert (np.diff(t)>0).all()
    return t


def index_drive(z,drive):
    prefix=drive+'_sync';m={}
    for sensor,ext in [('image_02','png'),('velodyne_points','bin')]:
        rx=re.compile(r'(?:^|/)'+re.escape(prefix)+r'/'+sensor+r'/data/(\d{10})\.'+ext+r'$')
        d={}
        for name in z.namelist():
            ans=rx.search(name)
            if ans:
                i=int(ans[1]);assert i not in d,'Duplicate frame in ZIP';d[i]=name
        assert d,f'Missing {sensor} in selected drive ZIP';m[sensor]=d
    cam,lid=m['image_02'],m['velodyne_points'];ids=sorted(cam)
    assert ids==sorted(lid) and ids==list(range(len(ids))),'Nonmatching or noncontiguous raw frame IDs; do not fabricate synchronization'
    a=parse_time(z.read(unique_suffix(z,prefix+'/image_02/timestamps.txt')))
    b=parse_time(z.read(unique_suffix(z,prefix+'/velodyne_points/timestamps.txt')))
    assert len(a)==len(b)==len(ids),'Timestamp count differs from frame count'
    return ids,cam,lid,a,b


def choose_clip(a,b,min_frames=None,target_frames=None):
    min_frames=CFG['min_frames'] if min_frames is None else min_frames;target_frames=CFG['target_frames'] if target_frames is None else target_frames
    valid=np.abs(a-b)*1e-6<=CFG['max_cam_lidar_delta_ms']
    da=np.diff(a)*1e-6;db=np.diff(b)*1e-6
    links=(da>=CFG['min_frame_period_ms'])&(da<=CFG['max_frame_period_ms'])&(db>=CFG['min_frame_period_ms'])&(db<=CFG['max_frame_period_ms'])
    runs=[];start=None
    for i,ok in enumerate(valid):
        if start is not None and (not ok or not links[i-1]):runs.append((start,i));start=None
        if ok and start is None:start=i
    if start is not None:runs.append((start,len(a)))
    assert runs,'No synchronized camera-LiDAR frames pass timing criterion'
    x,y=max(runs,key=lambda q:(q[1]-q[0],-q[0]));assert y-x>=min_frames,f'Longest synchronized run has {y-x} frames; need {min_frames}. Choose another drive.'
    return np.arange(x,min(y,x+target_frames)),runs


def points_from(data):
    assert len(data)>0 and len(data)%16==0,'Invalid Velodyne BIN size'
    p=np.frombuffer(data,dtype='<f4').reshape(-1,4)
    assert np.isfinite(p).all(),'Nonfinite LiDAR returns'
    return p


def validate_image(data,size):
    with Image.open(BytesIO(data)) as im:
        assert im.format=='PNG' and im.size==tuple(size) and im.mode=='RGB',f'Unexpected image type/size: {im.mode} {im.size}'
        im.load()


def materialize_member(z,member,path,old,validate):
    path=Path(path)
    if old and path.is_file():
        data=path.read_bytes()
        if len(data)==old['bytes'] and digest_bytes(data)==old['sha256']:
            validate(data);return data,old
    data=z.read(member) # zipfile checks the selected member's CRC
    validate(data);record=dict(bytes=len(data),sha256=digest_bytes(data),zip_crc32=f'{z.getinfo(member).CRC:08x}')
    atomic(path,data);return data,record


def self_test():
    # Timestamp math uses realistic ns and does not silently bridge missing time.
    t=np.datetime64('2011-09-26T12:00:00.123456789','ns').astype('int64')+np.arange(8)*100_000_000
    assert parse_time(b'2011-09-26 12:00:00.123456789\n')[0]==t[0]
    b=t.copy();b[3]+=80_000_000
    clip,runs=choose_clip(t,b,min_frames=3,target_frames=3);assert clip.tolist()==[4,5,6]
    # Raw calibration chain including projection translation.
    T=np.eye(4);P=np.array([[100.,0,50,10],[0,100,30,0],[0,0,1,0]])
    cal=dict(T_rect0_velo=T.tolist(),P2=P.tolist(),image_wh=[100,60]);uv,cam,ix=project(np.array([[0,0,10],[0,0,-1],[100,0,1]]),cal)
    assert ix.tolist()==[0] and np.allclose(uv,[[51,30]]) and np.allclose(cam,[[0,0,10]])
    # Map permutation and canonical names; rejected overlap applies at drive level.
    mem=BytesIO()
    with zipfile.ZipFile(mem,'w') as z:
        z.writestr('train_mapping.txt','2011_09_26 2011_09_26_drive_0001_sync 0000000003\n2011_09_26 2011_09_26_drive_0002_sync 0000000005\n')
        z.writestr('train_rand.txt','2,1')
    mem.seek(0);m=read_mapping(mem,2);assert m['000000']=='2011_09_26_drive_0002'
    assert overlap_for(m['000000'],{'train':{m['000000']},'test':set()})==['train']
    # Synthetic ZIP index, cache CRC/hash and correct RGB/BIN pairing.
    mem=BytesIO();name='2011_09_26_drive_0001';pre=name+'_sync';raw=BytesIO();Image.new('RGB',(100,60)).save(raw,format='PNG')
    ts='\n'.join(str(np.datetime64(int(x),'ns')).replace('T',' ') for x in t).encode()
    with zipfile.ZipFile(mem,'w') as z:
        for sensor,ext,data in [('image_02','png',raw.getvalue()),('velodyne_points','bin',np.array([[0,0,10,.5]],dtype='<f4').tobytes())]:
            z.writestr(f'{pre}/{sensor}/timestamps.txt',ts)
            for i in range(len(t)):z.writestr(f'{pre}/{sensor}/data/{i:010d}.{ext}',data)
    mem.seek(0)
    import tempfile
    with zipfile.ZipFile(mem) as z,tempfile.TemporaryDirectory() as td:
        ids,im,li,a,b=index_drive(z,name);assert ids==list(range(8)) and np.array_equal(a,b)
        p=Path(td)/'rgb.png';data,rec=materialize_member(z,im[0],p,None,lambda x:validate_image(x,[100,60]));assert digest(p)==rec['sha256']
        _,rec2=materialize_member(z,im[0],p,rec,lambda x:validate_image(x,[100,60]));assert rec2==rec
        assert points_from(z.read(li[0])).shape==(1,4)
    print('Synthetic tests: mapping / ns timestamps / gap selection / projection / ZIP and cache integrity: PASS',flush=True)

# 5. Persistent clip selection + export. Only after geometric and timing checks.
def main(root=ROOT):
    import matplotlib.pyplot as plt
    self_test();mapping,groups,prov=get_sources(root)
    base=root/'data_archives/kitti/raw_demo';output=root/'outputs/kitti/raw_demo';base.mkdir(parents=True,exist_ok=True);output.mkdir(parents=True,exist_ok=True)
    counts=Counter(mapping.values());used=set.union(*groups.values())
    candidates=sorted((KNOWN-used),key=lambda x:(not x.startswith('2011_09_26'),-counts[x],x))
    print('\nSuggested raw drive names (historical public archive list; verify on logged-in KITTI page):')
    for i,d in enumerate(candidates,1):print(f'{i:2d}. {d} | mapped object frames: {counts[d]} | overlap: NONE')
    if not candidates:print('No independent candidate in the advisory list. Choose any other available official City/Residential drive; overlap will be checked before download.')
    other=sorted(set(mapping.values())-used-KNOWN)
    if other:print('Other unused mapped drive names (availability NOT verified; compare with official page):',', '.join(other),flush=True)
    print('Official page: https://www.cvlibs.net/datasets/kitti/raw_data.php?type=city')
    # Write a complete audit of previous usage; helps choose a different official raw sequence.
    rows=[dict(drive=d,mapped_object_frames=counts[d],in_advisory_list=d in KNOWN,prior_usage=';'.join(overlap_for(d,groups)) or 'NONE') for d in sorted(set(mapping.values())|KNOWN)]
    pd.DataFrame(rows).to_csv(output/'drive_audit.csv',index=False)
    active=output/'active_selection.json';prev=read_json(active)['drive'] if active.exists() else None
    default=prev or (candidates[0] if candidates else '')
    choice=input(f'Select available official drive name (Enter = {default or "none"}): ').strip() or default
    if choice.isdigit() and 1<=int(choice)<=len(candidates):choice=candidates[int(choice)-1]
    assert choice,'No drive selected. Use another available KITTI raw sequence.'
    drive=normalize_drive(choice);overlap=overlap_for(drive,groups)
    assert not overlap,f'{drive} overlaps {overlap}. Choose a different drive; nothing downloaded.'
    date=drive[:10];dest=base/drive;out=output/drive;dest.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    write_json(active,dict(drive=drive,selection_scope='no mapped train/val/test/pilot drive overlap'))
    print(f'Drive: {drive} | no overlap with mapped train/val/test/pilot: PASS',flush=True)
    print('Select synced+rectified, NOT unsynced+unrectified, and calibration for date',date,flush=True)
    path=dest/'manifest.json';report_path=out/'stage09a_status.json'
    if path.exists() and report_path.exists():
        m=read_json(path);r=read_json(report_path)
        if (r['stage_09A']=='PASS' and m['provenance']==prov and m['config']==CFG and digest(path)==r['manifest_sha256']):
            okay=True
            for record in m['frames']:
                for k in ['image','lidar']:
                    z=dest/record[k]['file'];okay &= z.is_file() and z.stat().st_size==record[k]['bytes'] and digest(z)==record[k]['sha256']
            calfile=dest/'calibration.json';okay &= calfile.is_file() and digest(calfile)==m['calibration_sha256']
            if okay:
                write_json(output/'stage09a_status.json',r);print('Verified saved clip; no downloads needed.');print(json.dumps(r,indent=2));return
    archives=dest/'archives';rawzip=downloaded_file(root,archives,drive+'_sync.zip');calzip=downloaded_file(root,base/'calibration_archives',date+'_calib.zip')
    print('Hashing input archives...',flush=True);identity=dict(raw_zip_sha256=digest(rawzip),calib_zip_sha256=digest(calzip),drive=drive,config=CFG,provenance=prov)
    with zipfile.ZipFile(calzip) as z:cal,c,v=calibration(z,date)
    for p,data in [('calib_cam_to_cam.txt',c),('calib_velo_to_cam.txt',v)]:atomic(dest/'raw_calibration'/p,data)
    write_json(dest/'calibration.json',cal)
    checkpoint=dest/'extraction_checkpoint.json';saved=read_json(checkpoint) if checkpoint.exists() else dict(identity=identity,records={})
    assert saved['identity']==identity,'Extraction belongs to a different input/config. Do not overwrite old cache.'
    records=saved['records'];frames=[];summary=[];previews=[]
    with zipfile.ZipFile(rawzip) as z:
        ids,cam,lid,a,b=index_drive(z,drive);clip,runs=choose_clip(a,b)
        pick=set(clip[np.linspace(0,len(clip)-1,CFG['preview_indices'],dtype=int)].tolist());print(f'Archive frames: {len(ids)} | selected {len(clip)} consecutive synchronized pairs, {clip[0]}–{clip[-1]}',flush=True)
        for n,i0 in enumerate(clip,1):
            i=int(i0);fid=f'{i:010d}';old=records.get(fid,{})
            ip=f'image_02/data/{fid}.png';lp=f'velodyne_points/data/{fid}.bin'
            rgb,ir=materialize_member(z,cam[i],dest/ip,old.get('image'),lambda x:validate_image(x,cal['image_wh']))
            cloud,lr=materialize_member(z,lid[i],dest/lp,old.get('lidar'),points_from)
            p=points_from(cloud);uv,camxyz,_=project(p[:,:3],cal);assert len(uv)>100,'Projection support too low; inspect calibration'
            records[fid]=dict(image=ir,lidar=lr)
            frame=dict(frame_id=fid,camera_timestamp_ns=int(a[i]),lidar_timestamp_ns=int(b[i]),relative_time_s=(int(a[i])-int(a[clip[0]]))*1e-9,camera_lidar_delta_ms=(int(a[i])-int(b[i]))*1e-6,
                       image=dict(file=ip,**ir),lidar=dict(file=lp,**lr),lidar_points=int(len(p)),projected_points=int(len(uv)))
            frames.append(frame);summary.append({k:x for k,x in frame.items() if k not in ('image','lidar')})
            if i in pick:
                with Image.open(BytesIO(rgb)) as im:im=im.copy()
                previews.append((fid,im,uv,camxyz,p))
            if n%CFG['checkpoint_every']==0 or n==len(clip):write_json(checkpoint,saved);print(f'Validated {n}/{len(clip)} frame pairs | checkpoint saved',flush=True)
    df=pd.DataFrame(summary);df.to_csv(out/'frames.csv',index=False)
    manifest=dict(drive=drive,date=date,config=CFG,provenance=prov,raw_zip_sha256=identity['raw_zip_sha256'],calib_zip_sha256=identity['calib_zip_sha256'],
                  calibration_file='calibration.json',calibration_sha256=digest(dest/'calibration.json'),frames=frames,
                  frame_selection='earliest longest run satisfying fixed timestamp gates, first up to 250 frames; no detections/GT used',
                  goal='independent raw demonstration only; no labels used; not another official KITTI test evaluation')
    write_json(path,manifest)
    # Visual inspection gate remains explicitly pending. Plot actual projected points + BEV.
    fig,ax=plt.subplots(len(previews),2,figsize=(14,3.6*len(previews)),squeeze=False,gridspec_kw={'width_ratios':[2.2,1]})
    for row,(fid,im,uv,xyz,pts) in zip(ax,previews):
        row[0].imshow(im);sc=row[0].scatter(uv[:,0],uv[:,1],c=np.clip(xyz[:,2],0,80),s=.55,cmap='turbo',vmin=0,vmax=80,alpha=.8)
        row[0].set(title=f'{drive} | frame {fid} | projected points',xlim=(0,im.width),ylim=(im.height,0));row[0].axis('off');fig.colorbar(sc,ax=row[0],fraction=.025,label='Rectified cam0 depth (m)')
        mask=(pts[:,0]>=0)&(pts[:,0]<=70)&(np.abs(pts[:,1])<30);q=pts[mask]
        row[1].scatter(-q[:,1],q[:,0],c=np.clip(q[:,2],-2,3),s=.35,cmap='viridis',vmin=-2,vmax=3);row[1].scatter([0],[0],marker='^',c='orange');row[1].set(xlim=(-30,30),ylim=(0,70),xlabel='LiDAR right (m)',ylabel='LiDAR forward (m)',title='Raw LiDAR BEV');row[1].set_aspect('equal')
    fig.tight_layout();fig.savefig(out/'alignment_preview.png',dpi=145);plt.show();plt.close(fig)
    report=dict(stage_09A='PASS',dataset='KITTI Raw synced+rectified',drive=drive,sequence_frames=len(frames),first_frame=frames[0]['frame_id'],last_frame=frames[-1]['frame_id'],duration_seconds=frames[-1]['relative_time_s'],
                median_camera_period_ms=float(np.median(np.diff(df.camera_timestamp_ns.to_numpy('int64')))*1e-6),max_camera_lidar_delta_ms=float(df.camera_lidar_delta_ms.abs().max()),median_projected_points=float(df.projected_points.median()),mean_lidar_points=float(df.lidar_points.mean()),image_wh=cal['image_wh'],
                train_drive_overlap=False,val_drive_overlap=False,test_drive_overlap=False,pilot_drive_overlap=False,overlap_scope='official object-training devkit mapping, exact drive identities only; not a guarantee against geographically similar scenes',
                manifest=str(path),manifest_sha256=digest(path),data_root=str(dest),calibration=str(dest/'calibration.json'),frames_csv=str(out/'frames.csv'),preview=str(out/'alignment_preview.png'),weights_sha256=prov['weights_sha256'],frozen_policy_sha256=prov['frozen_policy_sha256'],
                raw_zip_sha256=identity['raw_zip_sha256'],calib_zip_sha256=identity['calib_zip_sha256'],cache_bytes=sum(r[k]['bytes'] for r in frames for k in ('image','lidar')),visual_review='PENDING_USER_REVIEW',true_reprojection_error='NOT_MEASURED',inference='NOT_STARTED',ground_truth_used=False,verified_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(report_path,report);write_json(output/'stage09a_status.json',report);print(json.dumps(report,indent=2),flush=True);print('STAGE 09A CHECKS: PASS — send alignment preview for review',flush=True)

if __name__=='__main__':
    if '--self-test' in sys.argv:self_test()
    else:
        from google.colab import drive
        drive.mount('/content/drive');main()
