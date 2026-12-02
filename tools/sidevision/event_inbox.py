"""Verified event import into the existing box/mask editor."""
import hashlib
import json
from pathlib import Path

from .core import sha256
from .learning_events import read_event, write_json
import zipfile
import shutil


def import_event(archive, root):
    from .runtime import configure_runtime
    configure_runtime()
    import cv2
    import numpy as np
    meta,rows,data=read_event(archive)
    digest=sha256(archive);out=Path(root)/digest
    if (out/'status.json').is_file() and json.loads((out/'status.json').read_text())['state']=='complete':return out
    if out.exists():raise FileExistsError('미완료 가져오기 폴더가 있습니다: '+str(out))
    # Validate image geometry before creating any output.
    for row in rows:
        image=cv2.imdecode(np.frombuffer(data[row['image']],np.uint8),cv2.IMREAD_COLOR)
        if image is None or image.shape[:2]!=(row['height'],row['width']):raise ValueError('Event image geometry mismatch')
        for name in row.get('masks',[]):
            mask=cv2.imdecode(np.frombuffer(data[name],np.uint8),cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape!=image.shape[:2] or not np.isin(mask,[0,255]).all():raise ValueError('Invalid event mask')
    if len({(r['width'],r['height']) for r in rows})!=1:raise ValueError('Mixed geometry in event')
    out.mkdir(parents=True);(out/'images').mkdir();(out/'masks').mkdir()
    write_json(out/'status.json',{'state':'importing'})
    for name,payload in data.items():
        (out/name).write_bytes(payload)
    write_json(out/'event.json',meta)
    inputs=[{'name':Path(r['image']).name,'sha256':hashlib.sha256(data[r['image']]).hexdigest()} for r in rows]
    identity=hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()
    intervals=np.diff([r['received_monotonic_s'] for r in rows])
    frames=[];fps=float(np.clip(1/np.median(intervals),1,30)) if len(intervals) else 5.
    w,h=rows[0]['width'],rows[0]['height']
    # Even-sized MP4 preview only; original JPEG dimensions/bytes remain intact.
    writer=cv2.VideoWriter(str(out/'preview.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w+w%2,h+h%2))
    if not writer.isOpened():raise ValueError('MP4 preview writer unavailable')
    try:
        for i,row in enumerate(rows):
            image=cv2.imdecode(np.frombuffer(data[row['image']],np.uint8),cv2.IMREAD_COLOR)
            if w%2 or h%2:image=cv2.copyMakeBorder(image,0,h%2,0,w%2,cv2.BORDER_REPLICATE)
            writer.write(image)
            frames.append({'type':'frame','index':i,'source_time_s':row['received_monotonic_s']-rows[0]['received_monotonic_s'],
                           'preview_time_s':i/fps,'width':w,'height':h,'detections':row['detections'],
                           'event_context':row.get('context',{}),'source_frame_id':row.get('source_frame_id'),
                           'image_name':Path(row['image']).name,'review_reasons':row.get('review_reasons',[])})
    finally:writer.release()
    summary={'frames':len(frames),'source_name':Path(archive).name,'source_path':str(out/'images'),
             'source_identity':identity,'inputs':inputs,'source_fps':fps,'preview_fps':fps,
             'route_id':meta.get('route_id') or 'unknown-live-drive',
             'control_enabled':False,'event_archive_sha256':digest,'event_reasons':meta['reasons'],
             'perception':meta.get('perception',{}),'model':'yolo26s','recognition_profile':{},
             'timestamp_scope':'Exact received monotonic times in observations.jsonl; preview uses median received frame rate'}
    write_json(out/'summary.json',summary)
    (out/'detections.jsonl').write_text(''.join(json.dumps(f,ensure_ascii=False)+'\n' for f in frames),encoding='utf-8')
    write_json(out/'status.json',{'state':'complete'})
    return out


def import_folder(source, inbox):
    source=Path(source)
    # At a USB root, unrelated personal ZIP files must remain untouched/ignored.
    own=sorted(source.glob('sidevision-event-*.zip'))+sorted(source.glob('sidevision-rlogs-*.zip'))
    paths=own or sorted(source.glob('*.zip'))
    if (source/'Sidevision').is_dir():paths+=sorted((source/'Sidevision').glob('*/candidates/*.zip'))
    from .rlog_capture import validate_package,SCHEMA
    bundles=[];reviews=[]
    for p in paths:
        meta=validate_package(p)
        if meta['schema']==SCHEMA:bundles.append(p)
        else:reviews.append(import_event(p,inbox))
    for p in bundles:attach_rlogs(p,inbox)
    return reviews


def attach_rlogs(bundle,inbox):
    from .rlog_capture import read_bundle
    meta=read_bundle(bundle);review=Path(inbox)/meta['event_sha256']
    if not (review/'summary.json').is_file():return False
    summary=json.loads((review/'summary.json').read_text(encoding='utf-8'))
    if summary.get('event_archive_sha256')!=meta['event_sha256'] or summary.get('route_id')!=meta['route_id']:
        raise ValueError('Rlog/event identity mismatch')
    with zipfile.ZipFile(bundle) as z:
        for name,item in meta['files'].items():
            target=review/name;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                if sha256(target)!=item['sha256']:raise ValueError('Conflicting original rlog preserved')
                continue
            with z.open(name) as src,target.open('xb') as dst:shutil.copyfileobj(src,dst,1024*1024)
            if sha256(target)!=item['sha256']:raise ValueError('Imported rlog hash mismatch')
    write_json(review/'rlogs.json',meta)
    # Existing human annotations/masks stay untouched when logs arrive later.
    summary['original_rlogs']=list(meta['files']);summary['original_rlog_bundle_sha256']=sha256(bundle)
    write_json(review/'summary.json',summary)
    return True
