"""Compare two Jetson road/lane runs against the same recorded video/rlog."""
import argparse
import json
import re
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

from .core import sha256, timing_summary
from .road import unpack


def overlay(frame, masks, state):
    image = frame.copy()
    for mask, color, alpha in ((masks[0],(60,210,60),.32),(masks[1],(230,75,255),.8)):
        image[mask] = (image[mask]*(1-alpha)+np.array(color)*alpha).astype(np.uint8)
    for obj in state['detections']:
        a,b,c,d = [int(round(v)) for v in obj['box']]
        cv2.rectangle(image,(a,b),(c,d),(255,235,70),1)
        cv2.putText(image,obj['label'],(max(a,0),max(12,b-3)),cv2.FONT_HERSHEY_SIMPLEX,.36,(255,235,70),1,cv2.LINE_AA)
    points=state.get('path_pixels',[])
    if len(points)>1:
        cv2.polylines(image,[np.rint(points).astype(np.int32)],False,(10,220,255),2,cv2.LINE_AA)
    return image


def mask_iou(a,b):
    union = int((a|b).sum())
    return float((a&b).sum()/union) if union else 1.


def candidates(frames, fps, maximum=8):
    selected=[]
    for frame in sorted(frames,key=lambda f:f['difference'],reverse=True):
        if all(abs(frame['index']-other['index'])>=fps*3 for other in selected):
            selected.append(frame)
        if len(selected)>=maximum:
            break
    return sorted(selected,key=lambda f:f['index'])


def refresh(output, device_results):
    """Refresh timing evidence/UI without running inference or encoding again."""
    summary=json.loads((output/'summary.json').read_text(encoding='utf-8'))
    for model in ('yolop','yolopv2'):
        directory=device_results/'recheck'/model
        if (directory/'result.json').is_file():
            run=json.loads((directory/'result.json').read_text())
            ram=re.findall(r'\bRAM (\d+)/(\d+)MB',(directory/'tegrastats.log').read_text())
            run['system_ram_peak_mb']=max((int(a) for a,b in ram),default=None)
            run['system_ram_total_mb']=int(ram[0][1]) if ram else None
            summary['concurrent']['recheck_'+model]=run
    payload={**summary,'comparison_note':'동일 영상·416×640 입력·TensorRT FP16 도로/차선 헤드. 정답 라벨 없는 관찰 시험.',
             'segments':[json.loads((output/s['id']/'review.json').read_text(encoding='utf-8')) for s in summary['segments']]}
    finding_path=output.parent/'findings.json'
    if finding_path.is_file():
        payload['assessment']=json.loads(finding_path.read_text(encoding='utf-8'))['assessment']
    template=Path(__file__).with_name('road_viewer.html').read_text(encoding='utf-8')
    (output/'index.html').write_text(template.replace('__PAYLOAD__',json.dumps(payload,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')),encoding='utf-8')
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')


def build(selection_path, device_results, fusion, output, pointer=None):
    if output.exists():
        raise FileExistsError('Use a new result directory')
    selected=json.loads(selection_path.read_text(encoding='utf-8'))['segments']
    complete=json.loads((device_results/'complete.json').read_text())
    if not complete.get('complete'):
        raise ValueError('Device comparison incomplete')
    output.mkdir(parents=True)
    payload={'segments':[], 'control_enabled':False, 'accuracy_evaluated':False,
             'comparison_note':'동일 영상·416×640 입력·TensorRT FP16 도로/차선 헤드. 정답 라벨 없는 관찰 시험.',
             'concurrent':{name:json.loads((device_results/'corun'/name/'result.json').read_text())
                           for name in ('baseline','yolop','yolopv2')}}
    for name, run in payload['concurrent'].items():
        text=(device_results/'corun'/name/'tegrastats.log').read_text()
        ram=re.findall(r'\bRAM (\d+)/(\d+)MB',text)
        run['system_ram_peak_mb']=max((int(a) for a,b in ram),default=None)
        run['system_ram_total_mb']=int(ram[0][1]) if ram else None
    aggregate={m:[] for m in ('yolop','yolopv2')}
    for item in selected:
        sid=item['id']
        target=output/sid
        target.mkdir()
        states=[json.loads(line) for line in (fusion/sid/'fusion.jsonl').read_text().splitlines()]
        geometry=json.loads((fusion/sid/'meta.json').read_text())
        if geometry['rlog_sha256']!=item['rlog_sha256'] or sha256(item['video'])!=item['video_sha256']:
            raise ValueError('Video/rlog provenance mismatch')
        loaded={}
        metrics={}
        summaries={}
        for model in aggregate:
            directory=device_results/'runs'/sid/model
            summaries[model]=json.loads((directory/'summary.json').read_text())
            if summaries[model]['source_sha256']!=item['video_sha256'] or summaries[model]['frames']!=len(states):
                raise ValueError('Model inputs/frame sequence differ')
            metrics[model]=[json.loads(line) for line in (directory/'frames.jsonl').read_text().splitlines()]
            if [x['index'] for x in metrics[model]]!=list(range(len(states))):
                raise ValueError('Incomplete frame sequence')
            with np.load(directory/'masks.npz') as data:
                loaded[model]=data['masks']
                if (int(data['width']),int(data['height']))!=(526,330) or loaded[model].shape!=(len(states),2,21698):
                    raise ValueError('Mask dimensions differ')
            aggregate[model].extend(x['processing_ms'] for x in metrics[model])
        fps=summaries['yolop']['fps']
        if fps!=summaries['yolopv2']['fps'] or fps!=geometry['source_fps']:
            raise ValueError('Frame rates differ')
        cap=cv2.VideoCapture(item['video'])
        logfile=(target/'encode.log').open('w')
        encoder=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','warning',
            '-f','rawvideo','-pixel_format','bgr24','-video_size','1072x366','-framerate',str(fps),'-i','pipe:0',
            '-an','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',
            str(target/'comparison.mp4')],stdin=subprocess.PIPE,stdout=logfile,stderr=subprocess.STDOUT)
        frames=[]
        snapshots=[]
        try:
            for index,state in enumerate(states):
                if state['index']!=index or abs(state['time']-index/fps)>.001:
                    raise ValueError('Rlog frame order differs')
                ok, frame=cap.read()
                if not ok or frame.shape[:2]!=(330,526):
                    raise ValueError('Missing original frame')
                masks={model:unpack(loaded[model][index],526,330)[0] for model in aggregate}
                display=np.full((366,1072,3),20,np.uint8)
                for x,model,title in ((0,'yolop','YOLOP'),(546,'yolopv2','YOLOPv2')):
                    cv2.putText(display,title,(x+10,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(245,245,245),1,cv2.LINE_AA)
                    display[36:366,x:x+526]=overlay(frame,masks[model],state)
                encoder.stdin.write(display.tobytes())
                if index in (200,600,1000,1180):
                    filename=f'frame-{index:04d}.jpg'
                    cv2.imwrite(str(target/filename),display,[cv2.IMWRITE_JPEG_QUALITY,94])
                    snapshots.append({'frame':index,'file':filename})
                ri=mask_iou(masks['yolop'][0],masks['yolopv2'][0])
                li=mask_iou(masks['yolop'][1],masks['yolopv2'][1])
                frames.append({'index':index,'time':index/fps,'frame_id':state['frame_id'],'car':state['car'],
                               'path_available':bool(state['path_pixels']),'road_iou':ri,'lane_iou':li,
                               'difference':.6*(1-ri)+.4*(1-li),
                               'models':{m:{k:metrics[m][index][k] for k in ('processing_ms','road_fraction','lane_fraction')} for m in aggregate}})
            if cap.read()[0]:
                raise ValueError('Unexpected extra original frame')
        finally:
            cap.release()
            encoder.stdin.close()
            encoder.wait(timeout=120)
            logfile.close()
        if encoder.returncode:
            raise RuntimeError('Comparison video encoding failed')
        segment={'id':sid,'video':sid+'/comparison.mp4','fps':fps,'frames':frames,'summaries':summaries,
                 'candidates':candidates(frames,fps),'snapshots':snapshots,
                 'source_sha256':item['video_sha256'],'rlog_sha256':item['rlog_sha256'],
                 'fusion_sha256':sha256(fusion/sid/'fusion.jsonl'),'video_sha256':sha256(target/'comparison.mp4')}
        (target/'review.json').write_text(json.dumps(segment,ensure_ascii=False,allow_nan=False),encoding='utf-8')
        payload['segments'].append(segment)
        print(json.dumps({'segment':sid,'frames':len(frames),'video_bytes':(target/'comparison.mp4').stat().st_size}),flush=True)
    payload['timings']={m:timing_summary(v) for m,v in aggregate.items()}
    template=Path(__file__).with_name('road_viewer.html').read_text(encoding='utf-8')
    page=template.replace('__PAYLOAD__',json.dumps(payload,ensure_ascii=False,allow_nan=False).replace('<','\\u003c'))
    (output/'index.html').write_text(page,encoding='utf-8')
    summary={'timings':payload['timings'],'segments':[{'id':s['id'],'frames':len(s['frames'])} for s in payload['segments']],
             'concurrent':payload['concurrent'],'control_enabled':False,'accuracy_evaluated':False}
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    if pointer:
        pointer.parent.mkdir(parents=True,exist_ok=True)
        pointer.write_text(json.dumps({'report':str((output/'index.html').resolve()),'models':['yolop','yolopv2']}),encoding='utf-8')
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--device-results',type=Path,required=True)
    p.add_argument('--fusion-review',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--pointer',type=Path)
    a=p.parse_args()
    build(a.selection,a.device_results,a.fusion_review,a.output,a.pointer)


if __name__=='__main__':
    main()
