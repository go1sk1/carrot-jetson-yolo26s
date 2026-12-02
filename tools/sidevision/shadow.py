"""Stage 4: offline YOLO/rlog observations and review suggestions, never controls.

Candidates are deliberately not labelled false positives, missed vehicles or
cut-ins. Neither model is ground truth and their task/FOV may differ. No metric
distance or time-to-collision is inferred from a 2-D YOLO box.
"""
import argparse
from collections import Counter, defaultdict
import html
import hashlib
import json
import math
from pathlib import Path
import subprocess
import shutil

from .comma_log import CommaLog
from .core import iou, sha256, timing_summary

VEHICLES = {2, 3, 5, 7}
LABELS = {
    'short_track': '짧게 나타난 검출',
    'class_overlap': '차종이 다른 겹친 상자',
    'track_gap': '같은 추적 ID의 검출 공백',
    'yolo_context': 'YOLO 차량 있음 · 콤마 선행차 미확정',
    'comma_context': '콤마 선행차 있음 · YOLO 차량 확신 낮음/없음',
    'lead_transition': '콤마 선행차 확률 변화',
    'lateral_motion': '영상 중앙 쪽으로 이동한 차량',
    'braking': '감속 구간',
    'steering': '큰 조향 구간',
    'sync_gap': '같은 프레임의 콤마 모델 없음',
}
POLICY = {
    'yolo_vehicle_confidence': .35, 'comma_lead_high': .7, 'comma_lead_low': .3,
    'different_vehicle_class_iou': .65, 'short_track_max_s': .45,
    'yolo_only_min_s': .5, 'comma_only_min_s': .3,
    'braking_accel_mps2': -1.2, 'steering_abs_deg': 45,
    'scope': 'offline review suggestions, not labels, physical identity, or control decisions',
}


def safe_number(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def lead_probability(state):
    model = state.get('model')
    if model is None:
        return None
    leads = [x.get('prob') for x in model.get('leadsV3', [])
             if abs(x.get('probTime', 0)) < 1e-6 and safe_number(x.get('prob'))]
    return max(leads) if leads else None


def minimal_state(state):
    # Keep the same-frame model. Do not introduce future samples or interpolate
    # unrelated detections to a model lead. Radar may explicitly link to a model
    # published after exposure; the provenance/offset remains visible.
    result = {k:state.get(k) for k in ('frame_id','timestamp','car','radar','alignment','reason')}
    model = state.get('model')
    result['model'] = None
    if model:
        def xy(value):
            return {k:value.get(k, []) for k in ('x', 'y')}
        result['model'] = {
            'mono':model['mono'], 'timestamp':model['timestamp'],
            'position':xy(model['position']),
            'laneLines':[xy(v) for v in model['laneLines']],
            'laneLineProbs':model['laneLineProbs'],
            'roadEdges':[xy(v) for v in model['roadEdges']],
            'leadsV3':model['leadsV3']}
    return result


def observations(records, log):
    result = []
    previous = -1
    for record in records:
        index = record['index']
        if index <= previous or record.get('cycle', 0):
            raise ValueError('Frames must increase and must not contain looped playback')
        previous = index
        state = log.at(index)
        result.append({'index':index, 'time':record['source_time_s'],
            'processing_ms':record['processing_ms'],
            'detections':[{k:d[k] for k in ('box','class_id','label','confidence','track_id','first_seen_s') if k in d}
                          for d in record['detections']],
            'duplicate_boxes_removed':record.get('duplicate_boxes_removed',0),
            'comma':minimal_state(state)})
    return result


def candidates(frames, width, fps):
    events, flags, tracks = [], defaultdict(list), defaultdict(list)
    step = 1 / fps
    def add(kind, start, end, detail, track_id=None):
        events.append({'kind':kind, 'label':LABELS[kind], 'start':round(start,3),
            'end':round(end,3), 'detail':detail, 'track_id':track_id,
            'review_status':'unreviewed'})
    for n, frame in enumerate(frames):
        t, state = frame['time'], frame['comma']
        ds = frame['detections']
        vehicles = [d for d in ds if d['class_id'] in VEHICLES and d['confidence'] >= .35]
        p, car = lead_probability(state), state.get('car') or {}
        flags['yolo_context'].append(bool(vehicles) and p is not None and p < .3)
        flags['comma_context'].append(not vehicles and p is not None and p >= .7)
        flags['sync_gap'].append(state.get('model') is None)
        flags['class_overlap'].append(any(a['class_id'] != b['class_id'] and iou(a['box'],b['box']) >= .65
            for i,a in enumerate(vehicles) for b in vehicles[i+1:]))
        moving = car.get('vEgo', 0) > 3
        flags['braking'].append(moving and car.get('aEgo',0) <= -1.2)
        flags['steering'].append(moving and abs(car.get('steeringAngleDeg',0)) >= 45)
        flags['lead_transition'].append(p is not None and p >= .5)
        for d in ds:
            if d.get('track_id') is not None:
                tracks[d['track_id']].append((n,d))
    min_duration = {'yolo_context':.5, 'comma_context':.3, 'braking':.4, 'steering':.4,
                    'sync_gap':.2, 'class_overlap':.1, 'lead_transition':.3}
    for kind, values in flags.items():
        start = None
        for n in range(len(values)+1):
            on = n < len(values) and values[n]
            discontinuity = n > 0 and n < len(frames) and frames[n]['time']-frames[n-1]['time'] > step*1.6
            if start is not None and (not on or discontinuity):
                a,b = frames[start]['time'],frames[n-1]['time']
                if b-a+step >= min_duration[kind]-1e-6:
                    if kind != 'lead_transition' or (start > 0 and lead_probability(frames[start-1]['comma']) is not None):
                        detail = {
                            'yolo_context':'YOLO 차량 신뢰도 35% 이상 검출, 콤마 현재 선행차 확률 30% 미만. 주변 차량과 선행차는 판단 대상이 다르므로 누락을 뜻하지 않습니다.',
                            'comma_context':'콤마 현재 선행차 확률 70% 이상, YOLO 차량 신뢰도 35% 이상 검출 없음. 25~35% 상자는 화면에 남아 있을 수 있습니다.',
                            'lead_transition':'콤마 현재 선행차 확률이 50% 이상으로 유지되기 시작한 시점. 동일한 YOLO 객체인지 확인하기 전에는 선행 검출 시간으로 계산하지 않습니다.',
                        }.get(kind,'자동 검토 후보입니다. 원인과 동일 객체 여부는 영상에서 확인하세요.')
                        add(kind,a,b,detail)
                start = None
            if on and start is None:
                start = n
    for track_id, entries in tracks.items():
        first, last = entries[0][0], entries[-1][0]
        a,b = frames[first]['time'],frames[last]['time']
        if b-a+step <= .45+1e-6 and first > 0 and last < len(frames)-1:
            add('short_track',a,b,f'{len(entries)}회 검출, {entries[0][1]["label"]}; ID 변경·가림·실제 객체도 가능',track_id)
        last_gap, last_motion = -100., -100.
        for j,(n,d) in enumerate(entries):
            t = frames[n]['time']
            if j:
                gap = t-frames[entries[j-1][0]]['time']
                if gap >= max(.15,step*2.5) and t-last_gap > 2:
                    add('track_gap',t-gap,t,f'{gap:.2f}초 검출 공백; 가림/ID 변경 여부 확인',track_id)
                    last_gap = t
            old = next(((k,x) for k,x in reversed(entries[:j]) if .8 <= t-frames[k]['time'] <= 1.2), None)
            if not old or t-last_motion <= 3:
                continue
            k,prev = old
            if d['class_id'] not in VEHICLES or d['confidence'] < .35:
                continue
            span = [frames[x]['comma'].get('car') for x in range(k,n+1)]
            if not span or any(not c or c.get('vEgo',0) <= 3 or abs(c.get('steeringAngleDeg',0)) >= 8 for c in span):
                continue
            x0 = (prev['box'][0]+prev['box'][2])/2/width
            x1 = (d['box'][0]+d['box'][2])/2/width
            if abs(x0-.5) >= .15 and abs(x1-.5) <= .1 and abs(x0-.5)-abs(x1-.5) >= .07:
                add('lateral_motion',frames[k]['time'],t,'화면 중앙 방향 이동만 감지. 차로 침범·거리·실제 끼어들기를 확정하지 않습니다.',track_id)
                last_motion = t
    # Nearby same-kind/track candidates become a single bounded review item.
    merged = []
    for e in sorted(events, key=lambda x:(x['kind'],str(x['track_id']),x['start'])):
        if merged and (e['kind'],e['track_id']) == (merged[-1]['kind'],merged[-1]['track_id']) and e['start']-merged[-1]['end'] <= .4:
            merged[-1]['end'] = max(merged[-1]['end'],e['end'])
        else:
            merged.append(e)
    merged.sort(key=lambda e:(e['start'],e['kind']))
    for e in merged:
        key=json.dumps([e['kind'],e['start'],e['end'],e['track_id']],separators=(',',':'))
        e['id']='e-'+hashlib.sha256(key.encode()).hexdigest()[:16]
    return merged


def load_detections(path, video_sha256):
    with Path(path).open(encoding='utf-8') as f:
        meta = json.loads(next(f))
        if meta.get('type') != 'meta' or meta.get('control_enabled') is not False:
            raise ValueError('Expected offline native TRT output')
        if [x['sha256'] for x in meta['inputs']] != [video_sha256]:
            raise ValueError('Detection output is from another video')
        records = [r for line in f if (r:=json.loads(line)).get('type') == 'frame']
    if not records:
        raise ValueError('No inference frames')
    return meta, records


def build_segment(selected, detections, output):
    video,rlog = Path(selected['video']),Path(selected['rlog'])
    if sha256(video) != selected['video_sha256'] or sha256(rlog) != selected['rlog_sha256']:
        raise ValueError('Original input changed since selection')
    meta,records = load_detections(detections, selected['video_sha256'])
    log = CommaLog(rlog,str(video))
    rows = observations(records,log)
    fps = meta['source_fps']
    events = candidates(rows,meta['width'],fps)
    output.mkdir(parents=True,exist_ok=True)  # build() allows only a new/empty tree
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    # Encode the full original sequence, outside Jetson inference timing.
    # qcamera TS may contain slightly irregular PTS. The detector uses decoded
    # frame indices; preserve every frame and explicitly retime the review CFR.
    # Merely copying timestamps can shift overlays by one frame near the end.
    subprocess.run([ffmpeg,'-nostdin','-v','error','-i',str(video),'-an',
        '-vf',f'setpts=N/({fps}*TB)','-r',str(fps),'-fps_mode','cfr','-c:v','libx264',
        '-preset','veryfast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(output/'preview.mp4')],check=True)
    import cv2
    cap = cv2.VideoCapture(str(output/'preview.mp4'))
    if not cap.isOpened():
        raise ValueError('Cannot decode generated preview')
    preview_fps = cap.get(cv2.CAP_PROP_FPS)
    nvideo = 0
    try:
        while True:
            ok,image = cap.read()
            if not ok: break
            if image.shape[:2] != (meta['height'],meta['width']):
                raise ValueError('Preview geometry mismatch')
            nvideo += 1
    finally:
        cap.release()
    probe = {'nb_read_frames':nvideo,'width':meta['width'],'height':meta['height'],
             'fps':preview_fps,'method':'full sequential OpenCV decode'}
    if nvideo != len(rows) or [r['index'] for r in rows] != list(range(nvideo)):
        raise ValueError('Review requires every original frame, with verified frame count')
    if not math.isfinite(preview_fps) or abs(preview_fps-fps) > .01:
        raise ValueError('Preview frame rate mismatch')
    summary = {'id':selected['id'],'selection_reasons':selected['selection_reasons'],
        'frames':len(rows), 'video_duration_s':len(rows)/fps,
        'same_frame_model':sum(r['comma']['model'] is not None for r in rows),
        'encoded_frame_mapping':sum(r['comma'].get('frame_id') is not None for r in rows),
        'car_context':sum(r['comma'].get('car') is not None for r in rows),
        'radar_context':sum(r['comma'].get('radar') is not None for r in rows),
        'detections':sum(len(r['detections']) for r in rows),
        'empty_frames':sum(not r['detections'] for r in rows),
        'duplicate_boxes_removed':sum(r['duplicate_boxes_removed'] for r in rows),
        'candidates':dict(Counter(e['kind'] for e in events)),
        'processing':timing_summary([r['processing_ms'] for r in rows]),
        'rlog_invalid_messages_skipped':log.invalid, 'rlog_unknown_messages':log.unknown,
        'control_enabled':False,'accuracy_measured':False,'earlier_detection_benefit_measured':False}
    fullmeta = {**meta, 'id':selected['id'], 'source_path':str(video), 'rlog_path':str(rlog),
        'rlog_sha256':selected['rlog_sha256'],'candidate_policy':POLICY,
        'review_schema':'sidevision-shadow-review-v1',
        'preview_time_scope':'CFR decoded-frame index/source_fps, explicitly retimed; sensor timestamp remains separately in comma.timestamp.',
        'timing_note':'Recorded video processed offline on Jetson; processing is not capture-to-control latency.',
        'comparison_note':'YOLO detects scene objects; comma model supplies current/future lead hypotheses, not all scene boxes. Counts do not measure accuracy.'}
    payload = {'meta':fullmeta,'summary':summary,'frames':rows,'events':events,'labels':LABELS}
    (output/'observations.jsonl').write_text('\n'.join(json.dumps(r,ensure_ascii=False,allow_nan=False) for r in rows)+'\n',encoding='utf-8')
    (output/'events.json').write_text(json.dumps(events,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (output/'meta.json').write_text(json.dumps(fullmeta,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (output/'preview-verification.json').write_text(json.dumps(probe,indent=2),encoding='utf-8')
    template = Path(__file__).with_name('shadow_viewer.html').read_text(encoding='utf-8')
    (output/'report.html').write_text(template.replace('__PAYLOAD__',json.dumps(payload,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')),encoding='utf-8')
    return summary


def build(selection, runs, output):
    chosen = json.loads(Path(selection).read_text(encoding='utf-8'))
    output = Path(output)
    if output.exists() and any(p.is_file() or p.is_symlink() for p in output.rglob('*')):
        raise FileExistsError('Output already contains files; use a new directory')
    output.mkdir(parents=True,exist_ok=True)
    summaries=[]
    for selected in chosen['segments']:
        s = build_segment(selected,Path(runs)/selected['id']/'detections.jsonl',output/selected['id'])
        summaries.append(s)
        print(json.dumps(s,ensure_ascii=False),flush=True)
    aggregate={'segments':summaries,'total_frames':sum(s['frames'] for s in summaries),
        'same_frame_model':sum(s['same_frame_model'] for s in summaries),
        'duration_s':sum(s['video_duration_s'] for s in summaries),
        'control_enabled':False,'accuracy_measured':False,'earlier_detection_benefit_measured':False,
        'scope':'Selected recorded segments, not a closed-loop or onroad test; suggestions require visual review.'}
    (output/'summary.json').write_text(json.dumps(aggregate,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=[]
    for s in summaries:
        reasons=', '.join(s['selection_reasons'])
        lines.append(f'<tr><td><a href="{s["id"]}/report.html">{s["id"]}</a></td><td>{html.escape(reasons)}</td>'
            f'<td>{s["frames"]}</td><td>{s["same_frame_model"]}/{s["frames"]}</td>'
            f'<td>{s["processing"]["p95_ms"]:.1f}ms</td><td>{sum(s["candidates"].values())}</td></tr>')
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>Sidevision 4단계 기록 시험</title>
<style>body{font:16px system-ui;background:#101827;color:#e5edf8;max-width:1200px;margin:32px auto;padding:20px}a{color:#7dd3fc}table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:12px;border-bottom:1px solid #38465e}p{line-height:1.6}</style>
<h1>Sidevision 4단계 · 녹화 영상 관측 시험</h1>
<p>YOLO는 실제 젯슨의 TensorRT FP16 엔진으로 실행했습니다. 아래 구간을 열면 영상의 객체 상자와 같은 프레임의 콤마 경로·선행차, 차량 수치를 함께 볼 수 있습니다.</p>
<p>검토 후보는 오탐·누락·끼어들기 정답이 아닙니다. 두 모델의 역할과 관측 범위가 달라 객체 수를 정확도로 비교하지 않습니다. 차량 제어 반영과 학습 모델 변경은 없습니다.</p>
<p>구간 선택: 주행별 감속 최대, 조향 P95 최대, 선행차 확률 변화 최대, 이전 시험의 10번 구간. 전체 구간 대표성을 보장하지 않습니다.</p>
<table><tr><th>구간 · 결과 열기</th><th>선정 근거</th><th>프레임</th><th>동일 프레임 모델</th><th>처리 P95</th><th>검토 후보</th></tr>'''+''.join(lines)+'</table></html>'
    (output/'index.html').write_text(page,encoding='utf-8')
    return aggregate


def refresh(directory):
    """Refresh an already verified report without another inference/encoding run."""
    directory=Path(directory)
    meta=json.loads((directory/'meta.json').read_text(encoding='utf-8'))
    summary=json.loads((directory/'summary.json').read_text(encoding='utf-8'))
    rows=[json.loads(line) for line in (directory/'observations.jsonl').read_text(encoding='utf-8').splitlines()]
    events=candidates(rows,meta['width'],meta['source_fps'])
    meta['candidate_policy']=POLICY
    summary['candidates']=dict(Counter(e['kind'] for e in events))
    (directory/'events.json').write_text(json.dumps(events,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (directory/'meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (directory/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    payload={'meta':meta,'summary':summary,'frames':rows,'events':events,'labels':LABELS}
    template=Path(__file__).with_name('shadow_viewer.html').read_text(encoding='utf-8')
    (directory/'report.html').write_text(template.replace('__PAYLOAD__',json.dumps(payload,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection',type=Path)
    p.add_argument('--runs',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--refresh',type=Path,help='Refresh one completed segment report')
    args=p.parse_args()
    if args.refresh:
        if args.selection or args.runs or args.output:p.error('--refresh cannot be combined with build arguments')
        refresh(args.refresh)
    elif not all((args.selection,args.runs,args.output)):
        p.error('--selection, --runs, --output are required for a new report')
    else:
        build(args.selection,args.runs,args.output)


if __name__ == '__main__': main()
