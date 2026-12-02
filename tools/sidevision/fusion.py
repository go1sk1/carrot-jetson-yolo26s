"""Stage 5 offline association hypotheses, never a planner or control publisher.

YOLO supplies boxes/classes only. Metric position comes from modelV2; optional
distance/relative velocity come from the explicitly linked comma radarState.
Agreement between these estimates does not establish physical object identity.
"""
import argparse
from collections import Counter
import html
import json
import math
import os
from pathlib import Path

from .comma_log import CommaLog
from .core import iou, sha256
from .fusion_geometry import GEOMETRY_REFERENCE, GeometryLog, interpolate_path, project

POLICY = {
    'schema':'sidevision-fusion-v1', 'yolo_confidence':.35,
    'model_current_lead_probability':.7, 'track_iou':.4,
    'track_ambiguity_margin':.15, 'max_consecutive_gap_s':.075,
    'confirmation_frames':4, 'max_model_distance_m':120,
    'max_lateral_std_m':.8, 'box_horizontal_fraction':.45,
    'box_bottom_fraction':.25, 'min_pixel_tolerance':3,
    'path_corridor_half_width_m':1., 'radar_to_camera_m':1.52,
    'metrics_origin':'comma estimates, never YOLO monocular depth',
    'scope':'offline association hypothesis; no vehicle control or accuracy guarantee',
}
VEHICLES = {2, 3, 5, 7}
REASONS = {
    'missing_model':'동일 프레임 모델 없음', 'invalid_geometry':'카메라 보정·동기 정보 없음',
    'no_current_lead':'콤마 현재 선행차 미확정', 'invalid_lead':'선행차 수치 없음',
    'lead_uncertain':'선행차 위치 불확실성 큼', 'path_unavailable':'해당 거리의 경로 높이 없음',
    'outside_image':'선행차 투영점이 화면 밖', 'no_box_match':'투영점과 맞는 YOLO 상자 없음',
    'ambiguous_boxes':'여러 상자와 겹쳐 연결 보류', 'confirming':'연속 프레임 확인 중',
    'associated':'연결 후보 유지',
}


def number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def first(d, key):
    values = d.get(key, [])
    return values[0] if values and number(values[0]) else None


def family(d):
    return 'vehicle4' if d['class_id'] in (2, 5, 7) else d['class_id']


class ConsecutiveTracker:
    """Mutual unique IoU, with car/bus/truck label changes kept as evidence.

    Does not bridge absent frames or guess through overlap/crossing ambiguity.
    IDs are local observation continuity, not physical identities.
    """
    def __init__(self):
        self.previous, self.last_time, self.next_id = [], None, 1

    def update(self, detections, timestamp):
        previous = self.previous
        if self.last_time is None or not 0 < timestamp-self.last_time <= POLICY['max_consecutive_gap_s']:
            previous = []
        ds = [dict(d) for d in detections]
        candidates = []
        for n, d in enumerate(ds):
            if not self.valid_box(d):
                continue
            for p, old in enumerate(previous):
                score = iou(d['box'], old['box']) if family(d) == family(old) else 0
                if score >= POLICY['track_iou']:
                    candidates.append((score, n, p))
        def unique_best(items):
            ordered = sorted(items, reverse=True)
            if not ordered or (len(ordered)>1 and ordered[0][0]-ordered[1][0]<POLICY['track_ambiguity_margin']):
                return None
            return ordered[0]
        for n, d in enumerate(ds):
            best = unique_best([x for x in candidates if x[1] == n])
            if best and unique_best([x for x in candidates if x[2] == best[2]]) == best:
                d['fusion_track_id'] = previous[best[2]]['fusion_track_id']
            else:
                d['fusion_track_id'], self.next_id = self.next_id, self.next_id+1
        self.previous, self.last_time = [d for d in ds if self.valid_box(d)], timestamp
        return ds

    @staticmethod
    def valid_box(d):
        b = d.get('box', [])
        return (len(b)==4 and all(number(x) for x in b) and b[2]>b[0] and b[3]>b[1]
                and number(d.get('confidence')) and d['confidence'] >= POLICY['yolo_confidence'])


class Associator:
    def __init__(self):
        self.tracker = ConsecutiveTracker()
        self.key, self.streak, self.last_time, self.last_xy = None, 0, None, None

    def frame(self, record, state, geometry, width, height):
        t = record['time']
        detections = self.tracker.update(record['detections'], t)
        result = {'index':record['index'], 'time':t, 'frame_id':state.get('frame_id'),
                  'detections':detections, 'car':state.get('car'), 'geometry':geometry,
                  'reason':'missing_model', 'hypothesis':None, 'metrics':None,
                  'projection':None, 'path_pixels':[], 'alignment':state.get('alignment'),
                  'control_enabled':False}
        def reject(reason):
            result['reason'] = reason
            self.key, self.streak, self.last_time, self.last_xy = None, 0, None, None
            return result
        m = state.get('model')
        if m is None:
            return reject('missing_model')
        if not geometry.get('valid'):
            return reject('invalid_geometry')
        path = m.get('position', {})
        # Draw only the existing model path, at the road surface height.
        for x,y,z in zip(path.get('x', []),path.get('y', []),path.get('z', [])):
            if not all(number(v) for v in (x,y,z)) or x<2 or x>120:
                continue
            p = project([x,y,z+geometry['height_m']], geometry)
            if p and 0<=p[0]<width and 0<=p[1]<height:
                result['path_pixels'].append([round(v,2) for v in p])
        leads = [l for l in m.get('leadsV3', []) if number(l.get('probTime'))
                 and abs(l['probTime']) < 1e-6 and number(l.get('prob'))
                 and l['prob'] >= POLICY['model_current_lead_probability']]
        if len(leads) != 1:
            return reject('no_current_lead')
        lead = leads[0]
        x,y,sx,sy = (first(lead,k) for k in ('x','y','xStd','yStd'))
        if any(v is None for v in (x,y,sx,sy)) or not 2<=x<=120 or sx<0 or sy<0:
            return reject('invalid_lead')
        if sx>max(4.,x*.25) or sy>POLICY['max_lateral_std_m']:
            return reject('lead_uncertain')
        path_point = interpolate_path(path,x)
        if path_point is None:
            return reject('path_unavailable')
        projection = project([x,y,path_point[1]+geometry['height_m']], geometry)
        result['projection'] = projection
        if projection is None or not 0<=projection[0]<width or not 0<=projection[1]<height:
            return reject('outside_image')
        choices = []
        for d in detections:
            if d['class_id'] not in VEHICLES or not ConsecutiveTracker.valid_box(d):
                continue
            x1,y1,x2,y2 = d['box']
            # Clipped boundaries cannot establish the object's contact point.
            if x1<=1 or x2>=width-1 or y2>=height-1:
                continue
            dx,dy = projection[0]-(x1+x2)/2,projection[1]-y2
            if abs(dx)<=max(3,(x2-x1)*.45) and abs(dy)<=max(3,(y2-y1)*.25):
                choices.append(d)
        if not choices:
            return reject('no_box_match')
        if len(choices)>1:
            return reject('ambiguous_boxes')
        d = choices[0]
        key = d['fusion_track_id']
        # Even with the same box, a jump in the model hypothesis revokes continuity.
        continuous = (key==self.key and self.last_time is not None and
                      0<t-self.last_time<=POLICY['max_consecutive_gap_s'] and
                      abs(x-self.last_xy[0])<=max(2., x*.1) and abs(y-self.last_xy[1])<=.75)
        self.streak = self.streak+1 if continuous else 1
        self.key, self.last_time, self.last_xy = key,t,(x,y)
        offset = y-path_point[0]
        result['reason'] = 'associated' if self.streak>=POLICY['confirmation_frames'] else 'confirming'
        result['hypothesis'] = {
            'track_id':key, 'consecutive_frames':self.streak, 'model_probability':lead['prob'],
            'camera_forward_m':x, 'lateral_right_m':y, 'model_x_std_m':sx, 'model_y_std_m':sy,
            'path_offset_m':offset, 'path_relation':'within_reference_corridor' if abs(offset)<=1 else 'outside_reference_corridor',
            'identity_confirmed':False, 'distance_source':'same-frame comma modelV2',
        }
        if result['reason']=='associated':
            result['metrics'], result['metrics_reason'] = linked_metrics(state,x,y)
        return result


def linked_metrics(state, x, y):
    """Only comma primary lead metrics, and only if explicitly linked and consistent."""
    radar, model = state.get('radar') or {}, state.get('model') or {}
    a = state.get('alignment') or {}
    if a.get('radar') != 'same_model' or radar.get('mdMonoTime') != model.get('mono'):
        return None, 'radar_not_same_model'
    rt, mt = a.get('radar_mono_ns'), model.get('mono')
    if not number(rt) or not number(mt) or not 0<=rt-mt<=250_000_000:
        return None, 'radar_timestamp_invalid'
    l = radar.get('leadOne') or {}
    if not l.get('status') or not all(number(l.get(k)) for k in ('dRel','yRel','vRel')) or l['dRel']<=0:
        return None, 'primary_radar_lead_invalid'
    if abs(l['dRel']+POLICY['radar_to_camera_m']-x)>max(2.,x*.1) or abs(-l['yRel']-y)>.75:
        return None, 'radar_model_position_disagreement'
    closing = -l['vRel']
    return {'distance_m':l['dRel'], 'relative_velocity_mps':l['vRel'],
            'gap_over_closing_speed_s':l['dRel']/closing if closing>.5 else None,
            'origin':'comma radarState.leadOne (may be vision-only)',
            'radar_sensor_contributed':bool(l.get('radar')),
            'source_mono_ns':rt, 'distance_reference':'comma radar/bumper reference, not camera origin',
            'is_independent_yolo_measurement':False}, None


def episodes(frames):
    result, current = [], None
    for f in frames+[None]:
        key = f['hypothesis']['track_id'] if f and f['reason']=='associated' else None
        if current and (key!=current['track_id'] or f['time']-current['end']>POLICY['max_consecutive_gap_s']):
            result.append(current)
            current = None
        if key is not None:
            if current is None:
                current = {'track_id':key,'start':f['time'],'end':f['time'],'frames':0,'metrics_frames':0}
            current['end'] = f['time']
            current['frames'] += 1
            current['metrics_frames'] += int(f['metrics'] is not None)
    return result


def build_segment(source, output):
    source,output = Path(source),Path(output)
    meta = json.loads((source/'meta.json').read_text(encoding='utf-8'))
    if meta.get('control_enabled') is not False or meta.get('review_schema')!='sidevision-shadow-review-v1':
        raise ValueError('Expected completed stage-4 observation input')
    rlog = Path(meta['rlog_path'])
    if sha256(rlog)!=meta['rlog_sha256'] or sha256(meta['source_path'])!=meta['inputs'][0]['sha256']:
        raise ValueError('Original input digest mismatch')
    obs_path = source/'observations.jsonl'
    observations = [json.loads(s) for s in obs_path.read_text(encoding='utf-8').splitlines()]
    log,geometries,assoc = CommaLog(rlog,meta['source_path']),GeometryLog(rlog),Associator()
    frames = []
    for n,record in enumerate(observations):
        if record['index']!=n or abs(record['time']-n/meta['source_fps'])>.001:
            raise ValueError('Input is not a complete CFR frame sequence')
        state = log.at(n)
        if state.get('frame_id')!=record['comma'].get('frame_id'):
            raise ValueError('Rlog mapping disagrees with stage-4 record')
        geometry = geometries.at(state.get('frame_id'),state.get('timestamp'),meta['width'],meta['height'])
        frames.append(assoc.frame(record,state,geometry,meta['width'],meta['height']))
    if not frames:
        raise ValueError('Empty observation stream')
    es = episodes(frames)
    summary = {'id':meta['id'],'frames':len(frames),'duration_s':len(frames)/meta['source_fps'],
        'reasons':dict(Counter(f['reason'] for f in frames)),
        'geometry_rejections':dict(Counter(f['geometry']['reason'] for f in frames if not f['geometry']['valid'])),
        'associated_frames':sum(f['reason']=='associated' for f in frames),
        'metric_frames':sum(f['metrics'] is not None for f in frames), 'episodes':len(es),
        'metric_rejections':dict(Counter(f.get('metrics_reason') for f in frames if f['reason']=='associated' and not f['metrics'])),
        'accuracy_measured':False,'driving_improvement_measured':False,'control_enabled':False}
    output.mkdir(parents=True,exist_ok=False)
    provenance = {k:meta[k] for k in ('id','width','height','source_fps','model_sha256','rlog_sha256','inputs')}
    provenance.update({'observation_sha256':sha256(obs_path),'preview_sha256':sha256(source/'preview.mp4'),
                       'geometry_reference':GEOMETRY_REFERENCE, 'policy':POLICY,
                       'preview':os.path.relpath(source/'preview.mp4',output).replace(os.sep,'/')})
    for filename,value in [('meta.json',provenance),('summary.json',summary),('episodes.json',es)]:
        (output/filename).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (output/'fusion.jsonl').write_text(''.join(json.dumps(f,ensure_ascii=False,allow_nan=False)+'\n' for f in frames),encoding='utf-8')
    payload={'meta':provenance,'frames':frames,'summary':summary,'episodes':es,'reasons':REASONS}
    template=Path(__file__).with_name('fusion_viewer.html').read_text(encoding='utf-8')
    (output/'report.html').write_text(template.replace('__PAYLOAD__',json.dumps(payload,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')),encoding='utf-8')
    return summary


def build(source, output):
    source,output = Path(source),Path(output)
    if output.exists():
        raise FileExistsError('Use a new output directory; prior evidence is immutable')
    segments=json.loads((source/'summary.json').read_text(encoding='utf-8'))['segments']
    output.mkdir(parents=True)
    summaries=[]
    for s in segments:
        summary=build_segment(source/s['id'],output/s['id'])
        summaries.append(summary)
        print(json.dumps(summary,ensure_ascii=False),flush=True)
    aggregate={'segments':summaries,'total_frames':sum(x['frames'] for x in summaries),
        'associated_frames':sum(x['associated_frames'] for x in summaries),
        'metric_frames':sum(x['metric_frames'] for x in summaries),
        'control_enabled':False,'accuracy_measured':False,'driving_improvement_measured':False}
    (output/'summary.json').write_text(json.dumps(aggregate,indent=2,ensure_ascii=False),encoding='utf-8')
    rows=''.join(f'<tr><td><a href="{html.escape(s["id"])}/report.html">{html.escape(s["id"])}</a></td>'
                 f'<td>{s["frames"]}</td><td>{s["associated_frames"]}</td><td>{s["metric_frames"]}</td></tr>' for s in summaries)
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>Sidevision 5단계 시험</title>
<style>body{font:16px system-ui;background:#101827;color:#e2e8f0;max-width:1100px;margin:32px auto;padding:20px;line-height:1.7}a{color:#7dd3fc}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:12px;border-bottom:1px solid #394760}</style>
<h1>Sidevision 5단계 · 객체와 주행정보 연결 시험</h1>
<p>4단계에서 젯슨으로 추론한 8개 녹화 구간을 재사용했습니다. YOLO 상자와 같은 프레임의 콤마 선행차를 카메라 보정값으로 연결해 봅니다. 녹색 경로는 콤마가 추정한 경로입니다.</p>
<p><b>연결 후보 수는 정답 수나 정확도가 아닙니다.</b> 모호한 상자, 불완전한 동기 정보, 경로 높이 범위 밖, 영상 경계에 잘린 차량은 연결을 보류합니다. 거리·상대속도는 콤마 추정값이며 YOLO의 독립 측정이 아닙니다. 차량 제어에는 적용하지 않았습니다.</p>
<table><tr><th>구간 열기</th><th>검사 프레임</th><th>연속 연결 후보</th><th>콤마 거리·속도 연결</th></tr>'''+rows+'</table></html>'
    (output/'index.html').write_text(page,encoding='utf-8')
    return aggregate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shadow-review',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    build(a.shadow_review,a.output)


if __name__=='__main__':
    main()
