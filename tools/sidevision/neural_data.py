"""Build causal input windows and separately stored future-motion targets.

Targets are recorded livePose estimates, not independent expert labels. They
can contain openpilot's behavior and pose errors. Never input future samples.
"""
import bisect
from collections import Counter
import json
from pathlib import Path
import numpy as np
from .comma_log import CommaLog
from .core import sha256
from .fusion_geometry import rotation
from .neural_features import (SCHEMA, TIMES, INPUT_SHAPES, CausalHistory, frame_features, fingerprint)
from .road import unpack


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


class MotionTargets:
    """Integrate device velocity in NED, then express in initial calibration axes."""
    def __init__(self, poses):
        self.times = np.array([x[0] for x in poses], np.int64)
        self.poses = [x[1] for x in poses]
        self.valid, self.rotations, self.velocities = [], [], []
        for _, d in poses:
            orient, vel = d['orientationNED'], d['velocityDevice']
            values = [orient[k] for k in ('x', 'y', 'z')] + [vel[k] for k in ('x', 'y', 'z')]
            good = (d['inputsOK'] and d['sensorsOK'] and d['posenetOK'] and orient['valid'] and vel['valid']
                    and np.isfinite(values).all()
                    and all(np.isfinite(orient[k]) and 0 <= orient[k] <= .3 for k in ('xStd', 'yStd', 'zStd'))
                    and all(np.isfinite(vel[k]) and 0 <= vel[k] <= 1. for k in ('xStd', 'yStd', 'zStd')))
            rot = rotation(values[:3]) if good else np.eye(3)
            self.valid.append(good)
            self.rotations.append(rot)
            self.velocities.append(rot @ np.array(values[3:]) if good else np.zeros(3))
        self.velocities = np.asarray(self.velocities)

    def at(self, timestamp_ns, rpy):
        start = bisect.bisect_right(self.times, timestamp_ns)-1
        end = bisect.bisect_left(self.times, timestamp_ns+int(TIMES[-1]*1e9))
        if start < 0 or end >= len(self.times):
            raise ValueError('future_target_unavailable')
        stamps = self.times[start:end+1]
        if timestamp_ns-stamps[0] > 100_000_000 or np.any(np.diff(stamps) <= 0) or np.any(np.diff(stamps) > 100_000_000):
            raise ValueError('pose_timestamp_gap')
        if not all(self.valid[start:end+1]):
            raise ValueError('pose_quality_rejected')
        # Uniform 50 ms integration, with exact start/horizon; no cross-segment fill.
        grid = np.linspace(0, float(TIMES[-1]), 201)
        relative = (stamps-timestamp_ns)/1e9
        vel = np.stack([np.interp(grid, relative, self.velocities[start:end+1, k]) for k in range(3)], axis=1)
        displacement = np.vstack([np.zeros(3), np.cumsum((vel[:-1]+vel[1:])*.5*np.diff(grid)[:, None], axis=0)])
        ned_from_calib = self.rotations[start] @ rotation(rpy)
        local = displacement @ ned_from_calib
        speed = np.linalg.norm(vel, axis=1)
        target = np.stack([np.interp(TIMES, grid, local[:, 0]), np.interp(TIMES, grid, local[:, 1]),
                           np.interp(TIMES, grid, speed)], axis=1).astype(np.float32)
        if not np.isfinite(target).all() or np.any(target[:, 2] > 60):
            raise ValueError('invalid_motion_target')
        return target


def build(config, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError('새 통합 자료 폴더를 지정하세요.')
    segments = json.loads(Path(config['selection']).read_text(encoding='utf-8'))['segments']
    routes = {s['route'] for s in segments}
    train_routes, val_routes = set(config['train_routes']), set(config['validation_routes'])
    if not train_routes or not val_routes or train_routes & val_routes or train_routes | val_routes != routes:
        raise ValueError('주행 단위로 서로 다른 학습·검증 분리를 지정하세요.')
    output.mkdir(parents=True)
    manifest = {'schema': SCHEMA, 'state': 'building', 'segments': [], 'train_routes': sorted(train_routes),
                'validation_routes': sorted(val_routes), 'control_enabled': False,
                'target_origin': 'future recorded livePose estimates; not expert driving ground truth',
                'independent_final_test': False, 'input_hz': 10, 'history_frames': 4}
    write_json(output/'manifest.json', manifest)
    provenance = None
    for source in segments:
        sid = source['id']
        if any(c in sid for c in ('/', '\\', ':')) or sid in ('.', '..'):
            raise ValueError('Invalid segment identifier')
        for kind in ('video', 'rlog'):
            if sha256(source[kind]) != source[kind+'_sha256']:
                raise ValueError('Original input hash changed: ' + kind)
        fusion_dir = Path(config['fusion_root'])/sid
        shadow_meta = json.loads((Path(config['shadow_root'])/sid/'meta.json').read_text(encoding='utf-8'))
        road_dir = Path(config['road_root'])/'runs'/sid/'yolop'
        road_meta = json.loads((road_dir/'meta.json').read_text())
        road_summary = json.loads((road_dir/'summary.json').read_text())
        rows = [json.loads(line) for line in (fusion_dir/'fusion.jsonl').read_text(encoding='utf-8').splitlines()]
        if (road_meta['model'] != 'yolop' or road_meta['fps'] != 20 or shadow_meta['source_fps'] != 20
                or road_meta['source_sha256'] != source['video_sha256']
                or shadow_meta['inputs'][0]['sha256'] != source['video_sha256']
                or shadow_meta['rlog_sha256'] != source['rlog_sha256']
                or road_summary['frames'] != len(rows)):
            raise ValueError('Perception/video identity mismatch')
        with np.load(road_dir/'masks.npz', allow_pickle=False) as masks:
            packed = masks['masks']
            width, height = int(masks['width']), int(masks['height'])
        if packed.shape != (len(rows), 2, (width*height+7)//8):
            raise ValueError('Mask/frame count mismatch')
        log = CommaLog(source['rlog'], source['video'], include_training=True)
        targets = MotionTargets(log.poses)
        history = CausalHistory()
        data = {k: [] for k in ('objects', 'masks', 'context', 'base_plan', 'targets', 'frame_ids', 'timestamps', 'indices')}
        rejected = Counter()
        segment_provenance = None
        for index in range(0, len(rows), 2):
            row = rows[index]
            if row['index'] != index or abs(row['time']-index/20) > .001:
                raise ValueError('Frame sequence mismatch')
            state = log.at(index)
            geometry = row['geometry']
            try:
                current_provenance = {'schema': SCHEMA, 'yolo26s_engine': shadow_meta['model_sha256'],
                    'yolop_engine': road_meta['engine_sha256'], 'rules': shadow_meta['recognition_profile']['rules'],
                    'comma_commit': geometry.get('source_commit'), 'video_size': [width, height],
                    'mask_features': [24, 40], 'history_hz': 10}
                if geometry.get('valid'):
                    if segment_provenance and segment_provenance != current_provenance:
                        raise RuntimeError('Source model/calibration version changed')
                    segment_provenance = current_provenance
                feature = frame_features(state, row['detections'], unpack(packed[index], width, height)[0],
                                         geometry, width, height)
                if row['frame_id'] != state['frame_id']:
                    raise RuntimeError('Perception/model frame mismatch')
                sample = history.push(state['frame_id'], state['timestamp'], feature)
            except ValueError as exc:
                rejected[str(exc)] += 1
                history.reset()
                continue
            if sample is None:
                rejected['history_warming'] += 1
                continue
            try:
                target = targets.at(state['timestamp'], geometry['rpy'])
            except ValueError as exc:
                rejected[str(exc)] += 1
                continue
            for k, value in sample.items():
                data[k].append(value)
            data['targets'].append(target)
            data['frame_ids'].append(state['frame_id'])
            data['timestamps'].append(state['timestamp'])
            data['indices'].append(index)
        if not data['indices']:
            raise ValueError('No valid neural samples: ' + sid + ' ' + str(rejected))
        if provenance is not None and provenance != segment_provenance:
            raise ValueError('Segments have different perception versions')
        provenance = segment_provenance
        arrays = {k: np.asarray(v, dtype=np.int64 if k in ('indices', 'frame_ids', 'timestamps') else np.float32)
                  for k, v in data.items()}
        np.savez_compressed(output/(sid+'.npz'), **arrays)
        record = {'id': sid, 'route': source['route'], 'split': 'train' if source['route'] in train_routes else 'val',
                  'file': sid+'.npz', 'sha256': sha256(output/(sid+'.npz')), 'samples': len(data['indices']),
                  'source': source, 'rejected': dict(rejected), 'input_evidence': {
                      'fusion_sha256': sha256(fusion_dir/'fusion.jsonl'), 'masks_sha256': sha256(road_dir/'masks.npz')}}
        manifest['segments'].append(record)
        write_json(output/'manifest.json', manifest)
        print(json.dumps({'segment': sid, 'samples': record['samples'], 'rejected': dict(rejected)}), flush=True)
    manifest.update(state='complete', provenance=provenance, perception_fingerprint=fingerprint(provenance))
    write_json(output/'manifest.json', manifest)
    return manifest


def load_dataset(root):
    root = Path(root)
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if manifest['schema'] != SCHEMA or manifest['state'] != 'complete':
        raise ValueError('Incomplete neural dataset')
    if fingerprint(manifest['provenance']) != manifest['perception_fingerprint']:
        raise ValueError('Perception identity changed')
    train_routes, val_routes = set(manifest['train_routes']), set(manifest['validation_routes'])
    if not train_routes or not val_routes or train_routes & val_routes:
        raise ValueError('Route leakage')
    result = {'train': [], 'val': []}
    all_hashes = {'train': set(), 'val': set()}
    for entry in manifest['segments']:
        path = (root/entry['file']).resolve()
        if path.parent != root.resolve() or sha256(path) != entry['sha256']:
            raise ValueError('Dataset file integrity failed')
        split = entry['split']
        if split not in result or entry['route'] not in (train_routes if split == 'train' else val_routes):
            raise ValueError('Segment split mismatch')
        with np.load(path, allow_pickle=False) as data:
            item = {k: data[k] for k in data.files}
        if len(item['targets']) != entry['samples'] or any(not np.isfinite(v).all() for v in item.values()):
            raise ValueError('Invalid dataset arrays')
        n=entry['samples']
        for key,shape in {**INPUT_SHAPES,'targets':(33,3),'frame_ids':(),'timestamps':(),'indices':()}.items():
            if item[key].shape != (n,*shape):
                raise ValueError('Dataset shape mismatch: '+key)
        if (np.any(np.diff(item['indices'])<=0) or np.any(np.diff(item['timestamps'])<=0)
                or np.any(np.diff(item['frame_ids'])<=0)):
            raise ValueError('Noncausal dataset sequence')
        item['segment'] = entry
        result[split].append(item)
        all_hashes[split].add(entry['source']['video_sha256'])
    if all_hashes['train'] & all_hashes['val'] or not all(result.values()):
        raise ValueError('Source overlap or empty split')
    return manifest, result
