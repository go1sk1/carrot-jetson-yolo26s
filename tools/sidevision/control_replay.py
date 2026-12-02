"""Run the pinned native Carrot decision functions on recorded candidate plans.

This is a one-step sensitivity replay, not a closed-loop vehicle simulator.
"""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .control_adapter import adapt, SCHEMA, base_plan
from .core import sha256


def native_functions(directory=None):
    directory = Path(directory) if directory else Path(__file__).parent/'vendor/carrot_control'
    scope = {'np': np, 'DT_MDL': .05, 'MIN_SPEED': 1., 'LONG_SMOOTH_SECONDS': .3,
             'MIN_LAT_CONTROL_SPEED': .3, 'log': SimpleNamespace(ModelDataV2=SimpleNamespace(Action=SimpleNamespace))}
    constants = ast.parse((directory/'constants.py').read_text(encoding='utf-8'))
    keep = [n for n in constants.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    exec(compile(ast.Module(body=keep, type_ignores=[]), 'pinned_constants', 'exec'), scope)
    for filename, names in [('drive_helpers.py', {'smooth_value', 'get_accel_from_plan', 'curv_from_psis', 'get_curvature_from_plan'}),
                            ('modeld.py', {'get_action_from_model'})]:
        tree = ast.parse((directory/filename).read_text(encoding='utf-8'))
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        if {n.name for n in nodes} != names: raise ValueError('Missing pinned native function')
        exec(compile(ast.Module(body=nodes, type_ignores=[]), 'pinned_'+filename, 'exec'), scope)
    return scope


def native_output(model):
    return {'plan': np.array([np.column_stack([model[group][axis]
                for group in ('position', 'velocity', 'acceleration', 'orientation', 'orientationRate')
                for axis in ('x', 'y', 'z')])], dtype=np.float64)}


def run(dataset, training, native_source, output):
    from .runtime import configure_runtime
    configure_runtime()
    from .comma_log import CommaLog
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    dataset, training = Path(dataset), Path(training)
    manifest = json.loads((dataset/'manifest.json').read_text())
    evaluation = json.loads((training/'result.json').read_text())
    if sha256(dataset/'manifest.json') != evaluation['dataset_manifest_sha256']:
        raise ValueError('Candidate dataset changed')
    functions = native_functions(native_source)
    with np.load(training/'validation-predictions.npz', allow_pickle=False) as z:
        predictions, references = z['plan'], z['base']
    kwargs = dict(simulation=True, fingerprint=manifest['perception_fingerprint'],
                  lat_action_t=.25, long_action_t=.5, stopping_speed=.05,
                  get_accel=functions['get_accel_from_plan'], get_curvature=functions['get_curvature_from_plan'])
    counts = Counter(); changes = []; cursor = 0
    with (output/'decisions.jsonl').open('w', encoding='utf-8') as writer:
        for segment in manifest['segments']:
            if segment['split'] != 'val': continue
            source = segment['source']; log = CommaLog(source['rlog'], source['video'])
            with np.load(dataset/segment['file'], allow_pickle=False) as z:
                indices, frames, timestamps = z['indices'], z['frame_ids'], z['timestamps']
            for index, frame, timestamp in zip(indices, frames, timestamps):
                state = log.at(int(index)); model = state['model']; original = native_output(model)
                packet = {'schema': SCHEMA, 'frame_id': int(frame), 'timestamp_ns': int(timestamp),
                          'perception_fingerprint': manifest['perception_fingerprint'],
                          'base_plan': references[cursor].tolist(), 'plan': predictions[cursor].tolist()}
                changed, status = adapt(original, packet, frame_id=int(frame), timestamp_ns=int(timestamp),
                    now_ns=int(timestamp)+50_000_000, v_ego=state['car']['vEgo'], **kwargs)
                native = functions['get_action_from_model']
                previous = SimpleNamespace(**{k: model['action'][k] for k in ('desiredCurvature', 'desiredAcceleration', 'desiredVelocity', 'shouldStop')})
                args = (previous, .25, .5, state['car']['vEgo'], 0., .05)
                baseline = native(original, *args); candidate = native(changed, *args)
                delta = [candidate.desiredCurvature-baseline.desiredCurvature,
                         candidate.desiredAcceleration-baseline.desiredAcceleration]
                counts[status['reason']] += 1
                if status['replay_applied']: changes.append(delta)
                writer.write(json.dumps({'segment': segment['id'], 'index': int(index), 'frame_id': int(frame),
                    **status, 'baseline_plan_action': vars(baseline), 'candidate_plan_action': vars(candidate),
                    'recorded_published_action': model['action']}, allow_nan=False)+'\n')
                cursor += 1
    if cursor != len(predictions): raise ValueError('Candidate count mismatch')
    changes = np.abs(np.asarray(changes))
    result = {'schema': SCHEMA, 'frames': cursor, 'counts': dict(counts), 'vehicle_control_enabled': False,
              'candidate_accuracy_approved': evaluation['validation_passed'],
              'native_commit': '4e9f9869a8d187e4ff371767512745558129d288',
              'native_sources': {p.name: sha256(p) for p in Path(native_source).glob('*.py')},
              'scope': 'Recorded plans through actual native decision functions; single-step sensitivity, fixed example delays, same logged previous action. Not closed-loop or exact reproduction of published action.',
              'example_delays_s': {'lateral': .25, 'longitudinal': .5},
              'changes': {name: {'nonzero_frames': int(np.count_nonzero(changes[:, i] > 1e-8)),
                        'abs_p95': float(np.percentile(changes[:, i], 95)), 'abs_max': float(changes[:, i].max())}
                        for i, name in enumerate(('curvature_per_m', 'acceleration_mps2'))} if len(changes) else {}}
    (output/'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset', 'training', 'native-source', 'output'): parser.add_argument('--'+name, type=Path, required=True)
    a = parser.parse_args(); print(json.dumps(run(a.dataset, a.training, a.native_source, a.output), indent=2))
