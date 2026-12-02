"""TensorRT fusion replay and pure shadow adapter. No CAN/modelV2 publisher."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from .core import sha256, timing_summary
from .neural_features import (SCHEMA, INPUT_SHAPES, CausalHistory, frame_features,
                              validate_inputs, candidate_plan)


class ShadowAdapter:
    """Boundary for a future Jetlink hook. Missing/stale inputs return no candidate.

    Caller supplies already decoded same-frame YOLO26s/YOLOP/comma observations.
    This object cannot publish modelV2 or modify the supplied comma model.
    """
    def __init__(self, infer, perception_fingerprint):
        self.infer = infer
        self.fingerprint = perception_fingerprint
        self.history = CausalHistory()
        self.route = None

    def observe(self, *, route, frame_id, timestamp_ns, now_ns, state, detections, masks,
                geometry, width, height, perception_fingerprint, yolo_frame_id, road_frame_id):
        failure = {'schema': SCHEMA, 'frame_id': frame_id, 'control_enabled': False, 'candidate_available': False}
        if route != self.route:
            self.history.reset()
            self.route = route
        if (frame_id != state.get('frame_id') or frame_id != yolo_frame_id or frame_id != road_frame_id
                or timestamp_ns != state.get('timestamp')):
            self.history.reset()
            return {**failure, 'reason': 'frame_identity_mismatch'}
        if perception_fingerprint != self.fingerprint or not 0 <= now_ns-timestamp_ns <= 200_000_000:
            self.history.reset()
            return {**failure, 'reason': 'stale_frame_or_changed_perception'}
        try:
            features = frame_features(state, detections, masks, geometry, width, height)
            inputs = self.history.push(frame_id, timestamp_ns, features)
            if inputs is None:
                return {**failure, 'reason': 'history_warming'}
            begin = time.monotonic_ns()
            delta = self.infer(inputs)
            completed_ns = now_ns + time.monotonic_ns()-begin
            return candidate_plan(inputs['base_plan'], delta, frame_id, timestamp_ns, completed_ns,
                                  self.fingerprint, perception_fingerprint)
        except (ValueError, RuntimeError, KeyError, TypeError, OverflowError) as exc:
            self.history.reset()
            return {**failure, 'reason': 'fusion_unavailable', 'detail': str(exc)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine', type=Path, required=True)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seconds', type=float, default=0)
    p.add_argument('--rate', type=float, default=0)
    p.add_argument('--ready', type=Path)
    p.add_argument('--start', type=Path)
    a = p.parse_args()
    if a.seconds < 0 or a.rate < 0:
        p.error('Invalid duration/rate')
    from .trt_backend import TrtEngine
    from .native_trt import wait_start, pace
    manifest = json.loads(a.manifest.read_text())
    if manifest['schema'] != SCHEMA or manifest['control_enabled'] is not False:
        raise ValueError('Invalid experiment manifest')
    with np.load(a.inputs, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    n = len(arrays['base_plan'])
    for i in range(n):
        validate_inputs({k: arrays[k][i] for k in INPUT_SHAPES})
    has_reference = 'plan' in arrays and 'delta' in arrays
    if has_reference and sha256(a.inputs) != manifest['reference_sha256']:
        raise ValueError('Reference integrity failed')
    a.output.mkdir(parents=True, exist_ok=False)
    engine = TrtEngine(str(a.engine))
    records, errors = [], []
    try:
        if set(engine.inputs) != set(INPUT_SHAPES) or set(engine.outputs) != {'plan', 'delta'}:
            raise ValueError('Unexpected engine interface')
        def infer(i):
            values = {k: arrays[k][i:i+1].astype(engine.inputs[k].dtype, copy=False) for k in INPUT_SHAPES}
            engine.load_inputs(values)
            return engine.run()
        infer(0)
        engine.warm()
        for _ in range(20):
            infer(0)
        if has_reference:
            for i in range(n):
                outputs = infer(i)
                error = {k: float(np.max(np.abs(outputs[k][0]-arrays[k][i]))) for k in ('plan', 'delta')}
                if not all(np.isfinite(v) for v in error.values()) or error['plan'] > .08 or error['delta'] > .02:
                    raise ValueError('TensorRT conversion differs: ' + str(error))
                errors.append(error)
        start = wait_start(a)
        index = 0
        with (a.output/'candidates.jsonl').open('w') as out:
            while (time.monotonic()-start < a.seconds) if a.seconds else (index < n):
                if a.rate:
                    pace(start, index, a.rate)
                i = index % n
                begin = time.perf_counter()
                result = infer(i)
                elapsed = (time.perf_counter()-begin)*1000
                timestamp = int(arrays['timestamps'][i]) if 'timestamps' in arrays else i*100_000_000
                frame_id = int(arrays['frame_ids'][i]) if 'frame_ids' in arrays else i
                payload = candidate_plan(arrays['base_plan'][i], result['delta'][0], frame_id, timestamp,
                    timestamp+int(elapsed*1e6), manifest['perception_fingerprint'], manifest['perception_fingerprint'])
                payload.update(processing_ms=elapsed, input_mode='recorded_feature_replay', input_index=i)
                out.write(json.dumps(payload, allow_nan=False)+'\n')
                records.append(elapsed)
                index += 1
        summary = {'schema': SCHEMA, 'control_enabled': False, 'frames': len(records),
                   'processing': timing_summary(records), 'engine_sha256': sha256(a.engine),
                   'input_sha256': sha256(a.inputs), 'perception_fingerprint': manifest['perception_fingerprint'],
                   'conversion_cases': len(errors), 'conversion_max_error': {k: max(x[k] for x in errors) for k in ('plan', 'delta')} if errors else None,
                   'timing_scope': 'cached feature H2D + engine + D2H; excludes video, perception and feature preparation',
                   'sensor_to_control_latency_measured': False}
        (a.output/'summary.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary), flush=True)
    finally:
        engine.close()


if __name__ == '__main__':
    main()
