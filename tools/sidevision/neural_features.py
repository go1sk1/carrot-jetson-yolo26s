"""Versioned, causal features and local candidate plans. No vehicle transport.

Objects stay in image coordinates. YOLO boxes are not metric depth. Road masks
are segmentation estimates, not a collision-free-space or lane assignment.
"""
from collections import deque
import hashlib
import json
import numpy as np
import cv2

SCHEMA = 'sidevision-neural-v1'
HISTORY = 4
OBJECTS = 16
CLASSES = (0, 1, 2, 3, 5, 7)
OBJECT_FEATURES = 5 + len(CLASSES)
MASK_SHAPE = (24, 40)
TIMES = np.array([10 * (i / 32) ** 2 for i in range(33)], np.float32)
PLAN_SCALE = np.array([100., 10., 40.], np.float32)
RESIDUAL_SCALE = np.array([10., 3., 5.], np.float32)
CONTEXT_SIZE = 33 * 3 + 12
INPUT_SHAPES = {'objects': (HISTORY, OBJECTS, OBJECT_FEATURES),
                'masks': (HISTORY, 2, *MASK_SHAPE), 'context': (HISTORY, CONTEXT_SIZE),
                'base_plan': (33, 3)}


def fingerprint(provenance):
    return hashlib.sha256(json.dumps(provenance, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def interpolate(series, key):
    t = np.asarray(series.get('t', []), np.float64)
    v = np.asarray(series.get(key, []), np.float64)
    if t.shape != v.shape or len(t) < 2 or not np.isfinite(t).all() or not np.isfinite(v).all():
        raise ValueError('missing_or_nonfinite_model_plan')
    if np.any(np.diff(t) <= 0) or t[0] > TIMES[0] or t[-1] < TIMES[-1]:
        raise ValueError('incomplete_model_horizon')
    return np.interp(TIMES, t, v).astype(np.float32)


def baseline(model):
    velocities = np.stack([interpolate(model['velocity'], k) for k in ('x', 'y', 'z')], axis=-1)
    return np.stack([interpolate(model['position'], 'x'), interpolate(model['position'], 'y'),
                     np.linalg.norm(velocities, axis=-1)], axis=-1)


def frame_features(state, detections, masks, geometry, width, height):
    """Only same-frame model/perception and preceding ego state are inputs."""
    if state.get('alignment', {}).get('model') != 'same_frame' or state.get('car') is None:
        raise ValueError('missing_synchronized_model_or_car')
    if not geometry.get('valid') or geometry.get('width') != width or geometry.get('height') != height:
        raise ValueError('missing_camera_calibration')
    delay = state['alignment'].get('model_publish_delay_ms')
    age = state['alignment'].get('car_age_ms')
    if delay is None or not np.isfinite(delay) or not 0 <= delay <= 250 or age is None or not 0 <= age <= 100:
        raise ValueError('stale_or_future_context')
    if np.shape(masks) != (2, height, width) or not np.isfinite(masks).all():
        raise ValueError('invalid_masks')
    objects = np.zeros((OBJECTS, OBJECT_FEATURES), np.float32)
    ordered = sorted(detections, key=lambda x: -float(x.get('confidence', 0)))
    used = 0
    for d in ordered:
        if d.get('class_id') not in CLASSES:
            continue
        b = np.asarray(d.get('box', []), np.float64)
        score = float(d.get('confidence', 0))
        if b.shape != (4,) or not np.isfinite(b).all() or not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('invalid_detection')
        x1, y1, x2, y2 = np.clip(b, [0, 0, 0, 0], [width, height, width, height])
        if x2 <= x1 or y2 <= y1 or score < .25:
            continue
        objects[used, :5] = [(x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height, score]
        objects[used, 5 + CLASSES.index(d['class_id'])] = 1
        used += 1
        if used == OBJECTS:
            break
    road = np.stack([cv2.resize(m.astype(np.float32), MASK_SHAPE[::-1], interpolation=cv2.INTER_AREA) for m in masks])
    plan = baseline(state['model'])
    car = state['car']
    rpy = geometry['rpy']
    extra = [car['vEgo']/40, car['aEgo']/5, car['steeringAngleDeg']/360,
             float(car['brakePressed']), float(car['gasPressed']), float(car['leftBlinker']),
             float(car['rightBlinker']), *rpy, geometry['height_m']/2, used/OBJECTS]
    context = np.r_[((plan / PLAN_SCALE).ravel()), extra].astype(np.float32)
    if not np.isfinite(context).all() or context.shape != (CONTEXT_SIZE,):
        raise ValueError('invalid_context')
    return {'objects': objects, 'masks': road, 'context': context, 'base_plan': plan}


class CausalHistory:
    def __init__(self):
        self.items = deque(maxlen=HISTORY)
        self.last = None

    def reset(self):
        self.items.clear()
        self.last = None

    def push(self, frame_id, timestamp_ns, features):
        if self.last and (frame_id <= self.last[0] or not .075 <= (timestamp_ns-self.last[1])/1e9 <= .125):
            self.reset()
        self.last = (frame_id, timestamp_ns)
        self.items.append(features)
        if len(self.items) < HISTORY:
            return None
        result = {k: np.stack([v[k] for v in self.items]) for k in ('objects', 'masks', 'context')}
        result['base_plan'] = features['base_plan'].copy()
        validate_inputs(result)
        return result


def validate_inputs(values):
    if set(values) != set(INPUT_SHAPES):
        raise ValueError('input_schema_mismatch')
    for key, shape in INPUT_SHAPES.items():
        value = np.asarray(values[key])
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError('invalid_input_' + key)


def candidate_plan(base, delta, frame_id, timestamp_ns, now_ns, expected_fingerprint, observed_fingerprint):
    """A review payload, deliberately NOT modelV2/action or a control command."""
    result = {'schema': SCHEMA, 'frame_id': frame_id, 'timestamp_ns': timestamp_ns,
              'control_enabled': False, 'candidate_available': False}
    if expected_fingerprint != observed_fingerprint:
        return {**result, 'reason': 'perception_version_changed'}
    if not 0 <= now_ns-timestamp_ns <= 200_000_000:
        return {**result, 'reason': 'stale_or_future_frame'}
    base, delta = np.asarray(base), np.asarray(delta)
    if base.shape != (33, 3) or delta.shape != (33, 3) or not np.isfinite(base).all() or not np.isfinite(delta).all():
        return {**result, 'reason': 'invalid_plan'}
    if np.any(np.abs(delta) > RESIDUAL_SCALE + 1e-4):
        return {**result, 'reason': 'residual_out_of_range'}
    plan = base + delta
    # Negative scalar speed is invalid; do not silently clamp into a valid plan.
    if np.any(plan[:, 2] < 0) or np.any(plan[:, 2] > 60):
        return {**result, 'reason': 'speed_out_of_range'}
    accel = np.gradient(plan[:, 2], TIMES)
    # Geometric curvature, not a K5 steering angle. No vehicle steering ratio assumed.
    dx, dy = np.gradient(plan[:, 0], TIMES), np.gradient(plan[:, 1], TIMES)
    ddx, ddy = np.gradient(dx, TIMES), np.gradient(dy, TIMES)
    curvature = (dx*ddy-dy*ddx) / np.maximum((dx*dx+dy*dy)**1.5, 1.)
    result.update(candidate_available=True, reason='research_candidate_only', time_s=TIMES.tolist(),
                  position_x_m=plan[:, 0].tolist(), position_y_right_m=plan[:, 1].tolist(),
                  speed_mps=plan[:, 2].tolist(), acceleration_mps2=accel.tolist(),
                  geometric_curvature_right_per_m=curvature.tolist(),
                  physical_review_required=True)
    return result
