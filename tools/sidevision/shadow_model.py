"""Single-frame fusion for parallel decision research; no vehicle transport.

The network predicts smooth acceleration residuals instead of independent path
points. NumPy inference uses the CPU, leaving the primary GPU schedule alone.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from .neural_features import TIMES, OBJECTS, OBJECT_FEATURES, CONTEXT_SIZE, MASK_SHAPE

SCHEMA = 'sidevision-shadow-smooth-v1'
# Research parameterization, NOT validated vehicle control limits.
ACCEL_SCALE = np.array([.15] * 4 + [.04] * 4, np.float32)
u = TIMES / TIMES[-1]
BASIS = np.stack([(1-u)**3, 3*u*(1-u)**2, 3*u*u*(1-u), u**3], axis=1).astype(np.float32)
INTEGRAL = np.zeros((33, 33), np.float32)
for i in range(1, 33):
    for j in range(i):
        INTEGRAL[i, j:j+2] += (TIMES[j+1]-TIMES[j])*.5
SHAPES = {'objects': (OBJECTS, OBJECT_FEATURES), 'masks': (2, *MASK_SHAPE),
          'context': (CONTEXT_SIZE,), 'base_plan': (33, 3)}
LAYERS = {'objects': (24, OBJECT_FEATURES), 'road': (32, 2*24*40),
          'context': (48, CONTEXT_SIZE), 'fusion': (64, 104), 'head': (8, 64)}


def validate(values):
    for key, shape in SHAPES.items():
        value = np.asarray(values[key])
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError('invalid_shadow_input_'+key)
    if np.any(values['base_plan'][:, 2] < 0):
        raise ValueError('negative_baseline_speed')


def smooth_plan(base, coefficients):
    """Integrate smooth offsets, preserving the original first path/speed point."""
    c = np.asarray(coefficients, np.float32)
    if c.shape != (8,) or not np.isfinite(c).all() or np.any(np.abs(c) > 1.00001):
        raise ValueError('invalid_shadow_coefficients')
    c = c*ACCEL_SCALE
    dv = INTEGRAL @ (BASIS @ c[:4])
    speed = np.maximum(0, base[:, 2] + dv)
    dx = INTEGRAL @ (speed-base[:, 2])
    dy = INTEGRAL @ (INTEGRAL @ (BASIS @ c[4:]))
    heading = np.arctan2(np.gradient(base[:, 1], TIMES), np.gradient(base[:, 0], TIMES))
    # Longitudinal/lateral offsets follow the original plan tangent.
    x = base[:, 0] + dx*np.cos(heading) - dy*np.sin(heading)
    y = base[:, 1] + dx*np.sin(heading) + dy*np.cos(heading)
    return np.stack([x, y, speed], axis=-1).astype(np.float32)


class ShadowModel:
    def __init__(self, path, expected_sha256):
        path = Path(path)
        if path.stat().st_size > 2*1024**2:
            raise ValueError('shadow_model_too_large')
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        if self.sha256 != expected_sha256:
            raise ValueError('shadow_model_hash_mismatch')
        self.weights = {}
        with np.load(path, allow_pickle=False) as z:
            if str(z['schema']) != SCHEMA:
                raise ValueError('shadow_model_schema_mismatch')
            self.metadata = json.loads(str(z['metadata']))
            if self.metadata.get('vehicle_control_enabled') is not False:
                raise ValueError('shadow_model_not_observation_only')
            for name, shape in LAYERS.items():
                for suffix, wanted in [('weight', shape), ('bias', (shape[0],))]:
                    key = name+'.'+suffix
                    a = np.array(z[key], dtype=np.float32, copy=True)
                    if a.shape != wanted or not np.isfinite(a).all():
                        raise ValueError('invalid_shadow_weight_'+key)
                    self.weights[key] = a

    def predict(self, values):
        validate(values)
        def layer(name, x, relu=True):
            y = x @ self.weights[name+'.weight'].T + self.weights[name+'.bias']
            return np.maximum(y, 0) if relu else y
        features = np.concatenate([
            layer('objects', values['objects']).mean(axis=0),
            layer('road', values['masks'].ravel()),
            layer('context', values['context'])])
        coefficients = np.tanh(layer('head', layer('fusion', features), False))
        return smooth_plan(values['base_plan'], coefficients), coefficients
