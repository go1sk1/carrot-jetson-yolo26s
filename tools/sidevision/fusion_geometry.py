"""Recorded road-camera geometry. No device, network or control side effects."""
import bisect
import contextlib
import math
from pathlib import Path

import numpy as np

from .comma_log import messages, schema

# Verified against the recording's own source revision, not today's branch.
GEOMETRY_COMMIT = '47b1d349ca0bb26cfe99b3908d83108c0d200ad3'
GEOMETRY_REFERENCE = 'https://github.com/ajouatom/openpilot/blob/' + GEOMETRY_COMMIT
SENSOR_SIZE = (1928, 1208)
FOCAL_LENGTH = 2648.0


def rotation(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp, cp*sr, cp*cr]])


def project(point, geometry):
    """Calibration coordinates: x forward, y right, z down; no UI crop/zoom."""
    if len(point) != 3 or not all(math.isfinite(x) for x in point):
        return None
    forward, right, down = rotation(geometry['rpy']) @ np.asarray(point)
    if forward <= .1:
        return None
    w, h = geometry['width'], geometry['height']
    return [float((FOCAL_LENGTH*right/forward + SENSOR_SIZE[0]/2)*w/SENSOR_SIZE[0]),
            float((FOCAL_LENGTH*down/forward + SENSOR_SIZE[1]/2)*h/SENSOR_SIZE[1])]


def interpolate_path(path, distance):
    """No extrapolation, non-monotonic trajectory repair, or flat-road fallback."""
    xs, ys, zs = (path.get(k, []) for k in ('x', 'y', 'z'))
    if len(xs) < 2 or not len(xs) == len(ys) == len(zs):
        return None
    if not all(math.isfinite(v) for values in (xs, ys, zs) for v in values):
        return None
    if any(b <= a for a, b in zip(xs, xs[1:])) or not xs[0] <= distance <= xs[-1]:
        return None
    return [float(np.interp(distance, xs, ys)), float(np.interp(distance, xs, zs))]


class GeometryLog:
    """Only preceding valid calibration; require exact road-camera frame identity."""
    def __init__(self, path):
        import capnp
        import zstandard
        self.calibrations, self.cameras = [], {}
        self.device_type, self.commit = None, None
        with contextlib.ExitStack() as stack:
            src = stack.enter_context(Path(path).open('rb'))
            if str(path).endswith('.zst'):
                src = stack.enter_context(zstandard.ZstdDecompressor().stream_reader(src))
            elif str(path).endswith('.bz2'):
                import bz2
                src = stack.enter_context(bz2.BZ2File(src))
            for raw in messages(src):
                with schema().Event.from_bytes(raw) as msg:
                    try:
                        kind = msg.which()
                    except capnp.KjException:
                        continue
                    if kind == 'initData':
                        self.commit = str(msg.initData.gitCommit)
                        self.device_type = str(msg.initData.deviceType)
                    elif kind == 'liveCalibration':
                        d = msg.liveCalibration
                        # Keep invalid samples too: a newer invalid status must
                        # revoke the preceding valid calibration immediately.
                        self.calibrations.append((int(msg.logMonoTime), {
                            'valid':bool(msg.valid), 'status':str(d.calStatus),
                            'rpy':list(d.rpyCalib), 'height_values':list(d.height)}))
                    elif kind == 'roadCameraState':
                        d = msg.roadCameraState
                        self.cameras[int(d.frameId)] = {
                            'valid':bool(msg.valid), 'sensor':str(d.sensor),
                            'timestamp':int(d.timestampEof)}
        self.calibrations.sort(key=lambda x:x[0])
        self.times = [x[0] for x in self.calibrations]

    def at(self, frame_id, timestamp, width, height):
        fail = lambda reason: {'valid':False, 'reason':reason}
        if self.commit != GEOMETRY_COMMIT:
            return fail('unverified_recording_revision')
        if self.device_type not in ('tici', 'tizi') or (width, height) != (526, 330):
            return fail('unsupported_camera_geometry')
        camera = self.cameras.get(frame_id)
        if not camera or not camera['valid'] or camera['sensor'] not in ('ar0231', 'ox03c10'):
            return fail('missing_or_unsupported_road_camera')
        if timestamp is None or abs(camera['timestamp']-timestamp) > 1_000_000:
            return fail('camera_timestamp_mismatch')
        i = bisect.bisect_right(self.times, timestamp)-1
        if i < 0 or timestamp-self.times[i] > 1_000_000_000:
            return fail('missing_or_stale_calibration')
        d = self.calibrations[i][1]
        heights, rpy = d['height_values'], d['rpy']
        if not d['valid'] or d['status'] != 'calibrated':
            return fail('calibration_not_valid')
        if len(rpy) != 3 or not all(math.isfinite(v) and abs(v) < .3 for v in rpy):
            return fail('invalid_calibration_rotation')
        if len(heights) != 1 or not math.isfinite(heights[0]) or not .5 <= heights[0] <= 2.5:
            return fail('invalid_camera_height')
        return {'valid':True, 'rpy':rpy, 'height_m':heights[0],
                'calibration_age_ms':(timestamp-self.times[i])/1e6,
                'calibration_mono_ns':self.times[i], 'width':width, 'height':height,
                'sensor':camera['sensor'], 'source_commit':self.commit,
                'geometry':'road camera full-frame resize; predicted path z plus calibrated camera height'}
