"""Read only comparison fields from local capnp logs; no vehicle connection."""
import bisect
import bz2
import contextlib
import math
import re
import struct
from pathlib import Path

_SCHEMA = None


def schema():
    global _SCHEMA
    if _SCHEMA is None:
        import capnp
        root = Path(__file__).resolve().parents[2]
        _SCHEMA = capnp.load(str(root / 'openpilot/cereal/log.capnp'), imports=[
            str(root / 'openpilot/cereal'), str(root / 'opendbc_repo/opendbc/car')])
    return _SCHEMA


def messages(stream):
    """Bounded capnp flat-message framing, including multi-segment padding."""
    def read(size):
        data = bytearray()
        while len(data) < size:
            chunk = stream.read(size - len(data))
            if not chunk:
                raise ValueError('rlog가 중간에서 잘렸습니다.')
            data.extend(chunk)
        return bytes(data)
    while True:
        first = stream.read(4)
        if not first:
            return
        if len(first) != 4:
            raise ValueError('잘린 rlog 헤더입니다.')
        count = struct.unpack('<I', first)[0] + 1
        if count > 512:
            raise ValueError('지원하지 않는 rlog 메시지 크기입니다.')
        sizes = read(count * 4)
        length = sum(struct.unpack('<' + 'I' * count, sizes)) * 8
        if length > 64 * 1024 * 1024:
            raise ValueError('rlog 메시지가 64 MiB 한도를 초과했습니다.')
        padding = read(4) if count % 2 == 0 else b''
        yield first + sizes + padding + read(length)


def segment_key(name, kind):
    pattern = r'(.+)--(\d+)--' + kind + r'(?:\..*)?$'
    match = re.fullmatch(pattern, Path(name).name)
    if not match and re.fullmatch(kind + r'(?:\..*)?', Path(name).name):
        match = re.fullmatch(r'(.+)--(\d+)', Path(name).parent.name)
    return (match[1], int(match[2])) if match else None


def check_pair(source_name, log_path):
    video = segment_key(source_name, r'(?:qcamera|fcamera)')
    log = segment_key(log_path, 'rlog')
    if not video or not log:
        raise ValueError('자동 동기화에는 원래 파일명(route--구간--qcamera.ts/fcamera.hevc, rlog)이 필요합니다.')
    if video != log:
        raise ValueError('영상과 rlog의 주행·구간이 다릅니다. 같은 구간의 rlog를 선택하세요.')
    return video[1], 'qRoadEncodeIdx' if re.search(r'(?:^|--)qcamera\.', Path(source_name).name) else 'roadEncodeIdx'


def finite(value):
    return isinstance(value, (float, int)) and math.isfinite(value)


class CommaLog:
    def __init__(self, path, source_name, cancelled=lambda: False, include_training=False):
        import capnp
        segment, service = check_pair(source_name, path)
        self.encodes, self.models = {}, {}
        self.radar, self.cars = [], []
        self.poses = []  # Optional training targets; never exposed through at().
        self.unknown = 0
        self.invalid = 0
        event = schema().Event
        with contextlib.ExitStack() as stack:
            stream = stack.enter_context(Path(path).open('rb'))
            if str(path).endswith('.zst'):
                import zstandard
                stream = stack.enter_context(zstandard.ZstdDecompressor().stream_reader(stream))
            elif str(path).endswith('.bz2'):
                stream = stack.enter_context(bz2.BZ2File(stream))
            for raw in messages(stream):
                if cancelled():
                    raise InterruptedError('비교 열기가 취소되었습니다.')
                with event.from_bytes(raw) as msg:
                    try:
                        kind = msg.which()
                    except capnp.KjException:
                        self.unknown += 1
                        continue
                    if kind not in (service, 'modelV2', 'radarState', 'carState') and not (include_training and kind == 'livePose'):
                        continue
                    if not msg.valid:
                        self.invalid += 1
                        continue
                    data = getattr(msg, kind)
                    mono = int(msg.logMonoTime)
                    if kind == service and data.segmentNum == segment:
                        self.encodes[int(data.segmentId)] = (int(data.frameId), int(data.timestampEof))
                    elif kind == 'modelV2':
                        self.models[int(data.frameId)] = {
                            'mono': mono, 'timestamp': int(data.timestampEof),
                            'position': data.position.to_dict(),
                            'velocity': data.velocity.to_dict(),
                            'acceleration': data.acceleration.to_dict(),
                            'orientation': data.orientation.to_dict(),
                            'orientationRate': data.orientationRate.to_dict(),
                            'action': data.action.to_dict(),
                            'laneLines': [x.to_dict() for x in data.laneLines],
                            'laneLineProbs': list(data.laneLineProbs),
                            'roadEdges': [x.to_dict() for x in data.roadEdges],
                            'leadsV3': [x.to_dict() for x in data.leadsV3]}
                    elif kind == 'radarState':
                        self.radar.append((mono, {'mdMonoTime': int(data.mdMonoTime),
                            'leadOne': data.leadOne.to_dict(), 'leadTwo': data.leadTwo.to_dict()}))
                    elif kind == 'carState':
                        self.cars.append((mono, {'vEgo': float(data.vEgo),
                            'aEgo': float(data.aEgo),
                            'steeringAngleDeg': float(data.steeringAngleDeg),
                            'brakePressed': bool(data.brakePressed),
                            'gasPressed': bool(data.gasPressed),
                            'leftBlinker': bool(data.leftBlinker),
                            'rightBlinker': bool(data.rightBlinker)}))
                    elif kind == 'livePose':
                        self.poses.append((int(data.timestamp), data.to_dict()))
        for rows in (self.radar, self.cars):
            rows.sort(key=lambda row: row[0])
        self.radar_times = [t for t, _ in self.radar]
        self.car_times = [t for t, _ in self.cars]
        self.radar_by_model = {d['mdMonoTime']: (t, d) for t, d in self.radar if d['mdMonoTime']}
        self.poses.sort(key=lambda row: row[0])
        if not self.encodes:
            raise ValueError('이 rlog에 영상 프레임 동기화 정보가 없습니다. qlog 대신 rlog를 선택하세요.')

    @staticmethod
    def preceding(rows, times, timestamp, max_age=.25):
        index = bisect.bisect_right(times, timestamp) - 1
        if index < 0 or timestamp - times[index] > max_age * 1e9:
            return None
        return rows[index][1]

    def at(self, source_index):
        encoded = self.encodes.get(source_index)
        if encoded is None:
            return {'reason': '이 프레임의 영상 동기화 정보 없음'}
        frame_id, timestamp = encoded
        return self.at_frame(frame_id, timestamp)

    def at_frame(self, frame_id, timestamp=None):
        """Bind a received review frame to its original route's model record."""
        if timestamp is None:
            model=self.models.get(frame_id)
            if model is None:return {'reason':'원본 rlog에서 같은 센서 프레임을 찾지 못했습니다.'}
            timestamp=model['timestamp']
        model = self.models.get(frame_id)
        if model and abs(model['timestamp'] - timestamp) > 1000000:
            model = None
        # Radar generated from this model may arrive after the camera exposure.
        # Prefer its explicit model link; never silently use a future unrelated sample.
        radar = None
        radar_time, radar_link = None, None
        if model:
            linked = self.radar_by_model.get(model['mono'])
            if linked and abs(linked[0] - model['mono']) <= 250000000:
                radar = linked[1]
                radar_time, radar_link = linked[0], 'same_model'
        if radar is None:
            radar_index = bisect.bisect_right(self.radar_times, timestamp) - 1
            if radar_index >= 0 and timestamp - self.radar_times[radar_index] <= 250000000:
                radar_time, radar = self.radar[radar_index]
                radar_link = 'preceding'
        car_index = bisect.bisect_right(self.car_times, timestamp) - 1
        car_time = (self.car_times[car_index] if car_index >= 0 and
                    timestamp-self.car_times[car_index] <= 250000000 else None)
        return {'frame_id': frame_id, 'timestamp': timestamp, 'model': model,
                'radar': radar, 'car': self.preceding(self.cars, self.car_times, timestamp),
                'alignment': {'model': 'same_frame' if model else None,
                    'model_publish_delay_ms': (model['mono']-timestamp)/1e6 if model else None,
                    'car_age_ms': (timestamp-car_time)/1e6 if car_time is not None else None,
                    'radar': radar_link, 'radar_mono_ns': radar_time,
                    'radar_offset_from_camera_ms': (radar_time-timestamp)/1e6 if radar_time is not None else None}}
