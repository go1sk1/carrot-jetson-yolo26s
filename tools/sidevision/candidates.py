"""Review suggestions, not false-positive decisions or automatic corrections."""
from collections import defaultdict
from .core import iou


def suggest_candidates(frames, low_confidence=.4, max_flash_seconds=.35, max_flash_samples=3):
    tracks = defaultdict(list)
    suggestions = {}

    def add(position, number, reason, score):
        frame = frames[position]
        detection = frame['detections'][number]
        key = f"{frame['index']}:{number}"
        row = suggestions.setdefault(key, {'key': key, 'position': position, 'frame_index': frame['index'],
            'detection_index': number, 'source_time_s': frame['source_time_s'], 'box': list(detection['box']),
            'class_id': detection['class_id'], 'confidence': detection['confidence'], 'reasons': [], 'priority': 0})
        if reason not in row['reasons']:
            row['reasons'].append(reason); row['priority'] += score

    for position, frame in enumerate(frames):
        for number, detection in enumerate(frame['detections']):
            if detection.get('confidence', 1) < low_confidence:
                add(position, number, '낮은 신뢰도', 1)
            if frame.get('image_name') is not None:
                continue  # Independent images do not form a temporal sequence.
            if detection.get('track_id') is not None:
                tracks[(detection['track_id'], detection['class_id'])].append((position, number))
            if position:
                previous = frames[position - 1]
                gap = frame['source_time_s'] - previous['source_time_s']
                if previous.get('image_name') is None and 0 < gap <= .25:
                    best = max(previous['detections'], key=lambda p: iou(p['box'], detection['box']), default=None)
                    if best and best['class_id'] != detection['class_id'] and iou(best['box'], detection['box']) >= .6:
                        add(position, number, '겹치는 위치에서 종류 변경', 3)
    for appearances in tracks.values():
        first, last = appearances[0][0], appearances[-1][0]
        if first == 0 or last == len(frames) - 1 or len(appearances) > max_flash_samples:
            continue
        # Require contiguous observations and short surrounding gaps. A sparse
        # sample or image-folder run cannot establish a brief flicker.
        if [p for p, _ in appearances] != list(range(first, last + 1)):
            continue
        duration = frames[last + 1]['source_time_s'] - frames[first - 1]['source_time_s']
        if duration > max_flash_seconds or duration <= 0:
            continue
        for position, number in appearances:
            add(position, number, '잠깐 나타났다 사라짐', 4)
    return sorted(suggestions.values(), key=lambda row: (-row['priority'], row['source_time_s'], row['detection_index']))
