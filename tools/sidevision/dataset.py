"""Export reviewed annotations using verified original images, never screenshots."""
import hashlib
import json
import math
from pathlib import Path

from .core import sha256

# 80 is a Sidevision extension, outside the original COCO 0..79 classes.
CLASSES = {0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck', 80: 'etc'}


def validate_annotations(document):
    if document.get('schema') != 'sidevision-annotations-v1':
        raise ValueError('지원하지 않는 정답 파일 형식입니다.')
    frames = document.get('frames', [])
    if not frames:
        raise ValueError('학습에 포함된 장면이 없습니다.')
    seen = set()
    for frame in frames:
        index = frame['index']
        if type(index) is not int or index < 0 or index in seen:
            raise ValueError('프레임 번호가 잘못되었거나 중복되었습니다.')
        seen.add(index)
        from .correction_store import approval
        if frame.get('reviewed') is not True and approval(frame) != 'assistant_reviewed':
            raise ValueError('내보낼 장면을 학습 포함으로 표시하세요.')
        w, h = frame['width'], frame['height']
        if type(w) is not int or type(h) is not int or min(w, h) <= 0:
            raise ValueError('해상도가 잘못되었습니다.')
        for box in frame['boxes']:
            if type(box['class_id']) is not int or box['class_id'] not in CLASSES:
                raise ValueError('지원하지 않는 물체 종류입니다.')
            coords = box['box']
            if len(coords) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in coords):
                raise ValueError('상자 좌표가 잘못되었습니다.')
            x1, y1, x2, y2 = coords
            if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                raise ValueError('상자가 영상 범위를 벗어났거나 크기가 0입니다.')
    return sorted(frames, key=lambda f: f['index'])


def yolo_labels(frame):
    mapping = {c: i for i, c in enumerate(CLASSES)}
    rows = []
    w, h = frame['width'], frame['height']
    for box in frame['boxes']:
        x1, y1, x2, y2 = box['box']
        rows.append(f"{mapping[box['class_id']]} {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}")
    return '\n'.join(rows) + ('\n' if rows else '')


def export_dataset(annotations, source, output, split='train'):
    from .runtime import configure_runtime
    configure_runtime()
    import cv2
    document = json.loads(Path(annotations).read_text(encoding='utf-8-sig'))
    frames = validate_annotations(document)
    if split not in ('train', 'val', 'test'):
        raise ValueError('분할은 train/val/test 중 하나여야 합니다.')
    source, output = Path(source).resolve(strict=True), Path(output).resolve()
    from .comma_log import segment_key
    route = segment_key(str(source), r'(?:qcamera|fcamera)')
    if route:
        document['route_id'] = route[0]
    if output.exists():
        raise FileExistsError('기존 자료를 보호합니다. 새 출력 폴더를 지정하세요.')
    if source.is_dir() and (source == output or source in output.parents):
        raise ValueError('출력 폴더는 입력 폴더 밖에 지정하세요.')
    from .runner import IMAGE_EXT
    images = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXT and p.is_file()) if source.is_dir() else []
    if source.is_file() and source.suffix.lower() in IMAGE_EXT:
        images = [source]
    identities = [{'name': p.name, 'sha256': sha256(p)} for p in images] if images else [{'name': source.name, 'sha256': sha256(source)}]
    identity = hashlib.sha256(json.dumps(identities, sort_keys=True).encode()).hexdigest()
    if identity != document['source_identity'] or identities != document['inputs']:
        raise ValueError('선택한 원본이 분석 영상과 다릅니다 (SHA256 불일치).')
    cap = None
    output.mkdir(parents=True)
    state = output / 'export-status.json'
    state.write_text('{"state":"exporting"}', encoding='utf-8')
    try:
        image_dir, label_dir = output / 'images' / split, output / 'labels' / split
        image_dir.mkdir(parents=True); label_dir.mkdir(parents=True)
        if not images:
            cap = cv2.VideoCapture(str(source))
            if not cap.isOpened():
                raise ValueError('원본 영상을 열 수 없습니다.')
        next_index = 0
        for frame in frames:
            if images:
                index = frame['index']
                if index >= len(images):
                    raise ValueError('원본에 없는 이미지 번호입니다.')
                image = cv2.imread(str(images[index]))
            else:
                # Sequential decoding gives the same frame numbering as analysis.
                while next_index <= frame['index']:
                    ok, image = cap.read()
                    if not ok:
                        raise ValueError('원본에 없는 영상 프레임입니다.')
                    next_index += 1
            if image is None or image.shape[:2] != (frame['height'], frame['width']):
                raise ValueError('원본 프레임의 해상도가 정답 자료와 다릅니다.')
            name = f"{identity[:16]}_{frame['index']:08d}"
            if not cv2.imwrite(str(image_dir / (name + '.png')), image):
                raise OSError('학습 이미지 저장 실패')
            (label_dir / (name + '.txt')).write_text(yolo_labels(frame), encoding='utf-8')
        (output / 'annotations.json').write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding='utf-8')
        origins = {}
        for frame in frames:
            origin = frame.get('annotation_origin', 'legacy_reviewed')
            origins[origin] = origins.get(origin, 0) + 1
        (output / 'label-provenance.json').write_text(json.dumps({
            'frames_by_origin': origins,
            'note': 'model_unreviewed는 사람이 확인하지 않은 모델 예측입니다. user_edited도 일부 상자 수정이며 장면 전체 정답 보증이 아닙니다.',
            'human_ground_truth_guaranteed': False}, ensure_ascii=False, indent=2), encoding='utf-8')
        (output / 'classes.json').write_text(json.dumps({'names': list(CLASSES.values()), 'original_coco_ids': list(CLASSES)}, indent=2), encoding='utf-8')
        (output / 'dataset.yaml.example').write_text(
            '# 다른 주행의 train/val/test를 구성한 뒤 경로를 지정하고 dataset.yaml로 저장하세요.\n'
            'path: /absolute/path/to/combined-dataset\ntrain: images/train\nval: images/val\ntest: images/test\n'
            'names:\n' + ''.join(f'  {i}: {name}\n' for i, name in enumerate(CLASSES.values())), encoding='utf-8')
        (output / 'README.txt').write_text(
            f'학습 포함 {len(frames)}개 장면 / {split}\n'
            'label-provenance.json에서 수정한 장면과 미검토 모델 초안의 수를 확인하세요.\n'
            '모델 초안은 정답 검증이 아닙니다. 정확도 평가는 별도 사람이 확인한 시험 자료로 하세요.\n'
            'YOLO 정답: 0 person, 1 bicycle, 2 car, 3 motorcycle, 4 bus, 5 truck, 6 etc\n'
            '한 원본의 모든 장면은 같은 분할에 유지하세요. 같은 주행의 다른 파일도 같은 분할에 묶으세요.\n'
            '이 자료는 하나의 분할입니다. 다른 주행으로 train/val/test를 구성한 뒤 학습하세요.\n'
            'Sidevision은 모델 이름을 기준으로 공통 번호를 변환합니다. etc의 공통 번호 80은 COCO 외 확장입니다.\n'
            'etc: 지게차 등 기존 종류로 분류할 수 있는 항목이 없는 물체. 흐리거나 불확실한 상자는 검토 보류하세요.\n', encoding='utf-8')
        state.write_text(json.dumps({'state': 'complete', 'frames': len(frames), 'split': split}), encoding='utf-8')
        return output
    except BaseException as exc:
        state.write_text(json.dumps({'state': 'failed', 'error': str(exc)}, ensure_ascii=False), encoding='utf-8')
        raise
    finally:
        if cap is not None:
            cap.release()
