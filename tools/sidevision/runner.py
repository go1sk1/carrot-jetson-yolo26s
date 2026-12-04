import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from .core import Tracker, sha256, timing_summary
from .profile import resolve_model, filter_detections

IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def canonical_class_map(names):
    from .dataset import CLASSES
    names = dict(enumerate(names)) if isinstance(names, list) else names
    inverse = {name: key for key, name in CLASSES.items()}
    if set(names.values()) <= set(inverse):
        return {int(key):inverse[name] for key,name in names.items()}
    return {int(key):80 if name == 'etc' else int(key) for key,name in names.items()}


def analyze(args):
    from .runtime import configure_runtime
    configure_runtime()
    import cv2
    import imageio_ffmpeg
    import numpy as np
    from ultralytics import YOLO
    import ultralytics

    source = args.source.resolve(strict=True)
    out = args.output.resolve()
    if out == source or source in out.parents and source.is_dir():
        raise ValueError('결과 폴더는 입력 이미지 폴더 밖에 지정하세요.')
    if out.exists():
        raise FileExistsError(f'기존 결과를 보호합니다. 새 폴더 지정: {out}')
    classes = [int(x) for x in args.classes.split(',')]
    if not classes or any(x < 0 or x > 80 for x in classes):
        raise ValueError('종류 번호는 COCO 0~79, 기타(etc) 80입니다.')
    images = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXT and p.is_file()) if source.is_dir() else []
    if source.is_file() and source.suffix.lower() in IMAGE_EXT:
        images = [source]
    if source.is_dir() and not images:
        raise ValueError('폴더에 지원하는 이미지가 없습니다.')
    identities = [{'name': p.name, 'sha256': sha256(p)} for p in images] if images else [{'name': source.name, 'sha256': sha256(source)}]
    identity = hashlib.sha256(json.dumps(identities, sort_keys=True).encode()).hexdigest()
    cap = None
    if images:
        fps = args.fps or 2.0
    else:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            cap.release()
            raise ValueError(f'영상 열기 실패: {source}')
        fps = args.fps or cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            cap.release()
            raise ValueError('FPS를 알 수 없습니다. --fps로 지정하세요.')
    out.mkdir(parents=True)
    # Always retain error/status evidence for interrupted or failed runs.
    status_path = out / 'status.json'
    def status(state, **extra):
        status_path.write_text(json.dumps({'state': state, **extra}, ensure_ascii=False), encoding='utf-8')
    status('loading')
    records, times, decode_times, frame_indices = [], [], [], []
    writer = None
    ff_log = None
    stream = None
    started = time.perf_counter()
    last_preview = 0.
    try:
        selected_model, recognition = resolve_model(args.model, getattr(args, 'profile', None))
        model = YOLO(selected_model)
        class_map = canonical_class_map(model.names)
        prediction_classes = [native for native,canonical in class_map.items() if canonical in classes]
        if not prediction_classes:
            raise ValueError('선택한 모델에 요청한 물체 종류가 없습니다.')
        weight_path = Path(getattr(model, 'ckpt_path', '') or selected_model)
        meta = {'type': 'meta', 'schema': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
                'source_name': source.name, 'source_path': str(source), 'source_identity': identity, 'inputs': identities,
                'model': selected_model, 'model_selection': args.model,
                'recognition_profile': recognition,
                'model_sha256': sha256(weight_path) if weight_path.is_file() else None,
                'device': args.device, 'imgsz': args.imgsz, 'conf': args.conf, 'classes': classes,
                'model_to_coco_classes': class_map,
                'stride': args.stride, 'source_fps': fps, 'preview_fps': fps / args.stride,
                'ultralytics': ultralytics.__version__, 'tracking': 'class-aware-greedy-iou',
                'timing_scope': 'host wall time: detector + output CPU transfer + tracker; excludes preview encoding',
                'timestamp_scope': 'CFR frame index / FPS; not sensor timestamps; VFR input must be normalized',
                'control_enabled': False, 'accuracy_measured': False}
        meta['live_preview'] = bool(getattr(args, 'live_preview', False))
        road_predictor=None
        if getattr(args,'road',False):
            from .mask_runtime import Predictor
            road_predictor=Predictor();meta['road_model']=road_predictor.metadata
            (out/'masks').mkdir()
        from .folders import find_log
        matched_log = find_log(source) if source.is_file() else None
        meta['rlog_path'] = str(matched_log) if matched_log else None
        stream = (out / 'detections.jsonl').open('w', encoding='utf-8')
        stream.write(json.dumps(meta, ensure_ascii=False) + '\n')
        tracker = Tracker(max_gap_s=max(.5, 2 * args.stride / fps))
        index = 0
        first_size = None
        while True:
            if (out / 'cancel.request').exists():
                raise InterruptedError('사용자 요청으로 분석을 중단했습니다. 부분 결과는 비교에 사용하지 마세요.')
            t0 = time.perf_counter()
            if images:
                if index >= len(images):
                    break
                frame = cv2.imread(str(images[index]))
                if frame is None:
                    raise ValueError(f'이미지 해독 실패: {images[index]}')
            else:
                ok, frame = cap.read()
                if not ok:
                    break
            decoded_ms = (time.perf_counter() - t0) * 1000
            frame_index = index
            index += 1
            if frame_index % args.stride:
                continue
            height, width = frame.shape[:2]
            if first_size is None:
                first_size = (width, height)
                # Warmup is kept outside steady-state timing; no tracker history pollution.
                warmup = model.predict(frame, imgsz=args.imgsz, conf=args.conf, classes=prediction_classes, device=args.device, verbose=False)[0]
                warmup.boxes.data.cpu().tolist()
                ff_log = (out / 'encoder.log').open('w', encoding='utf-8')
                command = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error',
                           '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{width}x{height}',
                           '-r', str(fps / args.stride), '-i', '-', '-an', '-c:v', 'libx264',
                           '-preset', 'veryfast', '-crf', '23', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
                           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out / 'preview.mp4')]
                writer = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=ff_log)
                meta['width'], meta['height'] = width, height
            elif (width, height) != first_size:
                raise ValueError('서로 다른 크기의 이미지입니다. 동일 해상도의 폴더를 사용하세요.')
            t0 = time.perf_counter()
            result = model.predict(frame, imgsz=args.imgsz, conf=args.conf, classes=prediction_classes,
                                   device=args.device, verbose=False)[0]
            # CPU conversion synchronizes GPU work before stopping the timer.
            boxes = result.boxes.data.cpu().tolist()
            detections = [{'box': [round(float(x), 2) for x in row[:4]], 'confidence': round(float(row[-2]), 5),
                           'class_id': class_map[int(row[-1])], 'label': str(result.names[int(row[-1])])} for row in boxes]
            raw_detections = detections
            detections = filter_detections(detections, recognition['rules'])
            if images:
                tracker = Tracker()  # Independent stills never share an identity.
            detections = tracker.update(detections, frame_index / fps)
            elapsed = (time.perf_counter() - t0) * 1000
            if road_predictor is not None:
                road_begin=time.perf_counter();masks=road_predictor.predict(frame)
                for label,mask in zip(('road','lane'),masks):
                    if not cv2.imwrite(str(out/'masks'/f'{frame_index:06d}-{label}.png'),mask.astype('uint8')*255):
                        raise OSError('YOLOP mask save failed')
                meta['road_last_processing_ms']=(time.perf_counter()-road_begin)*1000
            record = {'type': 'frame', 'index': frame_index, 'source_time_s': frame_index / fps,
                      'preview_time_s': len(records) * args.stride / fps, 'width': width, 'height': height,
                      'processing_ms': elapsed, 'decode_ms': decoded_ms,
                      'detections': detections, 'raw_detections': raw_detections,
                      'duplicate_boxes_removed': len(raw_detections)-len(detections),
                      'image_name': images[frame_index].name if images else None}
            records.append(record)
            frame_indices.append(frame_index)
            times.append(elapsed)
            decode_times.append(decoded_ms)
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            stream.flush()
            writer.stdin.write(frame.tobytes())
            if meta['live_preview']:
                last_preview_frame = frame
            if meta['live_preview'] and time.perf_counter() - last_preview >= .2:
                from .preview import emit_preview
                emit_preview(frame, record)
                last_preview = time.perf_counter()
            if len(records) % 30 == 0 or len(records) == 1:
                print(f'{len(records)} frames | source {frame_index/fps:.2f}s | {len(detections)} objects', flush=True)
                status('running', frames=len(records))
            if args.max_frames and len(records) >= args.max_frames:
                break
        if not records:
            raise ValueError('해독된 프레임이 없습니다.')
        if meta['live_preview']:
            from .preview import emit_preview
            emit_preview(last_preview_frame, records[-1])
        writer.stdin.close()
        if writer.wait(timeout=120) != 0:
            raise RuntimeError('미리보기 영상 인코딩 실패. encoder.log 확인')
        summary = {**meta, 'type': 'summary', 'frames': len(records), 'frame_indices': frame_indices,
                   'processing': timing_summary(times), 'decode': timing_summary(decode_times),
                   'detections_total': sum(len(r['detections']) for r in records),
                   'empty_frames': sum(not r['detections'] for r in records),
                   'elapsed_total_s': time.perf_counter() - started,
                   'deadline_budget_ms': 1000 * args.stride / fps,
                   'processing_budget_exceeded_frames': sum(t > 1000*args.stride/fps for t in times)}
        stream.write(json.dumps(summary, ensure_ascii=False) + '\n')
        (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        payload = json.dumps({'meta': meta, 'frames': records, 'summary': summary}, ensure_ascii=False).replace('<', '\\u003c')
        template = Path(__file__).with_name('viewer.html').read_text(encoding='utf-8')
        (out / 'report.html').write_text(template.replace('/*RESULT_DATA*/null', payload), encoding='utf-8')
        status('complete', frames=len(records))
        print(f'완료: {out / "report.html"}', flush=True)
        return summary
    except BaseException as exc:
        status('failed', frames=len(records), error=str(exc))
        raise
    finally:
        if cap is not None:
            cap.release()
        if writer is not None and writer.poll() is None:
            if writer.stdin and not writer.stdin.closed:
                writer.stdin.close()
            try:
                writer.wait(timeout=10)
            except subprocess.TimeoutExpired:
                writer.terminate()
                writer.wait(timeout=10)
        if stream:
            stream.close()
        if ff_log:
            ff_log.close()
