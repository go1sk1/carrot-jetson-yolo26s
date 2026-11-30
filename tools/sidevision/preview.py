"""Bounded, in-memory preview transport over the analysis child's stdout."""
import base64
import json

PREFIX = 'SIDEVISION_PREVIEW:'


def emit_preview(frame, record):
    import cv2
    height, width = frame.shape[:2]
    scale = min(1., 960 / width, 540 / height)
    image = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
    for detection in record['detections']:
        x1, y1, x2, y2 = [round(v * scale) for v in detection['box']]
        cv2.rectangle(image, (x1, y1), (x2, y2), (60, 240, 100), 2)
        label = f"{detection['label']} {detection['confidence']:.0%} #{detection['track_id']}"
        cv2.putText(image, label, (max(0, x1), max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (60, 240, 100), 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise RuntimeError('실시간 미리보기 인코딩 실패')
    print(PREFIX + json.dumps({'jpeg': base64.b64encode(encoded).decode('ascii'),
          'index': record['index'], 'source_time_s': record['source_time_s'],
          'objects': len(record['detections']), 'processing_ms': record['processing_ms']}), flush=True)
