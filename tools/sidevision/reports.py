"""Refresh completed local reports without running inference again."""
import json
from pathlib import Path


def refresh_report(directory):
    directory = Path(directory)
    if json.loads((directory / 'status.json').read_text(encoding='utf-8'))['state'] != 'complete':
        raise ValueError('완료된 분석 결과만 열 수 있습니다.')
    summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in (directory / 'detections.jsonl').read_text(encoding='utf-8').splitlines()]
    frames = [r for r in rows if r['type'] == 'frame']
    if len(frames) != summary['frames']:
        raise ValueError('분석 기록과 요약의 프레임 수가 다릅니다.')
    payload = json.dumps({'meta': summary, 'frames': frames, 'summary': summary}, ensure_ascii=False).replace('<', '\\u003c')
    template = Path(__file__).with_name('viewer.html').read_text(encoding='utf-8')
    report = directory / 'report.html'
    updated = template.replace('/*RESULT_DATA*/null', payload)
    if report.exists() and report.read_text(encoding='utf-8') != updated:
        backup = directory / 'report.html.before-annotations'
        if not backup.exists():
            with backup.open('xb') as stream:
                stream.write(report.read_bytes())
    report.write_text(updated, encoding='utf-8')
    return report
