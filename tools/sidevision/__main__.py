import argparse
import json
import os
import math
from pathlib import Path


def main():
    from .runtime import configure_runtime
    configure_runtime()
    config = Path(os.environ.get('YOLO_CONFIG_DIR', Path(__file__).resolve().parents[2] / 'sidevision-data' / 'config'))
    (config / 'Ultralytics').mkdir(parents=True, exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(config)
    os.environ.setdefault('YOLO_AUTOINSTALL', 'False')
    p = argparse.ArgumentParser(description='Sidevision 녹화 영상 시험도구 (차량 제어 없음)')
    sub = p.add_subparsers(dest='command', required=True)
    run = sub.add_parser('analyze', help='영상 또는 이미지 폴더 분석')
    run.add_argument('source', type=Path)
    run.add_argument('--output', type=Path, required=True, help='새 결과 폴더 (기존 폴더 덮어쓰기 금지)')
    run.add_argument('--model', default='auto', help='auto=현재 적용 모델, 또는 로컬 .pt/.engine')
    run.add_argument('--profile', type=Path, help='공통 규칙/적용 모델 JSON (생략 시 PC 기본 프로필)')
    run.add_argument('--device', default='cpu', help='PC 기능 시험: cpu / Jetson: 0')
    run.add_argument('--imgsz', type=int, default=640)
    run.add_argument('--conf', type=float, default=.25)
    run.add_argument('--stride', type=int, default=1)
    run.add_argument('--max-frames', type=int, default=0, help='분석 프레임 제한, 0=전체')
    run.add_argument('--fps', type=float, default=0, help='영상 FPS 누락 시 또는 이미지 슬라이드 FPS')
    run.add_argument('--classes', default='0,1,2,3,5,7,80', help='사람,자전거,차,오토바이,버스,트럭,기타(etc=80)')
    run.add_argument('--live-preview', action='store_true', help='GUI용 분석 프레임 미리보기 전송')
    run.add_argument('--road', action='store_true', help='YOLOP 도로·차선 수정 초안도 저장')
    sub.add_parser('ui', help='파일 선택 창 열기')
    refresh = sub.add_parser('refresh-report', help='재분석 없이 완료 보고서 화면 갱신')
    refresh.add_argument('directory', type=Path)
    dataset = sub.add_parser('export-dataset', help='검토 완료 정답과 원본으로 YOLO 이미지/라벨 생성')
    dataset.add_argument('annotations', type=Path)
    dataset.add_argument('--source', type=Path, required=True)
    dataset.add_argument('--output', type=Path, required=True)
    dataset.add_argument('--split', choices=['train', 'val', 'test'], default='train')
    training = sub.add_parser('train', help='학습 작업 JSON으로 YOLO26s 추가 학습')
    training.add_argument('config', type=Path)
    bundle = sub.add_parser('export-bundle', help='현재 적용 모델과 모든 공통 규칙을 Jetson 이전용 ZIP으로 저장')
    bundle.add_argument('destination', type=Path)
    bundle.add_argument('--profile', type=Path)
    export = sub.add_parser('export', help='실제 Jetson에서 TensorRT FP16 엔진 생성')
    export.add_argument('--model', default='yolo26s.pt')
    export.add_argument('--imgsz', type=int, default=640)
    export.add_argument('--workspace', type=float, default=2)
    compare = sub.add_parser('compare', help='동일 입력의 두 실행 비교')
    compare.add_argument('first', type=Path)
    compare.add_argument('second', type=Path)
    args = p.parse_args()
    if args.command == 'ui':
        from .gui import launch
        launch()
    elif args.command == 'refresh-report':
        from .reports import refresh_report
        print(refresh_report(args.directory))
    elif args.command == 'export-dataset':
        from .dataset import export_dataset
        print(export_dataset(args.annotations, args.source, args.output, args.split))
    elif args.command == 'train':
        from .training import train_model
        print(json.dumps(train_model(json.loads(args.config.read_text(encoding='utf-8'))), ensure_ascii=False))
    elif args.command == 'analyze':
        if args.stride < 1 or args.max_frames < 0 or args.imgsz < 32 or not 0 < args.conf < 1 or not math.isfinite(args.fps) or args.fps < 0:
            p.error('stride>=1, max-frames>=0, imgsz>=32, 0<conf<1, fps>=0 필요')
        from .runner import analyze
        analyze(args)
    elif args.command == 'export-bundle':
        from .profile import export_bundle
        print(export_bundle(args.destination, args.profile))
    elif args.command == 'export':
        # No automatic JetPack/PyTorch upgrades. Engines must be built on the target.
        import platform
        if platform.system() != 'Linux' or platform.machine() not in ('aarch64', 'arm64'):
            p.error('TensorRT 엔진은 실제 Jetson Linux ARM64에서 생성하세요.')
        from ultralytics import YOLO
        YOLO(args.model).export(format='engine', imgsz=args.imgsz, half=True, int8=False,
                                batch=1, dynamic=False, device=0, workspace=args.workspace)
    elif args.command == 'compare':
        a, b = [json.loads((x / 'summary.json').read_text(encoding='utf-8')) for x in (args.first, args.second)]
        for key in ('source_identity', 'source_fps', 'stride', 'frame_indices', 'classes', 'conf', 'imgsz'):
            if a[key] != b[key]:
                p.error(f'비교 조건 불일치: {key}')
        print(json.dumps({'first': a, 'second': b,
                          'note': '검출 수는 정확도가 아닙니다. 정답 라벨 없이 오탐/누락률을 계산하지 않습니다.'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
