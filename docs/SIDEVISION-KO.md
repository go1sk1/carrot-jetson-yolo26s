# Sidevision 녹화 영상 시험도구

이 도구는 녹화 영상/이미지의 객체 검출·추적을 시험합니다. 차량 제어, CAN,
Jetlink 메시지 송신, 기존 carrot 서비스 변경, 부팅 자동실행은 하지 않습니다.
`tools/sidevision`은 기존 host runtime과 독립되어 있습니다.

## 선정 모델: YOLO26s / TensorRT FP16 / 입력 640 / batch 1

2026-11-30 확인한 [Ultralytics 공식 Jetson 벤치마크](https://docs.ultralytics.com/guides/nvidia-jetson/)
중 Orin Nano **Super**의 FP16 추론 시간은 n=4.57ms, s=7.17ms, m=13.59ms입니다.
s를 정확도와 연산 여유의 균형을 위한 **초기 기본값**으로 선정했습니다.
이 측정은 전후처리를 제외한 공식 벤치마크이며, 일반 Orin Nano의 다른 전력 모드,
carrot 주행모델과 동시 실행, 카메라 2대 처리의 성능 보장이 아닙니다.
실물 없이 최적 모델을 확정할 수는 없습니다. n/s/m을 같은 영상으로 비교할 수 있습니다.
공식 가이드의 정확도 수치는 측정 데이터셋/설정에 종속되므로 도로 인식 정확도로 환산하지 않습니다.

처음에는 사전학습 COCO의 사람·자전거·차·오토바이·버스·트럭을 검출합니다.
신호등 색상, 표지판 문자, 차선, 끼어들기 의도, 실제 거리/속도는 구현 범위에 포함되지 않습니다.
추적은 클래스별 IoU 기준의 기본 구현입니다. 가림이나 교차 시 ID가 바뀔 수 있으며,
정지 영상 폴더에서는 이미지마다 추적을 초기화합니다.

## Windows PC에서 사용

현재 준비된 PC는 루트의 `sidevision.cmd`를 더블클릭합니다.
다른 PC에는 Python 3.12를 설치한 뒤 저장소 루트에서 아래 명령을 실행합니다.
PC 하드웨어 사양을 조사하거나 PC 속도를 Jetson 속도로 환산하지 않습니다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r tools/sidevision/requirements.txt
.\sidevision.cmd
```

1. 영상 파일(MP4, TS 등 OpenCV가 해독 가능한 파일) 또는 동일 크기의 이미지 폴더 선택.
2. 모델은 `yolo26s.pt`, 장치는 `cpu`로 시작. 공식 가중치는 첫 실행 시 다운로드됩니다.
3. 처음에는 분석 프레임 제한을 100~300으로 설정합니다. 0이면 전체입니다.
4. 분석 시작 → 완료 후 결과 열기.
5. 결과 화면에서 재생·배속·프레임 이동·박스·추적 경로를 확인합니다.
6. 다른 모델로 동일 조건 분석 후, A 화면의 '비교 결과 B'에 B의 `detections.jsonl` 선택.

CLI 예:

```powershell
.\.venv\Scripts\python.exe -m tools.sidevision analyze "C:\videos\road.ts" --output "C:\results\s01" --max-frames 300
.\.venv\Scripts\python.exe -m tools.sidevision analyze "C:\videos\road.ts" --output "C:\results\n01" --model yolo26n.pt --max-frames 300
.\.venv\Scripts\python.exe -m tools.sidevision compare "C:\results\s01" "C:\results\n01"
```

원본은 수정하지 않습니다. 출력 폴더가 이미 있으면 덮어쓰지 않고 실패합니다.
영상 미리보기는 분석한 프레임으로 만든 무음 H.264 MP4입니다. stride가 2라면 매 2프레임을
분석하고 미리보기 FPS를 절반으로 낮춰 원본 시간 간격을 유지합니다.
현재 시간축은 CFR(고정 FPS) 프레임 번호/FPS입니다. VFR 영상은 먼저 CFR로 변환해야 하며,
이 시간은 카메라 촬영 타임스탬프나 차량 로그와 동기화된 시간이 아닙니다.

## 결과 파일

- `report.html` + `preview.mp4`: 같은 폴더를 유지하면 서버 없이 브라우저에서 재생됩니다.
- `detections.jsonl`: meta / frame / summary 레코드, 원본·모델 SHA256, 박스·ID·시간·지연.
- `summary.json`: 처리 중앙값/P95, 프레임 수, 검출 수, 분석 조건.
- `status.json`, `encoder.log`: 완료·오류·중단 상태. summary 없는 부분 결과는 비교할 수 없습니다.

처리 시간은 검출 호출+GPU 결과 CPU 이동+추적까지이며 워밍업·입력 해시·디코딩·인코딩은 제외합니다.
별도 decode 시간과 전체 경과 시간도 기록합니다. GPU 결과를 CPU로 옮겨 완료를 기다린 뒤 측정합니다.
이는 카메라→인식 종단 지연이 아닙니다. 정답 라벨 없이 오탐률/누락률/mAP를 만들지 않습니다.
화면의 검출 0개 프레임은 영상 수신 실패와 다릅니다.
긴 영상의 프레임 기록은 메모리에 유지되므로 1~5분 단위 클립으로 시험하세요.

## 실제 Jetson 준비

carrot 설치 이미지의 JetPack/L4T/TensorRT를 유지합니다. PC용 torch를 Jetson에 설치하지 마세요.
해당 JetPack과 맞는 NVIDIA PyTorch/torchvision이 설치된 별도 환경에서 준비해야 합니다.
기존 carrot 가상환경이나 requirements-jetson.txt를 변경하지 않습니다.

```bash
# NVIDIA 호환 torch/torchvision, OpenCV, ffmpeg가 준비된 독립 환경에서:
export YOLO_AUTOINSTALL=False
export YOLO_CONFIG_DIR="$PWD/sidevision-data/config"
# requirements.txt의 라이브러리를 준비하되 torch/torchvision/CUDA는 호환 NVIDIA 배포판 유지
python -m tools.sidevision export --model yolo26s.pt --imgsz 640 --workspace 2
python -m tools.sidevision analyze /path/road.mp4 --model yolo26s.engine --device 0 --output /path/results/s-fp16
```

엔진은 **그 Jetson에서** 생성합니다. Windows나 다른 TensorRT 버전의 엔진을 복사하지 않습니다.
ARM64의 imageio-ffmpeg는 시스템 ffmpeg가 필요할 수 있습니다. `IMAGEIO_FFMPEG_EXE`로 지정할 수 있습니다.
Ultralytics 8.4.33으로 API를 고정했지만 실제 carrot의 JetPack 6 계열에서 export/load는 미검증입니다.
실기 도착 시 엔진 생성 → 단독 분석 → 두 입력 → carrot 동시 실행 순으로 검증합니다.
export에 실패해도 기존 host runtime을 업그레이드하거나 변경하지 않습니다.

## 개발·시험

```bash
python -m unittest tools.sidevision.test_core
```

원본 영상/결과/가중치는 Git에 올리지 않습니다. `sidevision-data/`, `.venv/`, `*.pt`, `*.engine`은 제외합니다.
Ultralytics 라이브러리와 공식 모델은 AGPL-3.0/상용 라이선스 정책을 따릅니다.
[라이선스 안내](https://www.ultralytics.com/license). 이 저장소를 Fork했다고 모델 라이선스가 바뀌지는 않습니다.

### Windows DLL 검색
Codex 번들 Python으로 만든 가상환경은 일반 실행 시 Microsoft C++ DLL 경로가 빠질 수 있습니다. 시험도구가 해당 Python 패키지 안의 런타임 경로를 프로세스에 등록합니다. 시스템 PATH와 Jetson 환경은 변경하지 않습니다. Codex 런타임 제거·업데이트로 가상환경의 원본 Python이 사라지면 가상환경을 다시 만들어야 합니다.


### 분석 중 영상 표시
분석 시작 후 같은 창에 현재 처리 중인 영상과 검출 상자·종류·신뢰도·추적 ID가 표시됩니다. 원본 시각과 처리시간도 확인할 수 있습니다. 미리보기는 최대 초당 5회 갱신되며 분석 속도에 따라 원본보다 느리거나 빠릅니다. 모든 선택 프레임의 결과는 기존 보고서에 저장됩니다. 미리보기 인코딩·표시는 추론 처리시간 통계에서 제외되지만 전체 실행시간에는 영향을 줍니다. 모델 비교 시 같은 표시 조건을 사용하세요. 마지막 분석 화면은 완료 후에도 유지되며 결과 열기에서 전체 영상을 재생할 수 있습니다.
