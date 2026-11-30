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

### 학습 장면과 정답 편집
1. 시험도구를 다시 실행합니다. `저장 결과 선택`으로 기존 report.html을 열거나 새 분석 완료 후 `결과 열기`를 누릅니다. 완료 결과의 화면은 최신 템플릿으로 갱신하며 최초 원본은 `report.html.before-annotations`에 보존합니다. 화면 위 분석 시각·실행 폴더로 어느 결과인지 확인하세요.
2. 영상에서 원하는 시점에 정지하고 아래 `현재 장면 추가 / 편집`을 누릅니다. 편집 중에는 프레임 이동과 재생을 잠급니다.
3. 영상 위에서 드래그하여 상자를 추가합니다. 아래 목록에서 상자를 선택하면 종류·좌표를 수정하거나 삭제할 수 있습니다. `선택 상자 다시 그리기`로 위치와 크기를 다시 지정할 수도 있습니다.
4. 사람·자전거·자동차·오토바이·버스·트럭을 모두 확인하고 `검토 완료`를 체크합니다. 물체가 없는 장면도 검토 후 빈 정답으로 보관할 수 있습니다. 상자를 수정하면 검토 완료 표시가 해제됩니다.
5. `편집 자료 저장`은 미검토 장면을 포함하는 JSON을 다운로드합니다. `검토 완료 자료 내보내기`는 완료된 장면만 저장합니다. 자동 저장은 없으므로 페이지를 닫기 전에 다운로드 파일을 확인하세요. `이전 편집 불러오기`로 같은 원본의 JSON을 이어서 편집할 수 있습니다.
6. 시험도구의 `학습 자료 만들기`에서 검토 완료 JSON과 **분석에 사용한 원본 파일/이미지 폴더**, 새 출력 폴더를 지정합니다. train(학습), val(검증), test(최종 시험) 중 이 주행 자료의 용도를 선택합니다.

내보내기는 원본 이름·SHA256을 확인하고 원본을 순서대로 해독하여 선택 프레임을 PNG로 저장합니다. 보고서의 압축 영상이나 화면 캡처를 학습 이미지로 사용하지 않습니다. 출력은 `images/<용도>/*.png`, `labels/<용도>/*.txt`, 정답 JSON, 종류 매핑, 상태 기록입니다. 기존 출력 폴더를 덮어쓰지 않습니다. 실패한 폴더는 상태 확인 전 학습에 사용하지 마세요.

YOLO 정답은 정규화된 중심 x/y·너비·높이입니다. **내보낸 6종의 ID는 0 사람, 1 자전거, 2 자동차, 3 오토바이, 4 버스, 5 트럭**입니다. COCO의 버스 5·트럭 7과 다릅니다. `classes.json`에 변환 관계를 보존합니다. 이 6종 모델을 추후 분석할 때에는 `--classes 0,1,2,3,4,5` 및 사용자 정의 모델 종류에 맞춘 편집기 연동이 필요합니다. 현재 편집기는 기본 COCO 모델의 6개 도로 물체용입니다.

한 원본 전체는 하나의 분할로 내보냅니다. 같은 주행의 다른 파일이나 인접 프레임을 train/val/test에 섞지 마세요. `dataset.yaml.example`은 경로를 채울 예시이며, 다른 주행으로 각 분할을 구성하기 전에는 완성된 학습 세트가 아닙니다. 이번 기능은 정답 자료 준비까지이며 모델 학습이나 차량 적용을 자동 실행하지 않습니다.

CLI 예시:
```powershell
.venv\Scripts\python.exe -m tools.sidevision refresh-report "sidevision-data/runs/<실행 폴더>"
.venv\Scripts\python.exe -m tools.sidevision export-dataset "C:/path/reviewed.json" --source "C:/path/original.ts" --output "sidevision-data/datasets/new-recording" --split train
```

물체 검출 상자 정답으로는 도로 곡률·주행 가능 영역·우회전 경로를 학습하지 않습니다. 그런 기능은 별도 정답 표현과 모델, 카메라 보정·시간 동기화, 경로 계획 연동이 필요합니다.


### 시험도구 안에서 정답 편집하기 (권장)
브라우저로 이동하거나 JSON을 옮길 필요 없이, `sidevision.cmd`의 **정답 편집 / 학습 자료** 버튼을 사용하세요.

1. 이번 분석이 완료되면 버튼을 누릅니다. 프로그램을 다시 켠 경우에는 버튼을 눌러 편집할 기존 `report.html`을 선택합니다.
2. 통합 편집창 왼쪽에서 영상을 재생하거나 슬라이더·이전·다음으로 장면을 찾습니다. `이 장면 편집`을 누르면 검출 결과를 정답 초안으로 복사합니다.
3. 영상 위 드래그로 상자를 추가합니다. 오른쪽 목록에서 상자를 선택해 종류·좌표를 적용하거나 삭제합니다. 위치 변경은 `선택 상자 다시 그리기`도 가능합니다.
4. 모든 대상 물체를 확인한 후 `검토 완료`를 체크합니다. 상자를 수정하면 검토 완료가 해제됩니다. 저장한 장면 목록에서 이전 편집으로 돌아갈 수 있습니다.
5. `편집 저장`은 분석 결과 폴더 안에 시간별 JSON을 보관합니다. `편집 불러오기`로 이어서 작업합니다. 저장하지 않은 수정이 있으면 창을 닫을 때 저장 여부를 묻습니다.
6. 하단에서 원본 파일/이미지 폴더와 train/val/test를 지정하고 `검토 완료 장면으로 학습 자료 생성`을 누릅니다. 저장할 상위 폴더만 선택하면 새 데이터 폴더를 만듭니다. 정답 JSON의 저장·전달은 도구가 처리합니다. 생성 중 편집을 계속해도 내보내기는 클릭 시점의 정답을 사용합니다.

기존 브라우저 편집·비교 보고서도 유지됩니다. 브라우저에서 내려받은 JSON을 변환하려면 `기존 JSON 변환` 버튼을 사용하세요. 이번 통합은 분석·정답 편집·학습 데이터 생성까지이며, 모델 재학습 실행은 아직 포함하지 않습니다.


### 통합 편집창 자동 저장
상자 추가·삭제·다시 그리기, 좌표·종류 적용, 검토 완료 변경, 장면 제외, 정답 불러오기는 즉시 자동 저장합니다. 메모는 마지막 입력 0.35초 후 저장하며 창을 닫을 때 남은 입력도 저장합니다. 종류 선택과 숫자 좌표 입력은 `좌표·종류 적용`으로 확정해야 저장됩니다.

자동 저장 상태는 편집창에 표시됩니다. 같은 보고서를 다시 열면 `annotations-autosave.sqlite3`에서 복원합니다. 기존 수동 저장 JSON은 처음 한 번 `편집 불러오기`로 선택하면 이후 자동 저장됩니다. `편집 저장` 버튼은 별도 JSON 스냅샷 보관용으로 유지됩니다.

SQLite 트랜잭션으로 저장하며 저장 실패는 화면에 표시하고 메모리의 변경을 유지합니다. 다른 프로세스가 같은 자료를 먼저 저장했으면 덮어쓰기를 거부합니다. 같은 프로그램에서는 이미 열린 편집창을 다시 활성화합니다. 복원한 초안을 처음 변경할 때 이전 초안은 `annotations-autosave-backup-<시간>.json`에 보관합니다. 데이터베이스·백업은 편집 자료이므로 삭제하지 마세요. 자동 저장은 검토 완료나 모델 학습을 대신하지 않습니다. 브라우저 편집기는 기존 JSON 저장 방식을 사용합니다.
