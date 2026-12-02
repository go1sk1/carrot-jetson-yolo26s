# 젯슨 YOLO26s 녹화영상 시험

이 구성은 콤마 녹화영상에서 YOLO26s를 실행하고 결과를 PC로 가져오는 독립 시험 환경입니다.
`native_trt`는 Jetlink 전송이나 차량 제어에 연결하지 않습니다. 자동 시작 서비스도 설치하지 않습니다.

## 설치 위치와 기준

- 젯슨: `/run/carrot-data/sidevision-yolo`
- 실행 환경: `venv` (시스템 TensorRT를 참조하는 별도 Python 가상환경)
- 입력: `inputs`, 모델 및 공통 규칙: `models`, 결과: `results`
- 검증한 조합: Orin Nano 8GB Super, L4T 36.4.7, TensorRT 10.3.0, MAXN_SUPER
- 독립 패키지: NumPy 1.26.4, opencv-python-headless 4.11.0.86, cuda-python 12.9.0
- 기존 `/opt/carrot-jetlink`와 원본 가상환경, 읽기전용 루트/EFI는 유지합니다.

현재 모델은 기본 YOLO26s, 입력 640×640, batch 1, COCO의 사람·자전거·승용차·오토바이·버스·트럭입니다.
신뢰도 문턱은 0.25이며, `profile.json`의 차량 종류 간 중복 상자 제거 규칙도 적용합니다.
이번 설치 시 PC의 활성 학습 모델 프로필이 없어 기본 가중치를 사용했습니다. 과거 정답 수정이
이 기본 가중치에 학습됐다는 뜻은 아닙니다. 학습 모델을 바꾸면 해당 `.pt`의 ONNX 변환,
이 젯슨에서의 엔진 재생성, 클래스 대응 및 프로필 검증을 다시 해야 합니다.

## 녹화영상 실행

젯슨 SSH 터미널에서 실행합니다. 기존 결과를 덮어쓰지 않으므로 매번 다른 결과 폴더명을 사용하세요.

```bash
cd /run/carrot-data/sidevision-yolo
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 venv/bin/python -B -m tools.sidevision.native_trt analyze \
  --engine models/yolo26s-fp16.plan \
  --metadata models/model-meta.json --profile models/profile.json \
  --source inputs/00000372--e153a7e0c5--6--qcamera.ts \
  --output results/my-new-run --frames 1200 --graph --telemetry --preview
```

`--frames 0`은 영상 끝까지 처리합니다. `--rate 20`은 초당 20장으로 처리 속도를 제한합니다.
`--seconds`가 있으면 지정 시간 동안 영상을 반복하므로, 이 경우 `--preview`를 함께 쓰지 마세요.
`--graph`는 고정된 GPU 실행을 CUDA Graph로 재사용합니다. 성공 여부는 결과에 기록합니다.

결과 폴더를 통째로 PC에 복사한 뒤 `report.html`을 열면 영상과 검출 상자가 함께 재생됩니다.
`preview.mp4`를 같은 폴더에 두세요. `detections.jsonl`에는 필터 전후 상자, `summary.json`에는
속도와 모델/입력 식별값, `tegrastats.log`에는 메모리·온도·전력 표본이 있습니다.
보고서용 영상 변환은 측정이 끝난 뒤 실행하므로 표시용 인코딩 시간이 추론 속도에 섞이지 않습니다.

## 엔진 생성 이력

PC의 Ultralytics 8.4.33으로 ONNX를 만들었습니다. CPU는 변환과 비교 기준 생성에만 사용했으며
아래 성능 수치는 젯슨에서 측정합니다.

```python
model.export(format='onnx', imgsz=640, batch=1, dynamic=False,
             simplify=False, opset=17, device='cpu', half=False,
             nms=False, end2end=True)
```

젯슨에서의 FP16 빌드 명령:

```bash
/usr/src/tensorrt/bin/trtexec --onnx=models/yolo26s.onnx \
  --saveEngine=models/yolo26s-fp16.plan --fp16 --noTF32 \
  --memPoolSize=workspace:2048 --builderOptimizationLevel=3 --skipInference
```

`.plan`은 TensorRT의 원본 엔진 파일입니다. Ultralytics의 메타데이터 헤더가 붙은 `.engine` 파일과
다르므로 이 문서의 `native_trt` 실행기를 사용하세요. 다른 JetPack/TensorRT/기기로 옮길 때는
그 환경에서 다시 빌드하고 검증해야 합니다. 현재 정상 작동하는 Carrot의 JetPack을 바꿀 필요는 없습니다.

## 주행모델과 GPU 경쟁 시험

`jetson_corun`은 기존 주행 엔진을 읽어 별도 프로세스에 로드하고, 합성 입력으로 20Hz 실행합니다.
YOLO에는 녹화영상을 공급합니다. 실제 Carrot 서비스에 제어 메시지를 보내지 않습니다.
실제 차량에서 켜놓는 용도가 아니며, 두 모델의 GPU 경쟁을 확인하는 시험입니다.

```bash
cd /run/carrot-data/sidevision-yolo
venv/bin/python -B -m tools.sidevision.jetson_corun \
  --root /run/carrot-data/sidevision-yolo \
  --driving-engine /opt/carrot-jetlink/cache/engines/01effc679eb46d60.trt10.3.0.Orin-sm87.plan \
  --yolo-engine /run/carrot-data/sidevision-yolo/models/yolo26s-fp16.plan \
  --video /run/carrot-data/sidevision-yolo/inputs/00000372--e153a7e0c5--6--qcamera.ts \
  --output /run/carrot-data/sidevision-yolo/results/my-new-corun \
  --yolo-rate 20 --seconds 120
```

`--yolo-rate 0`은 주행모델만 돌리는 비교 기준입니다. 주행 엔진 파일명은 Carrot 업데이트로 달라질 수
있으며, 위 파일명은 이번 기기의 검증 기록입니다. Carrot 캐시를 교체하거나 지우지 마세요.

## 수치 해석

- `inference_transfer`: GPU 추론, 입력·출력 복사 및 완료 대기.
- `processing`: 전처리, 위 추론, 상자 필터와 간단한 IoU 추적을 포함.
- `pipeline`: 영상 디코딩까지 포함. 처리 주기 제한, JSON 저장, 결과 영상 인코딩은 제외.
- `achieved_fps`: 준비 후 실제 반복 구간의 처리량. 주기 제한을 켜면 설정 주기에 제한됩니다.
- P95: 측정 프레임의 95%가 이 시간 이내에 끝났다는 뜻입니다.
- 주행모델의 `over_budget`은 한 번의 계산이 50ms를 초과한 횟수이고,
  `scheduled_deadline_misses`는 예정된 20Hz 완료 시각을 넘긴 횟수입니다.

이번 qcamera는 526×330, 20fps 녹화영상입니다. 실제 콤마 카메라 원본의 전송·동기화·색 변환 비용,
실차 전체 프로세스 경쟁, 장시간 여름철 발열은 포함되지 않습니다. 두 모델이 계산상 함께 실행된다고
YOLO의 객체 정보가 주행 판단에 이미 사용되는 것은 아닙니다. 사람 정답과 비교한 정확도(mAP),
제동·조향 개선도 아직 측정하지 않았습니다.

PC와 젯슨의 디코더는 같은 파일에서도 픽셀 값이 약간 달라질 수 있습니다. `verify_trt`는 PC에서
저장한 같은 BGR 픽셀 배열을 넣어, 이런 차이를 분리하고 FP16 변환의 상자·신뢰도 오차를 확인합니다.

GPU 실행 보조 코드 `trt_backend.py`와 `trt_cuda.py`는 Jetlink의 MIT 코드를 사용합니다.
저작권 및 허가문은 `tools/sidevision/LICENSE-jetlink.txt`에 보존했습니다.

## 3단계 실시간 관측

콤마 영상 수신, YOLO 관측 기록, PC에서 결과 받기는 [실시간 관측 안내](SIDEVISION-LIVE-KO.md)를 참고하세요.
집에서 녹화 영상·rlog 스트림과 실제 콤마 대기 상태를 검증했으며, 실제 차량 카메라 수신 검증은 남아 있습니다.
