# Sidevision 3단계: 콤마 영상 수신과 YOLO 관측

녹화 영상으로 진행한 다음 단계는 [4단계 관측 시험](SIDEVISION-SHADOW-KO.md)에 정리했습니다.

2026-12-02. 집에서 준비·검증한 상태입니다. 실제 콤마 카메라가 켜진 차량에서의 검증은 남아 있습니다.

## 준비된 기능

- 콤마 당근웹의 기존 `/stream` WebRTC 영상과 `/ws/compact_state` 상태값을 젯슨에서 수신합니다.
- YOLO26s FP16 엔진을 초당 최대 10회 실행합니다. 대기열에는 최신 영상 한 장만 유지합니다.
- 영상의 RTP 타임스탬프를 콤마가 보낸 원본 프레임 번호(CVF1)에 연결합니다. 같은 프레임 번호의 modelV2가 있을 때만 경로·차선·선행차 추정값을 함께 기록합니다.
- 차속·조향각·레이더 선행차 정보도 기록합니다. 이 값들은 근처 수신 시각의 참고값이며 영상과 정확히 동기화된 값으로 간주하지 않습니다.
- 영상이 0.5초 이상 멈추면 결과의 유효 표시를 해제하고, 끊김이 지속되면 재연결합니다. 재연결 시 이전 프레임/상태/추적 이력은 재사용하지 않습니다.
- 다른 당근웹 사용자가 영상을 보고 있으면 `stream_busy`로 대기합니다. 기존 연결을 강제로 끊지 않습니다.
- 콤마가 대기 상태이면 `camera_waiting`으로 기다리며 영상 세션을 만들거나 GPU 엔진을 로드하지 않습니다.
- 시작 후 최대 30분, 기록 약 512 MiB, 남은 공간 2 GiB 조건으로 기록을 제한합니다. 이전 기록은 자동 삭제하지 않습니다.
- 완료 결과는 PC로 가져와 영상 위 YOLO 상자와 콤마 경로 평면도·차량 수치를 함께 볼 수 있습니다.

이번 프로그램은 관측 기록을 생성합니다. YOLO 출력이 제동·가속·조향 명령이나 주행모델 입력으로 전달되는 코드는 없습니다. 현재 적용한 모델과 인식 규칙의 SHA-256은 각 결과의 meta.json에 남습니다.

## 위치

젯슨의 별도 실행 환경: `/run/carrot-data/sidevision-yolo`

- 실행 모듈: `tools/sidevision/live.py`
- 수동 시작/종료: `tools/sidevision/live_control.py`
- 모델: `models/yolo26s-fp16.plan`
- 인식 규칙: `models/profile.json`
- 기록: `live/runs/<UTC시각>-<식별자>`
- 최근 기록 경로: `live/latest.json`

원래 Carrot 서비스와 별도로 실행하며, 부팅 시 자동 시작은 등록하지 않았습니다.
`systemd-run`으로 만드는 `sidevision-observer.service`는 실행 중에만 존재하는 임시 서비스입니다.

## PC에서 실행하는 방법

이 PC와 젯슨이 집 공유기에 연결되어 있고 젯슨 주소가 192.168.55.55인 구성입니다.
SSH 키와 검증된 known_hosts는 기존 연결 설정을 사용합니다. 주소가 바뀌면
`tools/sidevision/live_remote.ps1`의 대상 주소를 수정하고 해당 기기임을 확인해야 합니다.

PowerShell에서 다음처럼 실행합니다.

```powershell
$tool = 'C:\Users\goodman\Documents\Codex\sidevision\carrot-jetson\tools\sidevision\live_remote.ps1'

# 10분 동안 관측 (대기 시간도 포함)
& $tool -Action Start -Duration 600

# 현재 상태 확인
& $tool -Action Status

# 조기 종료
& $tool -Action Stop

# 종료된 기록으로 보고서를 만들고 PC로 가져오기
& $tool -Action Fetch
```

Fetch 결과는 아래 폴더에 저장됩니다.

`C:\Users\goodman\Documents\Codex\sidevision\evidence\jetson-live-20261202\recordings`

받은 폴더의 `report.html`을 직접 열면 됩니다. 영상이 있는 기록에서는
`preview.mp4`를 report.html과 같은 폴더에 유지하세요. 이미 받은 폴더를 덮어쓰지 않습니다.
실행 정책 때문에 스크립트가 거절될 경우 정책을 변경하거나 우회하지 마세요.

상태 뜻:

| 상태 | 뜻 |
|---|---|
| camera_waiting | 콤마 대기 상태이거나 영상이 아직 없음 |
| connecting | 영상 연결 협상 중 |
| receiving | 새 영상을 받아 YOLO 결과를 기록 중 |
| stream_busy | 다른 당근웹 화면이 영상을 사용 중 |
| connection_waiting | 네트워크·카메라 연결을 다시 시도하는 중 |
| vision_disabled | 콤마의 Carrot Vision 기능이 꺼져 있음 |
| storage_limit | 기록량 또는 남은 공간 조건으로 종료 |
| stopped | 수동 종료 또는 지정한 시간 종료 |
| failed | 상태 파일의 reason 확인 필요 |

영상이 정상적으로 들어왔는데 검출 객체만 없는 경우도 receiving입니다.
camera_waiting과 “검출 객체 없음”은 서로 다른 상태입니다.
Status에서 `result_fresh`가 false이면 마지막 YOLO 값을 현재 인식으로 사용하면 안 됩니다.

젯슨이 PC와 떨어져 있을 때에도 젯슨 SSH에서 직접 실행할 수 있습니다.

```bash
cd /run/carrot-data/sidevision-yolo
venv/bin/python -B -m tools.sidevision.live_control start --duration 600
venv/bin/python -B -m tools.sidevision.live_control status
venv/bin/python -B -m tools.sidevision.live_control stop
venv/bin/python -B -m tools.sidevision.live_control report
```

## 집에서 검증한 내용

사용자가 지정한 원본 폴더:

- `C:/Users/goodman/Downloads/CarrotLogs-20261202-00000376--bf2b91c2ac`
- `C:/Users/goodman/Downloads/CarrotLogs-20261202-00000377--e04d78af9b`

총 영상 58개 중 rlog가 있는 구간은 57개입니다. 377번 주행의 21번 구간은 qcamera.ts만 있습니다.
각 주행의 10번 구간에서 영상·rlog를 읽어 시험 스트림을 만들었습니다.
이 스트림은 젯슨 내부에서 재생했고, 실제 YOLO TensorRT 엔진으로 처리했습니다.
시험 원본은 526×330, 20fps qcamera입니다.

| 항목 | 376번 주행, 10번 구간 | 377번 주행, 10번 구간 |
|---|---:|---:|
| 시험 실행 시간 | 55초 | 55초 |
| 받은 영상 프레임 | 1,096 | 1,096 |
| YOLO 분석 프레임 | 536 | 536 |
| 같은 프레임의 modelV2 연결 | 536/536 | 536/536 |
| 전처리·추론·후처리 P95 | 17.8ms | 17.2ms |
| 젯슨 영상 수신 후 결과까지 P95 | 66.1ms | 65.5ms |
| 원본 이미지와 프레임 정렬 별도 확인 | 표본 20/20 | 표본 20/20 |

프레임 정렬 검사는 원본 영상의 앞뒤 두 프레임까지 비교해, 붙인 프레임 번호의 실제 이미지가 가장 가까운지 확인했습니다.
연결 점유, 4초 영상 멈춤, 재연결, 저장 한도 도달, 실제 콤마 대기 상태,
PC에서 시작·상태조회·종료·결과받기까지 검증했습니다.
정상 구간의 분석 제한 때문에 건너뛴 프레임은 처리 속도 부족으로 단정하지 않습니다.

카메라 촬영부터 네트워크 전송·디코딩을 포함한 전체 지연은 이번 수치가 아닙니다.
compact_state는 표시용 축약 데이터이고 cereal의 valid/alive/logMonoTime을 전달하지 않습니다.
따라서 이 기록만으로 주행 제어에 필요한 신선도·정확도 검증을 대신할 수 없습니다.
YOLO 정답 정확도나 실제 제동·조향 개선 효과도 이번 연결 시험에서 측정하지 않았습니다.

## 다음 실기 확인

정차한 차량에서 정상 Carrot·Jetlink와 함께 5~10분 관측을 실행합니다.
실제 수신 영상 크기, 끊김, 원본 프레임 매칭률, GPU·메모리·온도,
기존 주행모델의 20Hz 처리 상태를 확인한 뒤 관측 주행을 진행합니다.
실시간 영상은 당근웹의 단일 road 영상 세션을 사용하므로 시험 중 다른 화면의 Carrot Vision 영상과 경합할 수 있습니다.

기본 제어 URL은 USB 네트워크의 `http://192.168.60.1:7000`입니다.
WebRTC 미디어 경로는 ICE가 선택하므로, Wi-Fi도 연결된 상태에서 USB로만 영상이 전송된다고 단정하지 않습니다.
해당 경로와 실제 카메라 입력 성능은 실기에서 추가 확인합니다.

## 의존성과 재현

별도 venv에 `requirements-live.txt`의 검증한 조합을 설치했습니다.
기존 Carrot venv, JetPack, 모델 엔진 캐시를 교체하지 않았습니다.
aiortc의 수신 PTS 원점은 버전 의존 부분이므로 aiortc 버전을 바꿀 때
`test_live_protocol` 및 실제 WebRTC 프레임 정렬 시험을 다시 해야 합니다.
검증 조합은 aiortc 1.15.0, PyAV 17.0.0, pyOpenSSL 25.3.0, cryptography 46.0.7입니다.
PyAV 17 지원 및 메모리 관련 변경은 [aiortc 공식 변경 기록](https://aiortc.readthedocs.io/en/latest/changelog.html#id20)도 참고할 수 있습니다.

프로토콜 정의 출처는 ajouatom/openpilot 커밋
`66a728aee7393cac5cf8188ecb82279dfb8aa0ae`의
`openpilot/selfdrive/carrot/realtime/compact_state.py`와
`openpilot/system/webrtc`입니다. 실제 콤마 당근웹의 JS와도 요청 형식을 대조했습니다.
추출한 스키마의 MIT 허가문은 `tools/sidevision/LICENSE-openpilot.txt`에 보존했습니다.
