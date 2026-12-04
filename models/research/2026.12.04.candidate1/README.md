# 공용 YOLO26s 학습 시험 모델

사용자·AI가 수정한 593장으로 10 epoch 학습한 가중치입니다.

- [가중치 다운로드](https://raw.githubusercontent.com/go1sk1/carrot-jetson-yolo26s/sidevision-updates/models/research/2026.12.04.candidate1/yolo26s-shared-candidate-20261204.pt)
- [서명·SHA-256·학습 조건](model-manifest.json)
- [AGPL-3.0 라이선스](LICENSE-ultralytics.txt)
- [정답 누적과 업데이트 안내](../../../docs/SIDEVISION-CORRECTIONS.md)

25장 제한 비교에서 사람 오탐은 6→0, 선택 자동차 정답은 7/10→6/10입니다. 자동차 분류가 나빠져 기본 모델로 채택하지 않았으며 **업데이트 시 자동 활성화하지 않습니다.** 조향·가감속 모델이 아닙니다.

연속 장면에 반복된 차량이 포함됩니다. 보행자 검출률, 전체 mAP, 젯슨 실행 성능 및 독립 주행 검증은 미완료입니다. 원본 영상·위치·개인 경로는 포함하지 않습니다. 가중치 708개 텐서가 시험한 후보와 동일하며 CPU 추론도 확인했습니다.

Ultralytics 8.4.33에서 사용하는 예:

```python
from ultralytics import YOLO
model = YOLO("yolo26s-shared-candidate-20261204.pt")
```

모델 SHA-256: `a0c0ee2a3452d1a60b07d84c041732ee93173397ff2539b36f0f4aa1b2dad28d`
