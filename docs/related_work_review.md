# 관련 연구와 이번 구현의 범위

우리의 기여는 기존 모델을 재사용한 정지 이미지 검토 기능과 내부 비교다.
신뢰도 기준이나 판단 보류 자체를 새 기법이라고 주장하지 않는다.
논문별 데이터와 평가 기준이 달라 수치를 나란히 두고 우열을 말하지 않는다.

| 연구 | 공개 자료에서 확인한 주요 내용 | 이번 프로젝트의 범위 |
|---|---|---|
| Wang et al., Sensors (2021), Fast Personal Protective Equipment Detection for Real Construction Sites Using Deep Learning Approaches | 실제 건설현장의 PPE 탐지와 탐지기 성능을 다루는 연구. 이번 조사에서는 공개 초록과 저자 저장소 수준으로 확인 | 기존 탐지기를 고정하고, 예측 뒤의 경고·검토 처리와 기록에 집중 |
| Zaidi et al., Buildings (2024), Vision-Based Construction Safety Monitoring Utilizing Temporal Analysis to Reduce False Alarms | 탐지·규칙 확인·시간 분석을 결합해 여러 프레임으로 경고를 결정 | 영상이나 시간 분석을 구현한 것은 아님. 정지 이미지에서 경고와 확인 필요 후보를 분리 |
| Geifman & El-Yaniv, ICML (2019), SelectiveNet | 분류와 판단 보류를 함께 학습하는 구조. 사전학습 모델의 신뢰도 임계값에 따른 보류도 기존 방식으로 설명 | 판단 보류 아이디어는 기존 연구에 있음. 이번에는 학습 없이 규칙으로 분리하고 미탐·검토량을 함께 집계 |

## 출처

1. Wang et al. https://doi.org/10.3390/s21103478
   공개 초록 https://pubmed.ncbi.nlm.nih.gov/34067601/
   저자 코드 https://github.com/ZijianWang-ZW/PPE_detection
2. Zaidi et al. https://www.mdpi.com/2075-5309/14/6/1878 (초록, 3.4절, 논의 확인)
3. Geifman & El-Yaniv https://proceedings.mlr.press/v97/geifman19a.html (논문 초록 확인)

## 발표에서 사용할 설명

기존 연구에서도 오경보 억제와 판단 보류를 다룬다. 저희는 지난 오탐 점검을 바탕으로
기존 모델의 미착용 후보를 경고와 확인 필요로 구분하고, 이유와 검토 기록을 남겼다.
경고 오탐 감소와 함께 경고 Recall 감소 및 사람이 봐야 하는 후보 수를 제시한다.
이번 결과는 새로운 모델의 성능 향상이나 실제 현장 안전 효과를 입증한 결과는 아니다.
