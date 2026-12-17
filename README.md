# Where Does a PPE Detector Miss Bare Heads? — Error Analysis and Selective High-Resolution Re-Inference with YOLO26n

Term project, *Mobile Machine Learning Applications* (Kyungpook National University, Fall 2026) · Team 3-1

**One-line summary.** We trained YOLO26n to detect workers without a hard hat, traced where it misses them (small, distant people), and built a training-free fix: re-run only the images with small people at 1280 px. It recovered 15 of 73 missed heads on internal data at half the cost of running everything at 1280 px — **but the gain did not transfer to an external dataset**, which became the second half of the study.

📄 **Papers (IEEE-style, 5 pages each)**
- **A.** [Is Selective High-Resolution Re-Inference Worth Its Latency? A Recall–Time Trade-off Study](papers/PaperA_selective_reinference.pdf)
- **B.** [Does Selective Re-Inference Survive a Change of Dataset? An External Evaluation and Its Sensitivity to IoU Matching](papers/PaperB_external_evaluation.pdf)

---

## Results at a glance

### 1. Diagnosis: misses are concentrated in small, distant people
Baseline YOLO26n at 640 px on the 200 validation images of [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe) (179 `no_helmet` boxes):

| Filename group | Typical scene | `no_helmet` recall |
|---|---|---:|
| `ultralytics-` | people appear large | 0.952 |
| `source-` | people appear small | **0.281** |

Splitting the misses by box size alone was misleading: size bins and image source were almost perfectly confounded, so we analysed them jointly ([log](docs/project_log.md)).

### 2. Fix: selective re-inference (internal data, no retraining)
Run at 640 px → if any person box is shorter than 35% of the image height (or no person is found), re-run the whole image at 1280 px.

| Policy | Recall | Precision | ms / image |
|---|---:|---:|---:|
| Fixed 640 | 0.592 | 0.869 | 132 |
| Fixed 1280 | 0.626 | 0.868 | 476 |
| **Adaptive** | **0.676** | **0.871** | **251** |

- About 25% of images were re-run (78% of the `source-` group, 3% of the `ultralytics-` group).
- Fixed 1280 *hurt* large-person images (0.952 → 0.867); the gate protects them.
- Robust to the threshold: recall 0.670–0.676 for thresholds 0.25–0.50.
- Recall gain over fixed 640 is significant under an exact paired McNemar test unless ≥ 19 boxes were swapped ([Paper A](papers/PaperA_selective_reinference.pdf)).

### 3. Reality check: external dataset (Construction Safety v2, Roboflow 100)
Same weights and rule on 209 images (35 `no_helmet` boxes), five timed runs on a Tesla T4:

| Policy | Recall | F1 | ms / image |
|---|---:|---:|---:|
| **Fixed 640** | **0.571** | **0.342** | **22.3** |
| Fixed 1280 | 0.400 | 0.224 | 25.4 |
| Adaptive | 0.514 | 0.316 | 27.7 |

- The gate still picked harder images, but re-running them at 1280 px **added no true positive** and lost two.
- On a T4, 1280 px cost only 1.14× of 640 px, so the time advantage disappeared.
- The ranking flipped between IoU 0.5 and 0.6 without either policy finding an extra head ([Paper B](papers/PaperB_external_evaluation.pdf), [summary](docs/external_evaluation.md)).

**Takeaway.** A training-free inference policy can look clearly better on internal data and still fail elsewhere. Before adopting one, check on the target data whether the re-processed images actually improve, measure the resolution cost ratio on the deployment device, and report more than one IoU threshold.

---

## My contribution (정승민, repository owner)

- **Baseline and diagnosis:** trained the YOLO26n baseline, built the first error-analysis pipeline, and found that the misses were concentrated in the `source-` group and that size and source were confounded ([log](docs/project_log.md)).
- **Method:** proposed the differentiation direction, tried and rejected two crop-based zoom-in variants (false positives rose from 16 to 50), and arrived at whole-image selective re-inference ([design notes](docs/adaptive_resolution.md)).
- **Internal evaluation:** compared 640 / 1280 / two zoom variants / adaptive under one scoring function, plus a threshold sweep ([notebook](notebooks/ppe_adaptive_resolution.ipynb), [script](scripts/adaptive_resolution.py)).
- **External analysis (Paper B, co-author):** analysed the external results — traced the whole 640-vs-adaptive difference to the 43 re-run images, ran the IoU-threshold sweep and the significance-gated decision (exact McNemar for accuracy, Welch's t-test for time), and showed that the resolution cost ratio on a T4 erased the time advantage.

### Team
| Member | Main contribution |
|---|---|
| 정승민 ([@jnikem](https://github.com/jnikem)) | Baseline, error analysis, adaptive re-inference method and internal evaluation, analysis of the external results · Paper B |
| 전우성 ([@JtheAppCreator](https://github.com/JtheAppCreator)) | Fixed 1:1 evaluation code (PR #1), review-queue policy (PR #2), training-time measurement, presentations · Paper A |
| 장준혁 | External experiments on Construction Safety v2: label mapping, inference runs, timing ([notebook](notebooks/external_eval_construction_safety_v2.ipynb)) · Paper B |
| 이태헌 | Paper write-up and LaTeX ([source](papers/latex/)) · Paper A |

---

## Repository map

```
papers/                      final papers (PDF) and LaTeX source
docs/
  adaptive_resolution.md     method, comparisons, rejected variants (12-02)
  external_evaluation.md     external dataset results (12-08)
  review_policy.md           warning / needs-review queues (12-01, PR #2)
  project_log.md             week-by-week log and the initial E1 error analysis
  weekly/                    weekly check notes
notebooks/
  ppe_prototype.ipynb                    E1 training + error analysis (11-19)
  ppe_review.ipynb                       corrected evaluation (11-24, PR #1)
  ppe_review_policy.ipynb                review-queue policy (12-01)
  ppe_adaptive_resolution.ipynb          adaptive re-inference, internal (12-02)
  external_eval_construction_safety_v2.ipynb   external evaluation (12-08)
scripts/                     evaluation code (ppe_eval.py) with tests, adaptive_resolution.py
results/                     tables and figures for each stage
```

## Reproduce

```bash
pip install ultralytics==8.4.215 opencv-python pandas
# internal comparison (needs best.pt and the Construction-PPE folder)
python scripts/adaptive_resolution.py --data <construction-ppe> --weights best.pt
```
Training: YOLO26n from COCO weights, 640 px, 50 epochs, batch 16, seed 0 — 1,397 s on a Tesla T4 (27.9 s/epoch). Weights and datasets are not stored in this repository.

## Limitations
- Internal threshold choice and evaluation used the same 200 validation images.
- Internal timing comes from one run on an unrecorded device; external timing (T4, 5 runs) is not comparable with it.
- The external set has only 35 target boxes; differences under ~6 boxes cannot be resolved.

## Data and licenses
- [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe) (Ultralytics, Nov 2026 release)
- [Construction Safety v2](https://universe.roboflow.com/roboflow-100/construction-safety-gsnvb/dataset/2), Roboflow 100, CC BY 4.0
- Model and training code: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)

---

## 한국어 요약

YOLO26n으로 건설현장 안전모 미착용을 탐지하고, 모델이 **어디서 맨머리를 놓치는지** 분석했습니다. 미탐은 사람이 작게 찍힌 사진에 몰려 있었습니다. 그래서 재학습 없이 **작은 사람이 있는 사진만 1280으로 다시 보는** 적응형 추론을 만들었습니다. 내부 데이터에서는 Recall이 0.592에서 0.676으로 올랐고, 시간은 전체 1280의 절반이었습니다. 하지만 **외부 데이터(Construction Safety v2)에서는 효과가 없었고**, 기존 640이 정확도와 시간 모두 가장 좋았습니다. 이 결과를 논문 2편(내부 성능·시간 비교 / 외부 평가)으로 정리했습니다.

날짜별 작업 기록은 [docs/project_log.md](docs/project_log.md)에 있습니다.
