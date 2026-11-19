# AI 생성 이미지 탐지 실험

현재 후속 실험 실행 브랜치는 **`ai-detection-followup`**입니다. 실험자 한 명이 학습된 A·B 모델 9종을 한 서버에 모아 실행합니다.

| 하려는 일 | 따라갈 문서 | 환경·브랜치 |
|---|---|---|
| **학습이 끝난 A·B를 이용해 후속 작업 1–4 실행** | **[FOLLOWUP.md — 준비부터 최종 ZIP까지](FOLLOWUP.md)** | Python **3.10.12**, torch **2.3.1+cu121**, `ai-detection-followup` |
| 기존 A·B 학습부터 두 사람이 나누어 재실행 | [기존 A·B 실행 가이드](DETECTION_AB_RUNBOOK.md) | 기존 학습 환경·설정 유지. 후속 실험 준비에 이 절차를 다시 실행할 필요 없음 |
| 모델·데이터·통계 구현 참고 | [DETECTION.md](DETECTION.md) | 기존 A–D 기술 문서 |
| 1차 동물 분류 과제 | [LEGACY_ANIMAL_TRAINING.md](LEGACY_ANIMAL_TRAINING.md) | 1차 과제 전용 |

## 후속 실험에서 실행할 것

| 작업 | 대상 | 학습 여부 |
|---|---|---|
| 1. C 재실행 | 9종 × 탐지 학습 조건 4개, 시드 42, 고정 96장. 확률·로짓 지도 및 제거 검증 | 없음 |
| 2. 패치 재구성 | 9종, mixed, 시드 42–46. 440장 평가와 시드 42의 칸 지도 | 없음 |
| 3. 가우시안 필터 | 9종, mixed, 시드 42–46. 440장 평가와 σ=1·2 지도 | 없음 |
| 4. 무작위 Backbone | ImageNet 구조 6종, mixed, 시드 42–46 | 고정 무작위 Backbone의 탐지·동물 선형 분류기만 학습 |

**순서:** 입력·환경 확인 → 원본 예측 재현 → 조작 예시 확인 → 개발자 기준 결과 재현 → 작업 1 → 작업 2·3 → 작업 4 → 결과 ZIP.
작업 4는 다른 본 작업과 독립적으로 실행할 수 있습니다. 지도는 학습 후 자동 생성되지 않으며, 작업별 명령이 평가·지도·집계를 수행합니다.

## 시작 전 꼭 확보할 자료

- 저장소의 고정 `prepared/`와 순열 파일. 다시 전처리하거나 순열을 재생성하지 않습니다.
- 학습 서버의 **원본** `runs/ad_A_v1`, `runs/ad_B_v1`: 225개 `best.pt`와 최상위 설정·프로토콜·provenance.
- 학습 당시 `.cache/ad_A_v1.json`, `.cache/ad_B_v1.json`.
- 팀의 **전체** A·B 결과: 원래 예측 CSV와 지도 JSON·NPZ. GitHub 경량 결과에는 가중치·NPZ가 없습니다.
- A의 미커밋 학습 코드 상태에 대한 학습자의 확인 기록.
- **최종 실행 커밋과 같은 커밋으로 개발자가 생성한 기준 결과**. 자체 결과를 자기 자신과 비교해 승인하면 안 됩니다.

자료가 부족하면 본 실행을 시작하지 말고 [후속 가이드의 준비 목록](FOLLOWUP.md#1-준비)을 확인하세요.
현재 저장소의 CPU 테스트는 통과했지만, 실제 A·B 체크포인트와 GPU를 이용한 개발자 기준 결과는 별도 확보·생성이 필요합니다.

```bash
git clone --branch ai-detection-followup https://github.com/life2enjoy/ai-intro-cv1.git
cd ai-intro-cv1
git rev-parse HEAD
git status --porcelain
```

이후 환경 설치와 모든 실행 명령은 **[FOLLOWUP.md](FOLLOWUP.md)**를 위에서 아래로 따르세요. 코드·입력·환경을 중간에 변경하면 재현 검증부터 다시 해야 합니다.
