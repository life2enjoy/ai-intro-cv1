# 환경·실제 데이터 점검 기록

점검일: 2026-11-09 (UTC). 데이터 기준: `origin/main`의
`12ffbd493a9d2c45628152c7a1e2a7b04d8de3ce` (2,977개 업로드 파일 완료).
이 기록은 실행 준비와 1 epoch 점검에 관한 것이며, 본 실험의 최종 성능 보고서가 아닙니다.

## 실행 환경

| 항목 | 검증한 값 |
|---|---|
| Python | 3.11.18 |
| PyTorch | 2.3.1+cpu |
| torchvision | 0.18.1+cpu |
| NumPy / Pillow | 1.24.4 / 10.4.0 |
| scikit-learn / scipy | 1.5.2 / 1.14.1 |
| timm | 1.0.11 |
| CLIP 소스 | d05afc436d78f1c48dc0dbf8e5980a9d471f35f6 |
| 의존성 검사 | 설치된 43개 패키지 호환성 검사 통과 |
| 자동 테스트 | 전체 34개 중 32개 통과, 1차 과제 annotation.csv 전용 2개 제외 |

추가로 최종 체크포인트 복원 시 학습 시드와 deterministic 설정을 재적용하도록
맞췄고, 관련 12개 탐지 테스트도 다시 통과했습니다. GitHub Actions 설정은
Python 3.11·PyTorch 2.3.1 CPU 조합을 고정합니다. CUDA 실행은 이 점검에 포함되지 않습니다.

## 데이터셋

- 실제 이미지 2,968장, 완전한 4장 묶음 742개.
- real / SD v1.4 / SDXL / FLUX 각 742장.
- train 2,072장(518짝), valid 456장(114짝), test 440장(110짝).
- 전 파일 RGB JPEG. 누락·목록 밖 이미지·해상도 메타데이터 불일치 0개.
- 실제 이미지 용량 525,244,504 bytes로 제공된 dataset_stats.json과 일치.
- 바이트가 같은 파일 묶음 0개. 전체 이미지 디코드 및 split 간 동일 픽셀 검사 통과.
- 같은 pair_id의 출처 4종과 animal/split 대응 검증 통과.
- 평가 동물마다 12–15짝이 있어, 동물별 3짝을 고정 선정할 수 있음.
- 공통 표본 96장: 동물별 12장, real/SD14/SDXL/FLUX별 24장.
- generator/source, valid/val 및 자동 image_id 호환성 확인. 원본 CSV·JPEG는 수정하지 않음.

## 학습 노출과 검증 분리

| 탐지 학습 조건 | 고유 실사 | 고유 AI | epoch당 실사 노출 | epoch당 AI 노출 | 검증 실사/AI |
|---|---:|---:|---:|---:|---:|
| mixed | 518 | 1,554 | 4,662 | 1,554 | 114 / 342 |
| sd14 | 518 | 518 | 1,554 | 518 | 114 / 114 |
| sdxl | 518 | 518 | 1,554 | 518 | 114 / 114 |
| flux | 518 | 518 | 1,554 | 518 | 114 / 114 |

생성 모델별 조건은 해당 생성 모델과 실사만 검증에 사용하고, 최종 평가에서는
동일한 440장 전체를 사용합니다. D의 동물 8종 분류기는 고유 학습 실사 518장으로
한 번 학습하며 네 탐지 조건이 공유합니다.

## 모델과 가중치

- A 백본 6종과 B 백본 3종: 실제 전처리 입력에서 특징 차원 및 CAM 경로 검증 통과.
  이 9종 구조 검사는 임의 초기화로 실행했습니다.
- ImageNet ResNet-18 공식 가중치: 실제 데이터 점검 학습에 사용.
- SDXL Detector 공식 best.pth: 전체 구조의 strict loading과 분류기 직전 특징 일치 확인.
  SHA256: `0b331ec7c34b7c4deacfe4d0ba0d2abdf87e18316b7348848f0be23eb21ef1c4`.
- DRCT ConvNeXt-Base 공식 sdv14 파일: strict loading 및 timm 1.0.11로 재구성한
  전체 contrastive wrapper와 특징 일치 확인. timm 0.6.12 실행 결과와의 비교는 아님.
  SHA256: `d3de0fe494bf345cb165334741cc2bc18bed62c3b858bc090ee406bd41d13861`.
  ModelScope revision: `ba2d7a24fa10a4731ffdc0dcea1ed99bcefc5ec9`.
  ZIP 내부 파일: `pretrained/DRCT-2M/sdv14/convnext_base_in22k_224_drct_amp_crop/14_acc0.9996.pth`.
- OpenAI CLIP ViT-L/14 공식 가중치: 다운로드 체크섬 검증 및 실제 로딩/768차원 출력 확인.

DRCT와 SDXL의 검증된 SHA는 all_models.json에 반영했습니다. 이 서버에서는 두 파일을
weights/에, CLIP과 ImageNet 가중치를 프레임워크 캐시에 준비했습니다. 이 대용량 파일은
Git에 넣지 않으므로 다른 실행 서버에서는 가이드대로 별도 준비해야 합니다.

## 실제 데이터 실행 점검

재현 설정: `configs/detection/smoke_resnet18.json`.
공식 ImageNet ResNet-18, 시드 42, 각 1 epoch, 전체 제공 split을 사용했습니다.

- mixed / sd14 / sdxl / flux 탐지 분류기 4개와 실사 동물 분류기 1개 학습·최종 평가 완료.
- 업로드 JPEG와 전처리 PNG의 파일 정보 기준선도 네 조건씩 실행 완료.
- 저장 모델 재평가: 분류기 5개의 예측 CSV가 각각 440행이며 학습 직후 출력과 바이트 단위로 일치.
- 통계/행렬: 3개 모델군(ResNet-18·원본 기준선·통일본 기준선) × 4개 학습 조건 × 3개 평가 생성 모델 = 36행 생성.
  모든 생성 모델별 비교의 support는 동일 실사 110장 + 해당 생성본 110장.
  기본값인 짝 bootstrap 2,000회, McNemar/Holm 및 D 요약까지 실행.
- 실제 공통 표본의 real_bear_026 / flux_bear_026에서 mixed 및 sd14 탐지 모델의
  평균/흐림 Occlusion, 동물 과제 Occlusion, Grad-CAM, 지도 비교 및 random-pixel 가림 계산 확인.
  이는 2사례 실행 점검이며, 96장 전체 C·D 분석을 완료했다는 뜻은 아님.
- CSV/HTML/PNG/NPZ/JSON을 포함한 ZIP 생성과 입력 일치·체크섬 확인 완료.
  로컬 결과: reports/validation_20261109_resnet18.zip (3,213,262 bytes).
  가중치·가상환경·전처리 이미지·이 점검 출력은 Git 커밋에서 제외.

이 결과는 30 epoch·시드 42–46·9개 백본의 본 실험을 대신하지 않습니다.
파일 정보 기준선에도 잔여 구분 신호가 있으므로, 본 실험 결과에서도 기준선과 함께
해석해야 합니다. 원본 측 기준선은 업로드된 JPEG 기준이며, audit에만 기록된 과거 PNG
파일을 직접 평가한 것은 아닙니다.
