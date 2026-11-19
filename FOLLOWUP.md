# 후속 실험 실행 안내

기준: `a4548d2`에서 시작한 `ai-detection-followup`. 기존 A·B 실행과 결과는 유지합니다. 패키지는 추가하지 않습니다. Python 3.10.12, torch 2.3.1+cu121, torchvision 0.18.1+cu121, NumPy 1.24.4 및 기존 고정 requirements를 사용합니다. 설치는 DETECTION.md를 따릅니다. A는 Python 3.10.12, B는 3.11.18에서 학습했으므로 두 원본 provenance를 보존합니다.

## 1. 준비

한 RTX 3090 서버에 다음 자료를 모으세요. 가중치가 없는 GitHub 경량 결과만으로는 실행할 수 없습니다.

- 저장소의 prepared/: PNG 2,968장, manifest, protocol, SHA256SUMS.
- 원본 runs/ad_A_v1, runs/ad_B_v1: 225개 best.pt와 각 run의 config, manifest, protocol, provenance, conditions.
- 당시 .cache/ad_A_v1.json, .cache/ad_B_v1.json. 각 run/config.json과 내용이 같아야 합니다.
- 팀의 전체 결과 A·B: 각각 runs/ 및 explanations/ 하위의 CSV, JSON, NPZ가 필요합니다.
- A 학습자의 dirty 코드 상태 확인 기록: JSON의 confirmed가 true이고 actual_code_description에 실제 변경 내용/확인 근거를 기록해야 합니다. 확인 없이 true로 작성하지 마세요.

학습 설정, 시드, 임계값, 표본은 수정하지 않습니다. 기준 실행 20장은 전체 manifest의 첫 20장(현재 train)이며 본 성능 평가는 test 440장, 본 지도 분석은 protocol의 96장입니다.

```bash
python -m pip check
python -m unittest discover -s tests -v
sha256sum -c prepared/SHA256SUMS
sha256sum -c configs/followup/SHA256SUMS
git status --porcelain
```

마지막 명령은 출력이 없어야 합니다. 코드를 수정했다면 커밋한 뒤 실행하세요. 출력은 runs/ 아래에 둡니다. 출력 폴더가 이미 있으면 재사용하지 않고 중단합니다.

## 2. 입력 경로 설정

아래는 bash 예시입니다. 경로와 장치만 실제 위치로 바꾸세요. 경로 배열을 사용해 공백도 처리합니다.

```bash
COMMON=(--prepared "$PWD/prepared"
  --run-a /data/runs/ad_A_v1 --run-b /data/runs/ad_B_v1
  --config-a /data/config/ad_A_v1.json --config-b /data/config/ad_B_v1.json
  --permutations "$PWD/configs/followup/permutations.npz"
  --device cuda:0)
mkdir -p runs/followup
set -o pipefail
python -m ai_detection.followup preflight "${COMMON[@]}" \
  --report-a /data/reports/ad_A_v1 --report-b /data/reports/ad_B_v1 \
  --training-code-record /data/training_code_review.json \
  --output runs/followup/preflight 2>&1 | tee runs/followup/preflight.log
GATE=(--preflight "$PWD/runs/followup/preflight/verified.json")
```

preflight가 성공하면 verified.json의 passed가 true입니다. 재평가 CSV가 기존 파일과 바이트 단위로 다르거나 원본 자료가 부족하면 중단하고 팀에 전달하세요. 임계값이나 설정을 바꿔 통과시키지 마세요.

## 3. 예시 확인과 기준 재현

```bash
python -m ai_detection.followup examples "${COMMON[@]}" "${GATE[@]}" \
  --output runs/followup/examples
python -m ai_detection.followup reference "${COMMON[@]}" "${GATE[@]}" \
  --output runs/followup/reference_local 2>&1 | tee runs/followup/reference.log
python -m ai_detection.followup verify-reference --prepared "$PWD/prepared" \
  --reference /data/developer_reference --candidate runs/followup/reference_local \
  --output runs/followup/reference_verification
CHECK=(--reference-check "$PWD/runs/followup/reference_verification/reference_check.json")
```

examples/index.html에서 한 짝의 모든 조작을 팀이 확인합니다. 개발자는 reference 명령으로 기준 결과를 먼저 생성해 전달해야 합니다. 원본 체크포인트 없이 만든 모형 결과를 기준으로 사용하지 않습니다.

reference_check.json의 passed가 true여야 본 실행이 가능합니다. 배열·이미지별 점수 오차는 1e-5, 집계 지표는 소수점 넷째 자리까지 비교합니다. 커밋, 환경 또는 입력이 바뀌면 검증을 다시 합니다.

## 4. 본 실행

```bash
python -m ai_detection.followup task1 "${COMMON[@]}" "${GATE[@]}" "${CHECK[@]}" \
  --output runs/followup/task1 2>&1 | tee runs/followup/task1.log
python -m ai_detection.followup task2 "${COMMON[@]}" "${GATE[@]}" "${CHECK[@]}" \
  --output runs/followup/task2 2>&1 | tee runs/followup/task2.log
python -m ai_detection.followup task3 "${COMMON[@]}" "${GATE[@]}" "${CHECK[@]}" \
  --task1-results runs/followup/task1 \
  --output runs/followup/task3 2>&1 | tee runs/followup/task3.log
python -m ai_detection.followup task4 "${COMMON[@]}" "${GATE[@]}" "${CHECK[@]}" \
  --output runs/followup/task4 2>&1 | tee runs/followup/task4.log
```

작업 4는 독립적으로 실행할 수 있습니다. seed 42 실행 후 diagnostics.json의 특징·손실 검사가 실패하면 다음 시드를 진행하지 않습니다. 보정하지 말고 팀에 알리세요. 이 손실은 고정된 학습 이미지/노출 목록에 평가 전처리를 적용한 초기 및 best 모델의 교차엔트로피이며, epoch별 증강 학습 손실과 구분합니다.

- 작업 1: 모델 9 × 조건 4 × 96장 = 3,456개 이미지 결과. 확률·로짓 NPZ/JSON/PNG 및 HTML. 기존 확률 지도와 허용 오차 내 일치를 검사합니다.
- 작업 2: 원본 포함 조건 90개 × 440장 × 9모델 × 5시드 = 1,782,000개 예측 행. 칸 지도 3,456개 결과 묶음.
- 작업 3: 원본 포함 σ 조건 7개, 138,600개 예측 행. 흐림 지도 864개 결과 묶음.
- 작업 4: 시드별 독립 run 5개, 탐지 30개·동물 30개 분류기. per_seed/summary/bootstrap/diagnostics 결과.

시드·순열 표준편차는 ddof=1입니다. 유지율은 전체 평가에 계산하며 하위 집단 성능은 별도로 제공합니다. 정의되지 않는 비율은 null로 기록하고 음수나 1 초과 값을 보정하지 않습니다. 제거 검증의 난수는 커밋된 파일의 시드를 읽고 선택 개수 k에 맞춰 생성합니다.

소요 시간은 실제 GPU 기준 실행 전에는 확정할 수 없습니다. reference 실행 로그의 시간을 측정한 뒤 평가·지도·학습을 나눠 추정하세요. 지도 제거 검증과 2,000회 부트스트랩 때문에 단순 forward 시간만으로 예상하면 안 됩니다. 배치를 줄이거나 조건을 생략해 시간을 맞추지 마세요.

기존 명령도 기본 확률 동작을 유지합니다. `python -m ai_detection explain ... --score both` 또는 `--score logit`을 지정하면 기존 확률 이름을 유지하면서 `_logit` 배열·통계와 두 줄 그림을 추가합니다. 정식 후속 실험은 위의 `followup task1` 명령을 사용해야 고정 시드 파일·배치 32·제거 검증·기준 검사까지 적용됩니다.

## 5. 전달

각 작업이 예외 없이 종료되고 예상 행/지도 수, diagnostics, provenance를 확인하세요. 실행 로그를 모으고 reference_check.json을 handoff 루트에 복사하세요. 예를 들어 아래처럼 결과와 로그를 모읍니다(대상 폴더는 새로 만드세요).

```bash
mkdir /data/handoff
cp -a runs/followup/task1 runs/followup/task2 runs/followup/task3 runs/followup/task4 /data/handoff/
cp runs/followup/reference_verification/reference_check.json /data/handoff/
cp runs/followup/*.log /data/handoff/
cat runs/followup/preflight.log runs/followup/reference.log runs/followup/task1.log runs/followup/task2.log runs/followup/task3.log runs/followup/task4.log > /data/handoff/execution.log
```

 handoff 루트에는 task1/…task4/ 결과와 execution.log가 있어야 합니다.

```bash
python -m ai_detection.followup package --prepared "$PWD/prepared" \
  --candidate /data/handoff --permutations configs/followup/permutations.npz \
  --output /data/followup_results.zip
```

필수 결과가 빠지면 패키징이 실패합니다. ZIP은 best.pt와 weights/를 제외하며, 순열과 SHA256SUMS를 포함합니다. 사용한 커밋 해시는 각 provenance에 기록됩니다. 최종 ZIP과 실행 커밋을 팀에 전달하세요.

기준 비교는 작업 1–4의 전체 기준 산출물을 검사한 뒤 실행합니다. 부분 실행 결과는 승인하지 않습니다. reference_check.json에는 파일별 실제 maximum_absolute_error를 기록합니다. ZIP 생성도 지도별 JSON·PNG·NPZ, HTML, 예측의 고유 이미지·조건 조합, 집계 CSV/JSON, 학습 기록과 진단 결과를 검사하며 파일이 빠지면 중단합니다.
