# 전체 데이터셋

원본의 이미지 **2,968장**과 **742개 비교 묶음**을 모두 담은 정리본입니다. JPEG 파일은 원본 그대로이며, 모델별 이미지 목록 4개를 `manifest.csv` 하나로 합쳤습니다.

```text
dataset_full_organized/
├── manifest.csv
├── images/
│   ├── real/<animal>/<pair_id>.jpg
│   ├── flux/<animal>/<pair_id>.jpg
│   ├── sd14/<animal>/<pair_id>.jpg
│   └── sdxl/<animal>/<pair_id>.jpg
├── dataset_stats.json
├── README.md
└── audit/
    ├── excluded_common_742.csv
    ├── flux/
    └── sd14/
```

## 이미지 불러오기

`manifest.csv`는 UTF-8 CSV이며, `path`는 manifest가 있는 폴더 기준의 상대 경로입니다. 서버에서 이미지와 목록을 제공하려면 `images/`와 `manifest.csv`를 함께 둡니다.

- `pair_id`가 같은 네 행이 하나의 비교 묶음입니다. 개별 이미지는 `(pair_id, generator)`로 식별합니다.
- `generator`는 `real`, `flux`, `sd14`, `sdxl`입니다. `label`은 `real` 또는 `ai`, `animal`은 동물 종류입니다.
- `split`은 `train`, `valid`, `test`입니다. 원본의 분할을 유지했으며, 모델이나 분할별로 불러올 때 CSV에서 필터링합니다.
- `orientation`, `width`, `height`는 원본 manifest의 이미지 방향과 픽셀 크기입니다.
- 원본으로 역추적하려면 `generator`의 원본 폴더에서 `path`의 `images/` 접두사를 뺀 경로를 찾으면 됩니다.

```python
import csv
from pathlib import Path

root = Path("dataset_full_organized")
with (root / "manifest.csv").open(encoding="utf-8", newline="") as handle:
    valid_flux_paths = [
        root / row["path"]
        for row in csv.DictReader(handle)
        if row["split"] == "valid" and row["generator"] == "flux"
    ]
```

## 원본 규모

| 원본 폴더 | 이미지 수 | 원본 전체 용량 | train | valid | test |
| --- | ---: | ---: | ---: | ---: | ---: |
| REAL_dataset_742 | 742 | 156.84 MB | 518 | 114 | 110 |
| FLUX_dataset_742 | 742 | 115.62 MB | 518 | 114 | 110 |
| SD14_dataset_742 | 742 | 156.44 MB | 518 | 114 | 110 |
| SDXL_dataset_742 | 742 | 96.93 MB | 518 | 114 | 110 |
| 합계 | 2,968 | 525.83 MB | 2,072 | 456 | 440 |

원본 전체 용량은 이미지, CSV, JSON 파일의 합계입니다. 정확한 바이트 수와 동물·분할·방향별 개수는 `dataset_stats.json`에 있습니다.

## 생성·검수 기록

`audit/`는 생성 과정과 제외 사유를 확인할 때 쓰는 자료입니다.

- `excluded_common_742.csv`는 원본의 네 복사본이 바이트 단위로 같아 한 개만 두었습니다.
- `flux/excluded_flux.csv`와 `sd14/excluded_ai_images.csv`는 모델별 제외 기록입니다.
- `flux/metadata.csv`와 `flux/run_info.json`은 생성 시도 기록과 실행 설정입니다. `flux/flux_png_info.csv`는 생성 당시 PNG의 크기와 용량입니다. 생성 기록의 PNG 경로는 당시 작업 경로이며, 이 정리본에서 제공하는 이미지는 manifest가 가리키는 JPEG입니다.
