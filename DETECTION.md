# AI image detection A–D

For the November follow-up experiments use [FOLLOWUP.md](FOLLOWUP.md), including its Python 3.10.12 / CUDA 12.1 environment and single-operator procedure. The setup below documents the original A–D workflow.

Target execution environment: **Python 3.11, PyTorch 2.3.1, torchvision 0.18.1**.
NumPy is pinned to 1.24.4; install the complete requirements before running,
including when torch is already installed. Keep the NumPy 1.x pin with this
PyTorch stack. Existing animal_training commands/defaults are unchanged.

If the execution server already has torch 2.3.1 and matching torchvision 0.18.1,
use its activated environment and install the remaining pinned requirements.
Do not upgrade torch to run this project. Matching local versions such as
2.3.1+cu121, 2.3.1+cu118 or 2.3.1+cpu satisfy the torch==2.3.1 requirement.

```bash
python -m pip install -r requirements-detection-models.txt
python -m pip check
python -c "import sys,torch,torchvision,numpy; print(sys.version,torch.__version__,torchvision.__version__,numpy.__version__)"
python -m unittest discover -s tests -v
```

For a fresh isolated environment, choose the appropriate wheel source first:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
# Choose ONE of the following commands for that server.
# CUDA 12.1 build:
python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
# CUDA 11.8 build:
# python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu118
# CPU build:
# python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-detection-models.txt
python -m pip check
```

These pairings follow the [official PyTorch 2.3.1 installation table](https://pytorch.org/get-started/previous-versions/).
TorchAudio is not used. Select the CUDA build for the execution server; neither
a local CUDA toolkit reinstall nor a move to newer PyTorch is required by this code.

Compatibility was exercised locally with **Python 3.11.18, torch 2.3.1+cpu,
torchvision 0.18.1+cpu, NumPy 1.24.4, sklearn 1.5.2 and scipy 1.14.1**:
34 tests ran, 32 passed and two legacy real-dataset integration checks were
skipped. The suite includes organized-manifest preparation, generator-specific
training, evaluation, explanations, metadata baselines, statistics and export.
All three B adapter architectures and their CAM paths also ran on this stack.
Earlier development used Python 3.14/torch 2.9.1; that is no longer the only
compatibility evidence. CUDA execution on the actual server still needs its
smoke check. The detection-torch231 GitHub Actions workflow keeps CPU tests on
the target Python/PyTorch pair when the branch is pushed.

## Input and preparation

Canonical CSV columns: `image_id,pair_id,path,split,animal,source`.
The uploaded organized-dataset format is also accepted directly:
`pair_id,path,split,animal,generator,label,...`. No source CSV editing is needed.
`generator` is normalized to `source`; `valid` becomes `val`. When the image_id
column is absent, IDs are deterministically generated as `<source>_<pair_id>`
(e.g. `real_bear_001`, `flux_bear_001`). Existing image IDs are preserved; an
explicit but empty ID is rejected. Both aliases may coexist only if they agree.
If label exists, it must match real/ai according to the source. UTF-8 with or
without BOM is supported. Extra columns are preserved.
Paths are relative to the manifest; split is train/val/test (or valid). Sources are
`real,sd14,sdxl,flux`. Animals follow the fixed existing order:
dog, cat, deer, fox, bear, rabbit, squirrel, wolf.

Each source image gets a unique image_id; real + three generated versions
share a pair_id. Provide the intended splits; the implementation never re-splits.
Preparation requires three complete test pairs per animal. It freezes 24 pairs,
96 IDs, and a shared exposure list with real:AI = 3:1. AI appears once; real is
repeated. Counts are saved in protocol.json. D trains on unique real images only.

```bash
python -m ai_detection inspect --manifest raw/manifest.csv
python -m ai_detection prepare --manifest raw/manifest.csv --output prepared
```

For the repository's uploaded dataset, use:

```bash
python -m ai_detection inspect --manifest dataset/manifest.csv
python -m ai_detection prepare --manifest dataset/manifest.csv --output prepared
```

The same reader is used for original metadata baselines. Prepared manifests
retain the generated ID, source and normalized split, so IDs are identical
before/after preparation and in later predictions. Preserved width/height and
orientation columns describe the original files, not the new 224×224 crop.
Source files are not rewritten.

Preparation applies EXIF orientation, RGB conversion, shorter-edge 256 bilinear
resize, central 224 crop, and lossless PNG storage without source metadata.
Evaluation applies no second crop. Training uses common RandomResizedCrop and
horizontal flipping; normalization follows each backbone. Pixel/file leakage,
invalid IDs, split-crossing pairs and modified prepared assets are rejected.

## Models and checkpoints

A uses the six existing **ImageNet** feature extractors. It is not evidence of
features changed by animal training. Use `configs/detection/imagenet.json` for A,
or `configs/detection/all_models.json` for all nine backbones.
Set manifest/device paths in the config for the execution server.

B dependencies are isolated in requirements-detection-models.txt. SDXL and DRCT
require local checkpoint paths and SHA256 values. Missing/mismatched/incompatible
weights fail; there is no fallback to random or ImageNet weights.

- SDXL: [published best.pth](https://huggingface.co/ash12321/sdxl-detector-resnet50/tree/7cf3d3c882abbe51719835bce13fc37e9189d4ba).
  Download that revision's `best.pth` into `weights/sdxl/best.pth`.
  The config contains its verified SHA256. Full original classifier keys are
  validated, then the whole classifier is replaced with a 2048-feature output.
  Compiled/DataParallel wrapper prefixes are normalized explicitly.
- DRCT: [official release instructions](https://github.com/beibuwandeluori/DRCT)
  link to [pretrained.zip](https://modelscope.cn/datasets/BokingChen/DRCT-2M/files).
  Extract `pretrained/DRCT-2M/sdv14/convnext_base_in22k_224_drct_amp_crop/14_acc0.9996.pth`
  into `weights/drct/14_acc0.9996.pth`. Its verified SHA256 is already in the
  config: `d3de0fe494bf345cb165334741cc2bc18bed62c3b858bc090ee406bd41d13861`. The learned 1024-wide embedding is preserved;
  only the final binary fc is removed. The original used timm 0.6.12; this adapter
  uses timm 1.0.11 with strict key/shape loading. The published DRCT checkpoint
  was downloaded from ModelScope revision `ba2d7a24fa10a4731ffdc0dcea1ed99bcefc5ec9`
  and passed strict loading and feature parity against the complete contrastive
  wrapper reconstructed with timm 1.0.11. This is not a numerical comparison
  against running the old timm 0.6.12 executable.
- CLIP: official OpenAI ViT-L/14 weights download through the pinned CLIP
  package. Its 768-wide visual projection is used without additional L2
  normalization. First use needs outbound network or a populated cache.

```bash
python -m ai_detection weights --checkpoint weights/drct/14_acc0.9996.pth
```

SDXL Detector–SDXL is marked seen only for the verified published digest.
DRCT–SD1.4 is marked seen for the verified official sdv14 digest. Custom or
unverified compatible checkpoints remain unconfirmed. Other detector/generator
combinations remain unconfirmed. This describes past
backbone training, not the current probe: mixed probes train on all three
generators, while each individual-generator probe trains on its selected source.

## Training, evaluation, explanations

```bash
python -m ai_detection train --config configs/detection/all_models.json --output runs/first
python -m ai_detection evaluate --config configs/detection/all_models.json --run-dir runs/first --output reevaluated/first
python -m ai_detection explain --config configs/detection/all_models.json --run-dir runs/first --output explanations/first
```

Defaults are Adam 0.001, batch 32, 30 epochs, seeds 42–46, frozen backbone,
no class weights/scheduler, new Linear(D,2) and Linear(D,8). Validation alone
selects epoch and detection Macro-F1 threshold; earliest epoch wins ties.
Threshold ties prefer closest to 0.5, then the smaller value. Test thresholds
are reused unchanged for subgroups. AI is positive. Each run saves best.pt,
history.json, predictions.csv, metrics.json and backbone.json.

Explanation uses representative seed 42 and fixed test IDs. It restores weights
from saved run files without downloading initial weights. C uses the original
threshold-selected class probability as a fixed target. D uses true animal-class
probability and requires identical backbone states across tasks.

Occlusion: patch 32, stride 16; per-input channel mean and Gaussian blur
(kernel 31, sigma 8). NPZ files retain signed maps and per-patch drops.
PNG overlays show positive contributions with independent per-panel color scales.
Grad-CAM uses the configured CNN map or pre-attention transformer patch tokens;
backbone weights remain frozen while activation/input gradients are enabled.

Outputs include original/mean-occlusion/blur-occlusion/animal-task/Grad-CAM PNG,
NPZ arrays, per-image JSON, and HTML. Statistics include method/task Spearman,
positive top-20%-pixel IoU, and important-pixel versus 100 equal-area random-pixel
masks. Constant maps and insufficient positive pixels yield null with reasons.
There are no animal segmentation masks or animal-region contribution statistics.
Maps indicate perturbation/gradient contributions, not gaze or causal proof.

## File metadata baseline and paired statistics

```bash
python -m ai_detection baseline --manifest prepared/manifest.csv --output runs/first/metadata_after
python -m ai_detection baseline --manifest raw/manifest.csv --protocol prepared/protocol.json --output runs/first/metadata_before
python -m ai_detection compare --run-dir runs/first --output comparison/first
```

The baseline uses only byte size, width, height, format and JPEG quantization
mean/std plus missingness indicators. It never uses filenames/IDs/image pixels.
Imputation, scaling, one-hot encoding and logistic fitting use training only;
the same 3:1 exposure list is used. Threshold uses validation only. Original
files are optional: omit metadata_before if unavailable and document that fact.

Comparison rejects mismatched IDs/labels and unequal seed sets. It saves seed
means/sample SDs, overall representative-seed animal-stratified pair-bootstrap
95% intervals (2,000 draws), paired accuracy-difference intervals, exact McNemar
and Holm-adjusted p-values. McNemar treats images as independent; use paired
bootstrap intervals to account for within-pair dependence. Subgroup means/SDs
are included. Baseline seed variation can be zero because logistic fitting is
deterministic for these settings; it is not independent data uncertainty.

## Portable report

```bash
python -m ai_detection export --run-dir runs/first --comparison comparison/first --explanations explanations/first --output reports/first
```

Open reports/first/index.html. It contains all-seed performance tables and
per-image cross-model galleries. reports/first.zip contains tables, predictions,
provenance, maps and figures plus checksums; weight files are excluded.
Image and pair IDs remain available for later human-study linkage.
A data/CPU smoke validation on the uploaded dataset is recorded in
[DETECTION_VALIDATION.md](DETECTION_VALIDATION.md). The reproducible one-epoch
configuration is configs/detection/smoke_resnet18.json; it is not a final research
configuration. Output directories are never overwritten. Long runs currently do not support
resume: keep completed results and use a fresh output path with a narrowed
model/seed config for a retry, then assemble complete matching seed sets before
comparison. Smoke outputs are execution diagnostics, not final research results. Final
reporting requires the complete 30-epoch/5-seed experiment on the execution server.

## Plan conformance audit

See DETECTION_AUDIT.md for the plan-to-implementation checklist. Frozen protocol
and prepared image hashes are checked again during evaluation/explanation;
changing sample IDs after training is rejected. Original metadata baselines
also verify their source manifest/image hashes. Constant maps have neither
Spearman nor top-area IoU; top-area ties on nonconstant maps use stable pixel
order. Prediction tables contain four detection outcome categories and support
counts, AI fraction and real:AI ratio. D accuracies are aggregated separately
by real/generated source in animal_summary.json. Export refuses stale comparison
inputs or explanations belonging to another run.

## Per-generator training and cross-generator generalization

Both shipped configs now explicitly enable:

```json
"training_conditions": ["mixed", "sd14", "sdxl", "flux"]
```

Older/minimal configs without this key keep mixed-only behavior. This is still
binary real/AI detection, not four-class source classification.

For each backbone/seed, training creates four detection heads and **one** animal
head. Conditions use the same real training pool and split IDs. Mixed uses the
frozen original exposures; individual conditions use every selected-generator
AI once and repeat real images to 3:1. Lists are generated once with seed 42,
shared across backbones/training seeds, saved in conditions.json and per-task
condition.json, and protected by provenance hashes. If a selected generator has
too few AIs to retain the entire real pool at 3:1, preflight fails explicitly.
No other generator's images participate in an individual condition's train or
validation selection. Each condition learns its own validation threshold and
checkpoint. All conditions predict the same **full** final test set; thresholds
are not retuned per evaluation generator.

Paths preserve legacy mixed results:

```
<model>/seed_42/detection/           # mixed
<model>/seed_42/detection_sd14/
<model>/seed_42/detection_sdxl/
<model>/seed_42/detection_flux/
<model>/seed_42/animal/              # shared D head, trained once
```

Predictions/checkpoints carry training_condition. Evaluation restores all stored
conditions. Explanation compares each condition on the same fixed sample and
reuses the shared animal head; individual galleries use `<model>__train_sd14`
and corresponding names. Initial backbone state equality is required across
conditions as well as tasks/seeds.

Compare additionally saves generator_matrix.csv/json: a 3×3 individual-training
versus evaluation-generator grid, plus the mixed reference row, per backbone.
HTML shows the same grid for AUROC/AP; CSV also has Macro F1, both error rates,
seed SDs, common real/AI test support and training unique/exposure counts.
Probe-training inclusion is separate from historical backbone Seen status.
Mixed has more training AI images: these results alone do **not** isolate a
causal diversity benefit. A matched-training-size experiment is not included.
Paired model comparisons are computed within each training condition, and
between conditions of the same backbone; unrelated cross-condition/backbone
pairs are omitted. Holm correction covers all reported pair tests.

Metadata baselines can also run all four conditions:

```bash
python -m ai_detection baseline --manifest prepared/manifest.csv --output runs/first/metadata_after --training-conditions mixed sd14 sdxl flux
```

With all nine backbones/five seeds: 180 detection fits + 45 animal fits = 225.
The three individual conditions add 135 fits relative to the old 90-fit design.
For a smaller run, narrow training_conditions/models/seeds explicitly. Comparison
requires matching seed sets among the models/conditions supplied.
