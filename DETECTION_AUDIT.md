# A–D plan conformance audit

This audit uses the **final agreed plan**, including the user's changes:
A uses six ImageNet backbones, five seeds (42–46), 30 epochs, common 224 input,
real oversampling, no animal masks, and both images and map comparison numbers.

| Requirement | Implementation / audit result |
|---|---|
| Reuse existing branches without changing legacy training | Six adapters imported; legacy CLI/defaults unchanged; existing tests retained |
| Nine fixed backbones, new binary and eight-class linear heads | Both tasks implemented; eval-mode frozen weights/buffers; backbone state equality now checked across tasks and seeds |
| Identical splits/pairs and no train/test leakage | Manifest/file/pixel checks; no automatic split creation; prepared asset hashes |
| Training real:AI exposures 3:1, retain AI pool | Shared exposure list; every AI once; explicit failure instead of silently dropping excess unique reals |
| D trains only on unique training reals | Separate real-only dataset, separate head; generated images retained for evaluation |
| Validation-only epoch/threshold selection | Exact Macro-F1 threshold search, deterministic ties, no test input in selection; optimized search tested against exhaustive search |
| Common 24 pairs / 96 images, fixed before scoring | Complete-pair/animal/source checks plus frozen protocol hash; post-training sample changes rejected |
| Performance and E linkage | Stable image/pair IDs, probabilities, labels, outcome types, counts and ratios; true animal class mapping retained |
| Generator detection comparisons share real pool | Each generated source combined with same real set; D source accuracies use disjoint source sets |
| Metadata-only before/after baseline | Train-only preprocessing/fitting, same exposures, validation threshold, hashes checked for both representations |
| Seeds and paired uncertainty | Mean/sample SD, animal-stratified pair bootstrap (2,000), paired difference CI, exact McNemar with Holm; independence caveat retained |
| C: Occlusion and CAM | Mean/blur occlusion (32/16), original predicted class target, signed raw arrays, independent CAM gradient route |
| C: perturbation check and four outcome cases | Equal-area random-pixel comparison (100), explicit real-correct/AI-correct/two-error labels |
| D: compare tasks on the same fixed model/image | Reuses C detection map; true animal target; Spearman/top-positive-20% IoU; constant/insufficient-positive maps yield reasoned nulls |
| Reproducible report | Exact manifest/protocol snapshots, environment, weights/feature provenance, CSV/PNG/NPZ/JSON/HTML/ZIP, checksums and stale-input checks |

## Corrections made during audit

- Locked sample/exposure protocol against changes after training, not just image
  files; checked exact complete-pair sample composition.
- Added source manifest/asset checks to the metadata baseline and comparison
  input checks to export; avoids silently mixing unrelated results.
- Removed arbitrary IoU for constant maps; preserved missing-value reasons.
- Added outcome labels, explicit evaluation prevalence/ratio, subgroup error-rate
  mean/SDs and D's real/generated-source accuracy summaries.
- Added exact protocol/manifest snapshots, class mappings, effective geometry and
  train unique/exposure counts to run provenance. Made text outputs UTF-8.
- CPU-only augmentation RNG seeding no longer resets the CUDA RNG as a side effect.
- Unsupported weight provenance is labeled unconfirmed rather than asserting Seen.

## External validation still required

- Uploaded dataset/splits were validated at main commit `12ffbd4`: 742 complete
  pairs / 2,968 RGB JPEGs; actual preparation and common-sample selection passed.
  One-epoch CPU smoke checks are not final research performance.
- Published SDXL checkpoint strict loading and exact pre-classifier feature parity
  were verified. All three B architectures and CAM tensor layouts were exercised.
  Official DRCT and CLIP checkpoints were subsequently downloaded and loaded.
  The DRCT release digest is now pinned in the config; its features matched the
  full contrastive wrapper reconstructed with timm 1.0.11. Old timm 0.6.12
  executable parity was not tested.
- Target Python 3.11 / torch 2.3.1 / torchvision 0.18.1 has now been tested
  directly using Python 3.11.18 and CPU wheels with the pinned NumPy/sklearn/scipy
  versions. All 34 tests completed (32 passed, two legacy real-data checks skipped).
  B adapter feature extraction and CAM paths also ran on that stack. Actual-server
  CUDA execution is still unverified.
- Exact McNemar assumes independent images; paired bootstrap intervals account
  for pair clustering. Mask-based animal-region claims are intentionally absent.

## Approved extension: generator-specific probes

The mixed experiment is retained. Three additional binary detection conditions
train/validate with real + one generator and evaluate on the common full test set.
Conditions have independent thresholds, fixed 3:1 exposure lists and explicit
training-size records. The D head is trained once per backbone/seed and reused.
Train-generator × evaluation-generator CSV/JSON/HTML matrices and all-condition
explanations are connected to evaluation/report export. Backward compatibility
is maintained for configs/checkpoints without a condition field (mixed).
Regression checks cover train/validation source isolation, ratio, checkpoint and
prediction labels, held-out-generator evaluation, shared D head, matrix supports,
metadata baselines and all-condition galleries. Training-size matching is not
part of this extension; generator diversity effects must not be inferred from
the mixed-versus-single comparison alone.

## Uploaded-dataset format compatibility

The organized manifest is accepted without rewriting it: generator→source,
valid→val, missing image_id→<source>_<pair_id>. Existing IDs and extra metadata
are preserved; labels and simultaneous source/generator aliases must agree.
A shared reader normalizes CLI inspection/preparation, training, explanations
and original/prepared metadata baselines. UTF-8 BOM is accepted. Regression
checks cover stable IDs across row order/preparation, unchanged input CSV,
retained metadata, baseline linkage, conflicting labels/aliases, empty explicit
IDs, duplicate generated IDs and pair split leakage. The completed real collection was subsequently validated; see DETECTION_VALIDATION.md.

## PyTorch 2.3.1 compatibility confirmation

The shared requirements retain torch==2.3.1 and torchvision==0.18.1; the guide now
covers existing installations and the official CPU/cu118/cu121 wheel options.
An isolated Python 3.11 environment was created without replacing the system
Python, and the complete pinned experiment dependencies resolved successfully.
The detection-torch231 CI workflow installs the target versions explicitly,
checks their base versions (allowing CPU/CUDA local suffixes), and runs the
regression/end-to-end suite. Workflow execution in GitHub awaits a future push;
this audit records local execution, not a remote CI run.
