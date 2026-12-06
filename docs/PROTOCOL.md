# Strict Single-Variable Ablation: Protocol

## Problem statement

A previous comparison (RMAF-YOLO full at 87.99 vs. a newly trained baseline at 87.79, val 442) was **not** a valid ablation: the two weight sets differed in four uncontrolled variables — batch (4 vs 8), lr0 (0.01 vs 0.005), patience (1000 vs 50), and data root path (old machine vs local). The 0.20-point gap could not be attributed to the modules. This study fixes every variable except the module under test and uses common seeds for paired comparison.

## Fixed configuration (the only variable is the model YAML)

| Item | Value |
|---|---|
| data | SAR-AIRcraft-1.0, official split: train 3047 / val 442 / test 879 |
| epochs | 200 |
| batch (physical) | 8 |
| imgsz | 640 |
| optimizer | SGD |
| lr0 | 0.005 |
| lrf / momentum / weight_decay | 0.01 / 0.937 / 0.0005 |
| close_mosaic | 10 |
| patience | 50 |
| workers | 0 (Windows DataLoader memory-leak workaround) |
| seeds | 0, 1, 2 (identical across all three arms) |
| evaluation | conf 0.001, NMS IoU 0.65, imgsz 640, val 442 images |

The three arms differ **only** in the model configuration:

- `baseline` → `yolov10m.yaml` (plain YOLOv10m)
- `dynamicconv` → `yolom+DynamicConv.yaml` (3 × Conv → DynamicConv in backbone)
- `full` → `DynamicConv+BiFormer.yaml` (DynamicConv + 3 × BiLevelRoutingAttention)

### Configuration snapshot md5 (as actually used)

```
cdd9680ccaed95e0b8fe2095354dc07d  DynamicConv+BiFormer.yaml
34094d19e84cdcbce69a4108c76a8c0a  yolom+DynamicConv.yaml
5e4c8240ee7e2b1ed8fcc72b8a7e820f  yolov10m.yaml
```

**Disclosed defect:** the three snapshots declare inconsistent `nc` (2 / 8 / 7). At train time Ultralytics rebuilds the detection head from `data.yaml` (`nc: 7`), so all three arms effectively trained on 7 classes. The `nc` line in each model YAML is a leftover from earlier experiments and does not affect the result; it is retained verbatim so the snapshots match the md5 above. Reproducers should set `nc: 7` consistently to avoid confusion.

## Data provenance and sanitisation

- `results/stats.json` is committed verbatim; its md5 is `5d9fa4b7ca1b4a74e5977f214073b8aa`.
- In `results/metrics.json`, the nine `weight` fields were shortened from absolute local paths to relative paths of the form `runs/<run_name>/weights/best.pt` (e.g. `runs/abl_base_s0/weights/best.pt`). This is the **only** edit made to the released metrics file: all numeric fields (mAP50, mAP75, mAP50-95, P, R) are byte-for-byte unchanged, asserted at release time. The original file's md5 was `c468d842499273ca8b30c3fa7f2e377b`; after path sanitisation it is `d1acce9212d745d0f416b1d67d8b53b6`. Model weights themselves are **not** redistributed.
- Re-running `analysis/analyze.py` on the released `metrics.json` reproduces the committed `stats.json` with maximum absolute difference 0.0 across all fields.

## Statistical analysis

- Pairing unit: for each metric and each seed, the paired difference d = (config A) − (config B) across the three common seeds.
- Test: two-sided paired t-test (`scipy.stats.ttest_rel`), n = 3, dof = 2.
- Effect size: Cohen's dz = mean(d)/std(d) (ddof = 1).
- CI: 95% CI of dz via the non-central t distribution (small-sample exact method). Bootstrap was deliberately abandoned because at n=3 it can resample std(d)≈0 and explode dz to ~1e12.
- Pre-declared gate: fewer than 3 common seeds → refuse to report significance.
- Comparisons: full−baseline, dynamicconv−baseline, full−dynamicconv.

## n = 3 power statement (must accompany any claim)

At n = 3, dof = 2, a two-sided p<0.05 requires |t| > 4.30, i.e. the mean paired difference must exceed ~2.5× its standard deviation. Therefore:
- A large, direction-consistent dz with three agreeing seeds supports reporting "paired difference + effect size + CI", with p as reference.
- A moderate dz will typically give p>0.05; the correct conclusion is **"no significant gain observed"**, never "no gain" or "equivalent".
- More power requires more seeds (≥5).

## Known confound in the full arm

The `full` arm used physical batch 2 while `baseline` and `dynamicconv` used batch 8 (effective batch 64 for all, via gradient accumulation). Batch size affects BatchNorm statistics and gradient noise, so the negative effect observed for `full` cannot be cleanly attributed to BiFormer alone. Eliminating this confound requires re-training the full arm at batch 8 with 3 seeds.
