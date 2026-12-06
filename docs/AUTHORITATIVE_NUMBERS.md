# Authoritative Numbers (single source of truth)

All numbers below were produced under one fixed evaluation protocol (conf 0.001, NMS IoU 0.65, imgsz 640). They supersede any values in the earlier rejected manuscript.

## Evaluation environment

Customised ultralytics 8.1.34 (YOLOv10 fork) + torch 2.13.0+cu126 + RTX 3080 Ti 12 GB.

## Authority weights (val, 442 images / 1962 instances)

| Model | P (%) | R (%) | mAP50 (%) | mAP75 (%) | mAP50-95 (%) |
|---|---|---|---|---|---|
| +DynamicConv (`Dy`, batch 8) | 91.09 | 80.50 | 87.25 | 71.00 | 63.73 |
| RMAF-YOLO full (`Dy+BiF`) | 90.01 | 83.13 | **87.99** | **73.06** | 64.18 |

The earlier manuscript's headline "P 91.0 / mAP50 88.0 / mAP75 73.0" is broadly reproducible on val (P differs by ~1.0). The claimed `+Dy mAP75 = 63.7` was a mislabeled mAP50-95 (63.73); the true `+Dy mAP75 = 71.00`.

## Plain YOLOv10m baseline (re-evaluated, B0)

P 88.32 / R 83.14 / mAP50 **87.79** / mAP75 72.23 / mAP50-95 63.70.
Baseline vs full on val differs by only 0.20 mAP50 — and that comparison is confounded (see PROTOCOL.md), which is why the strict 9-run study was necessary.

## The decisive comparison: strict 9-run study (val)

Means ± sample std over seeds {0,1,2}:

| Arm | mAP50 | mAP75 | mAP50-95 |
|---|---|---|---|
| baseline | 87.66 ± 0.36 | — | — |
| dynamicconv | 88.55 ± 0.57 | — | — |
| full | 86.91 ± 0.88 | — | — |

Paired tests (see `results/stats.json`):

| Metric | Pair | Mean diff | p | dz [95% CI] | Verdict |
|---|---|---|---|---|---|
| mAP50 | dynamicconv − baseline | +0.90 | 0.231 | 0.98 [−0.18, 7.11] | not significant |
| mAP50 | full − baseline | −0.75 | 0.379 | −0.65 [−5.32, 0.72] | not significant (point estimate negative) |
| mAP50 | full − dynamicconv | −1.65 | 0.074 | −2.00 [−13.05, −0.74] | borderline negative, not significant |
| mAP50-95 | full − baseline | −2.22 | 0.043 | −2.68 [−17.22, −1.18] | **significant negative** |
| mAP50-95 | full − dynamicconv | −2.60 | 0.047 | −2.57 [−16.55, −1.11] | **significant negative** |
| mAP50-95 | dynamicconv − baseline | +0.38 | 0.212 | 1.04 [−0.10, 7.45] | not significant |

## Test set (official independent split) — important caveat

Full weights on test 879 images / 2950 instances (640 px):
P 78.19 / R 58.10 / mAP50 **65.34** / mAP75 52.96 / mAP50-95 45.26.

The val→test gap is ~22.7 mAP50 points. This is consistent with the known behaviour of SAR-AIRcraft-1.0 (other groups report 22–25 point val/test gaps), not a bug. Consequence: the 88.0 val number must not be compared against methods reporting test mAP50 (e.g. PGD 90.7). Under matched test protocol the gap is roughly 25 points.

## Computational cost

| Model | Params | GFLOPs (640) | Latency (RTX 3080 Ti) | Layers |
|---|---|---|---|---|
| RMAF-YOLO full | 30.18 M | 126.9 | 21.4 ms/img (~47 FPS) | 456 |
| baseline YOLOv10m | 16.5 M | 63.6 | — | — |

The full model uses ~1.83× parameters and ~2.0× compute for no positive gain and a significant negative effect on mAP50-95.
