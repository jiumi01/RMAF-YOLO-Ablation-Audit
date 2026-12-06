# RMAF-YOLO Ablation Audit

> **A strict single-variable audit of RMAF-YOLO for SAR aircraft detection — and a negative result.**

This repository releases the complete, reproducible evidence behind a controlled ablation study of **RMAF-YOLO** (YOLOv10m + DynamicConv + Bi-Level Routing Attention) on the public **SAR-AIRcraft-1.0** dataset. The study was designed to test whether the method's claimed accuracy gains survive a proper single-variable, multi-seed, paired protocol.

**Headline finding:** under a fixed-protocol, common-seed paired design (3 configurations × 3 seeds, 9 runs), the full RMAF module shows **no statistically significant gain on mAP50** (point estimate negative) and a **significant *negative* effect on mAP50-95** relative to both the baseline and the DynamicConv-only arm. DynamicConv alone trends positive but is not significant. This is a negative result, released openly so that it is citable and cannot be silently lost.

---

## What is released

| Path | Content |
|---|---|
| `results/metrics.json` | Raw mAP50 / mAP75 / mAP50-95 / P / R for all 9 (configuration, seed) runs |
| `results/stats.json` | Paired t-tests, Cohen's dz, and 95% CIs (non-central t method) |
| `analysis/analyze.py` | The exact statistic script that regenerates `stats.json` from `metrics.json` (parameterised, no hard-coded paths) |
| `configs/*.yaml` | The three model configuration snapshots actually used (md5 recorded in `docs/PROTOCOL.md`) |
| `docs/` | Evaluation protocol, authoritative numbers, mechanism hypotheses, and audit notes |
| `manuscript/` | A preprint writing up the negative result (Markdown) |

## Quick start — reproduce the statistics

```bash
pip install numpy scipy
python analysis/analyze.py --metrics results/metrics.json --out results/stats.json
```

Expected: 9 common-seed pairs, `max_abs_diff = 0` against the committed `stats.json`.

## Protocol (summary)

- **Data**: SAR-AIRcraft-1.0, official split (train 3047 / val 442 / test 879 images). Metrics here are on **val**.
- **Fixed across arms**: data, 200 epochs, batch 8, imgsz 640, SGD, lr0 0.005, patience 50, close_mosaic 10, all default augmentations.
- **Only variable**: model configuration (baseline / +DynamicConv / +DynamicConv+BiFormer).
- **Seeds**: 0, 1, 2, identical across arms (pairing requirement).
- **Evaluation**: conf 0.001, NMS IoU 0.65, imgsz 640.
- **Statistics**: paired t-test on common seeds (n=3, dof=2); Cohen's dz with 95% CI via the non-central t distribution.

Full details, including honest limitations, are in `docs/PROTOCOL.md` and the preprint.

## Honest limitations

1. **n = 3** → statistical power is very low (dof = 2; two-sided p<0.05 needs |t|>4.30). The correct statement is "no significant gain observed", **not** "no gain" or "equivalent". The dz confidence intervals are wide, and that width is genuine uncertainty.
2. **full arm used physical batch 2** while baseline/dynamicconv used batch 8 (effective batch 64 for all). This is a confound — the negative effect cannot be cleanly attributed to BiFormer alone.
3. **val, not test**: the authoritative test-set number is materially lower (see `docs/AUTHORITATIVE_NUMBERS.md`). val→test generalisation gap is large on this dataset.
4. **Configuration snapshots have inconsistent `nc`** (2 / 8 / 7). Ultralytics overrides this with `data.yaml`'s `nc: 7` at train time, so all three arms trained on 7 classes; this is a configuration-hygiene defect, disclosed rather than hidden.

## Why release a negative result?

Because "we combined two modules and gained a few points" is the default failure mode of applied deep-learning papers. A controlled test that finds no gain — released with raw numbers, configs, and the exact analysis code — is more useful to the community than an unreplicated positive claim. See the preprint for the full argument.

## License

- Code and data tables: **CC BY 4.0** (see `LICENSE`).
- Model configuration YAMLs are derived from Ultralytics YOLOv10 (AGPL-3.0); original header retained. Refer to Ultralytics for the upstream license.

## Citation

```bibtex
@misc{wang2026rmafablationaudit,
  title  = {A Strict Single-Variable Ablation Audit of RMAF-YOLO for SAR Aircraft Detection:
            No Significant Gain and a Negative Effect on Localisation Quality},
  author = {Wang, Longgang and Ning, Yuanxun and Hou, Xiaojing and Wang, Guoqiang
            and Li, Chuanfeng and Shi, Nianfeng},
  year   = {2026},
  note   = {Negative-result preprint; data and code at this repository}
}
```
