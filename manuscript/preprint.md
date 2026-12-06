# A Strict Single-Variable Ablation Audit of RMAF-YOLO for SAR Aircraft Detection: No Significant Accuracy Gain and a Negative Effect on Localisation Quality

**Authors:** Longgang Wang, Yuanxun Ning, Xiaojing Hou, Guoqiang Wang, Chuanfeng Li, Nianfeng Shi
**Affiliation:** Luoyang Institute of Science and Technology, Luoyang, China
**Preprint · December 2026 ·** Data and code: [GitHub repository]

> **Note to readers.** This is a negative-result preprint. It audits a previously submitted method (RMAF-YOLO) with a controlled experiment and reports that the method's central empirical claim does not survive. All numbers are reproduced from committed data files; no value in this manuscript is hand-filled.

---

## Abstract

RMAF-YOLO (YOLOv10m augmented with DynamicConv and Bi-Level Routing Attention, BRA) was proposed for aircraft detection in synthetic aperture radar (SAR) imagery, with a reported mean average precision (mAP50) of 88.0 and claims of state-of-the-art performance. Because the original module comparison confounded four training variables, we conducted a strict single-variable ablation: three configurations (baseline, +DynamicConv, +DynamicConv+BRA) trained with identical data, hyperparameters, and seeds (0, 1, 2), giving nine runs, and evaluated under a fixed protocol. Paired statistical tests on common seeds show that the full RMAF configuration yields **no significant improvement in mAP50** over the plain baseline (mean paired difference −0.75, p = 0.379) or over DynamicConv alone (−1.65, p = 0.074); its point estimate is negative. On the stricter localisation metric mAP50-95, the full configuration is **significantly worse** than both the baseline (−2.22, p = 0.043, Cohen's dz = −2.68) and DynamicConv alone (−2.60, p = 0.047, dz = −2.57). DynamicConv alone trends positive on mAP50 (+0.90) but is not significant. We further show that the earlier headline number is a validation-set result and falls to 65.34 mAP50 on the official test set, a gap consistent with the dataset's known domain shift. We conclude that the evidence does not support an accuracy benefit from the RMAF module, document the confounds and the low statistical power (n = 3), and release all raw data, configurations, and analysis code. This work is presented as a reproducible negative result and a case study in why module-combination claims require controlled, multi-seed, protocol-aligned testing.

**Keywords:** SAR aircraft detection, YOLOv10, ablation study, paired statistical test, negative result, reproducibility, DynamicConv, bi-level routing attention

---

## 1. Introduction

Deep-learning detectors are routinely improved by inserting attention or dynamic-convolution modules into a backbone and reporting the resulting accuracy change on a benchmark. RMAF-YOLO followed this pattern for SAR aircraft detection: it combined DynamicConv (input-conditional convolution kernels) in the backbone with BiFormer's bi-level routing attention (BRA) in the neck of YOLOv10m, and reported mAP50 = 88.0 on SAR-AIRcraft-1.0 together with a claim of outperforming several state-of-the-art methods.

Two features of the original evidence motivated this audit. First, the comparison attributed a small accuracy difference (87.99 vs 87.79 mAP50) to the modules even though the two weight sets differed in batch size, initial learning rate, patience, and data root path — four uncontrolled variables, any of which could account for a sub-point difference. Second, the reported ablation used single-run accuracy deltas with no measure of run-to-run variance, so it could not distinguish a real module effect from seed noise.

This paper asks a narrow question: **does the RMAF module produce an accuracy gain that survives a controlled, multi-seed, paired comparison?** We answer it with a pre-registered design in which only the model configuration varies, and with paired statistical tests appropriate to the small number of seeds. Our contribution is not a new detector. It is (i) a clean experimental test of an existing claim, (ii) a negative result made citable and reproducible, and (iii) a documented illustration of how easily uncontrolled module comparisons can mislead.

---

## 2. Method Under Audit

RMAF-YOLO is built on YOLOv10m. Two modifications are attributed to the method:

- **DynamicConv** replaces three standard convolutions in the backbone with input-conditional convolutions. For an input x, the effective kernel is a convex combination W(x) = Σ_k π_k(x) W_k, with weights π_k(x) produced by a gated pooling-and-MLP branch. The intent is content-adaptive filtering.
- **Bi-Level Routing Attention (BRA)**, from BiFormer, is inserted at three scales in the neck. It first selects, per query region, the top-k most relevant key regions at coarse resolution, then performs token-level attention only within those regions, plus a local-context branch. The intent is structured-sparse global interaction.

The remaining components (C2f, C2fCIB, SCDown, SPPF, PSA) are native YOLOv10 modules and are not contributions of RMAF-YOLO. An earlier draft counted BiFormer and BRA as two separate innovations; BRA is the core mechanism of BiFormer and they are treated as one contribution here.

---

## 3. Experimental Design

### 3.1 Controlled ablation

Three configurations were trained with all variables except the model held fixed:

| Configuration | Model YAML | Difference |
|---|---|---|
| baseline | `yolov10m.yaml` | none |
| dynamicconv | `yolom+DynamicConv.yaml` | 3 × Conv → DynamicConv |
| full | `DynamicConv+BiFormer.yaml` | DynamicConv + 3 × BRA |

Fixed settings: SAR-AIRcraft-1.0 official split (train 3047 / val 442 / test 879 images), 200 epochs, batch 8, imgsz 640, SGD, lr0 0.005, lrf 0.01, momentum 0.937, weight decay 0.0005, close_mosaic 10, patience 50, workers 0, default augmentations. Seeds were {0, 1, 2}, identical across arms. Evaluation used conf 0.001, NMS IoU 0.65, imgsz 640, on the 442-image validation set. This yields 9 (configuration, seed) runs.

Configuration snapshots are committed with md5 checksums; see `docs/PROTOCOL.md`.

### 3.2 Statistical analysis

Pairing is by seed: for a metric and a pair of configurations (A, B), the paired difference is d_s = A_s − B_s over the three common seeds. We apply a two-sided paired t-test (`scipy.stats.ttest_rel`, n = 3, dof = 2), report Cohen's dz = mean(d)/std(d) (ddof = 1), and compute the 95% confidence interval of dz by the non-central t distribution. A pre-declared gate refuses significance claims below three common seeds. Comparisons: full−baseline, dynamicconv−baseline, full−dynamicconv; metrics: mAP50 (primary), mAP75 and mAP50-95 (secondary).

### 3.3 Limitations of the design (stated before results)

- **Low power.** At n = 3, dof = 2, two-sided p < 0.05 requires |t| > 4.30. A non-significant result therefore supports only "no significant gain observed", not "no gain" or "equivalence".
- **Residual confound.** The full arm was trained at physical batch 2, while baseline and dynamicconv used batch 8 (effective batch 64 for all). Batch size affects BatchNorm statistics and optimisation noise, so a negative effect for full cannot be attributed solely to BRA.
- **Validation set.** All nine runs are evaluated on val; the authoritative test-set behaviour is discussed separately in Section 4.3.

---

## 4. Results

### 4.1 Per-run metrics

Table 1 lists mAP50 for all nine runs.

| Configuration | seed 0 | seed 1 | seed 2 | mean ± std |
|---|---|---|---|---|
| baseline | 87.79 | 87.93 | 87.25 | 87.66 ± 0.36 |
| dynamicconv | 88.15 | 88.31 | 89.20 | 88.55 ± 0.57 |
| full | 87.37 | 85.89 | 87.46 | 86.91 ± 0.88 |

Table 2. Per-run mAP50/mAP75/mAP50-95 are in `results/metrics.json`.

### 4.2 Paired tests

Table 2. Paired comparisons on common seeds (n = 3). dz[C1,C2] is the 95% CI of Cohen's dz via the non-central t method; ΔCI is the 95% t-interval of the mean difference.

| Metric | Comparison | Δ (point) | t | p | dz | dz 95% CI | Δ 95% CI |
|---|---|---|---|---|---|---|---|
| mAP50 | dynamicconv − baseline | +0.90 | 1.702 | 0.231 | 0.98 | [−0.18, 7.11] | [−1.37, 3.16] |
| mAP50 | full − baseline | −0.75 | −1.119 | 0.379 | −0.65 | [−5.32, 0.72] | [−3.63, 2.13] |
| mAP50 | full − dynamicconv | −1.65 | −3.461 | 0.074 | −2.00 | [−13.05, −0.74] | [−3.69, 0.40] |
| mAP50-95 | dynamicconv − baseline | +0.38 | 1.809 | 0.212 | 1.04 | [−0.10, 7.45] | [−0.52, 1.28] |
| mAP50-95 | full − baseline | −2.22 | −4.646 | **0.043** | −2.68 | [−17.22, −1.18] | [−4.27, −0.16] |
| mAP50-95 | full − dynamicconv | −2.60 | −4.457 | **0.047** | −2.57 | [−16.55, −1.11] | [−5.10, −0.09] |

(full mAP75 comparisons were non-significant; complete nine-row table in `results/stats.json`.)

Reading of Table 2: on the primary metric mAP50, no comparison reaches significance, and the full configuration's point estimates are negative. On mAP50-95, the full configuration is significantly worse than both alternatives. The wide dz intervals reflect genuine uncertainty at n = 3, not a computational artifact. Because the full arm also changed batch size, the negative localisation effect cannot be uniquely assigned to BRA.

### 4.3 Validation-to-test gap

Under the same protocol, the full weights score 87.99 mAP50 on val (442 images) but 65.34 mAP50 on the official test split (879 images) — a 22.65-point drop, accompanied by recall falling from 83.13 to 58.10. This magnitude is consistent with published observations on SAR-AIRcraft-1.0 (other groups report 22–25 point val/test gaps) and is not an evaluation bug. Consequently the originally reported 88.0 (val) is not comparable to methods reporting test mAP50, such as PGD (90.7, test, 1024 px, with additional self-supervised data). Under a matched test protocol the gap to such methods is approximately 25 points, not the ~2.7 points implied by mixing val and test numbers.

### 4.4 Computational cost

The full model uses 30.18 M parameters and 126.9 GFLOPs at 640 px (≈21.4 ms/image on an RTX 3080 Ti), versus 16.5 M parameters and 63.6 GFLOPs for the YOLOv10m baseline — roughly 1.83× the parameters and 2.0× the compute, for no positive accuracy gain and a significant negative effect on mAP50-95.

---

## 5. Discussion

### 5.1 What the mechanism story predicted, and what happened

The original rationale was that DynamicConv and BRA address two distinct SAR degradations: signal-dependent speckle (locally adaptive filtering) and discrete scattering centres with low target-to-clutter ratio (structured-sparse global attention). Three falsifiable hypotheses were attached to this story (H1: DynamicConv's gain grows as speckle worsens; H2: BRA routing concentrates on target regions; H3: the two modules are complementary, giving a super-additive gain on the hardest cases). The strict ablation bears on H3 directly: rather than a super-additive gain, the full configuration is significantly worse than DynamicConv alone on mAP50-95. The earlier claimed "+9.8 super-additive on AP75" was computed from a mislabeled table entry (the value 63.7 was mAP50-95, not AP75) and is void. H1 and H2 remain untested; cheap inference-only probes (synthetic-ENL sweeps, routing-mass and attention-entropy statistics) could still evaluate them, but they can no longer be used to justify a gain that was not observed.

### 5.2 Why might the full model be worse?

We do not claim a definitive mechanism. Two candidate factors are consistent with the data: (i) the three-scale BRA insertion may disrupt localisation by routing across scales in a way that loses fine scattering structure, which would primarily hurt high-IoU metrics such as mAP50-95; and (ii) the full arm's smaller physical batch (2 vs 8) alters BatchNorm statistics and optimisation noise. Because these are confounded, we deliberately do not attribute the effect to BRA alone. Resolving it requires re-training the full arm at batch 8 with matched seeds.

### 5.3 Relation to prior work

PGD (IEEE TCSVT 2025) established the physics-guided narrative for SAR aircraft detection using self-supervised scattering heat maps, reporting 90.7 mAP50 under test/1024-px protocols. WSF-YOLO (Remote Sensing 2026) and SAERFDnet (2025) report higher mAP50 still. RMAF-YOLO does not lead on accuracy under any aligned protocol. Its defensible contribution is the controlled audit and the negative result, not a new state of the art.

---

## 6. Limitations

1. **Three seeds only.** The study can detect large effects but not small ones; several comparisons are underpowered. Non-significant mAP50 results must be read as "no significant gain observed", not equivalence.
2. **Confound in the full arm** (physical batch 2 vs 8). The negative effect is not cleanly attributable to BRA.
3. **No test-set ablation.** The nine-run study is on val; the test-set number is reported for the final weights only. A full test-set ablation is future work.
4. **Single dataset.** SAR-AIRcraft-1.0 only; generalisation to other SAR datasets is untested.
5. **Mechanism hypotheses H1/H2 untested.** The falsification experiments were not run; the mechanism narrative remains a hypothesis register.

---

## 7. Conclusion

We audited the central empirical claim of RMAF-YOLO with a controlled, single-variable, multi-seed paired experiment. The full RMAF configuration showed no significant mAP50 gain (point estimate negative) and a significant degradation in mAP50-95 relative to both the plain YOLOv10m baseline and DynamicConv alone. DynamicConv by itself produced a positive but non-significant mAP50 trend. The originally reported 88.0 mAP50 is a validation result that does not transfer to the official test set (65.34). We conclude that the available evidence does not support an accuracy benefit from the RMAF module, and that claims of module-combination gains require controlled, protocol-aligned, multi-seed testing. By releasing the raw metrics, configurations, and analysis code, we make this negative result verifiable and citable.

---

## Data and Code Availability

All data and code supporting this preprint are publicly available in the companion repository: raw per-run metrics (`results/metrics.json`), paired statistics (`results/stats.json`), the exact analysis script (`analysis/analyze.py`), model configuration snapshots with md5 checksums (`configs/`), and protocol/number documentation (`docs/`). The dataset (SAR-AIRcraft-1.0) is publicly available from its original providers; this work redistributes no dataset images or model weights.

## References

1. Wang et al., "Aircraft Detection in SAR Imagery Using RMAF-YOLO: A Multi-Scale Attention and Dynamic Convolution Approach," submitted to IEEE Access (Access-2025-25497), decision 2025 — method under audit.
2. Wang et al., "AMDC-YOLO," ICCCS 2025, Chengdu — earlier conference version.
3. Li et al., "BiFormer: Vision Transformer with Bi-Level Routing Attention," CVPR 2023.
4. Wang et al., "DynamicConv / Dynamic Convolution: Attention over Convolution Kernels," CVPR 2020.
5. Wang et al., "YOLOv10: Real-Time End-to-End Object Detection," NeurIPS 2024.
6. Sun et al., "SAR-AIRcraft-1.0: A High-Resolution SAR Aircraft Detection Dataset," (dataset reference).
7. PGD-YOLOv8, IEEE TCSVT 2025 — physics-guided detector, 90.7 mAP50 (test, 1024 px).
8. WSF-YOLO, Remote Sensing 2026, 18(18) — 95.6 mAP50.
9. SAERFDnet, Journal of Electronic Measurement and Instrumentation 2025 — 96.3 mAP50.

*(Reference list to be completed with full bibliographic details before any formal submission. This preprint deliberately avoids claiming completeness it does not have.)*
