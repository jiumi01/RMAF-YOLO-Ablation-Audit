# Mechanistic Hypotheses and Their Falsification Status

This document records the mechanism story that was proposed to explain *why* DynamicConv + BiFormer should help SAR detection, and — critically — what the strict ablation did to that story. It is a **diagnosis**, not a theory: no optimality is claimed for either module under the SAR noise model.

## The proposed mechanism

Two distinct SAR degradation mechanisms were hypothesised to map onto the two modules:

- **H1 — DynamicConv as a signal-dependent filter bank.** Under the coherent imaging model I = σ⁰·n with n~Γ(L, 1/L), the speckle variance scales with the squared local backscatter, Var[I|σ⁰] = (σ⁰)²/L. This is *signal-dependent* noise, unlike the additive Gaussian assumption of optical imagery. A fixed convolution kernel (an LTI filter) cannot be simultaneously optimal in strong smooth clutter (needs heavy smoothing) and around weak aircraft scattering (needs edge preservation). DynamicConv's input-conditional convex combination of K static kernels was proposed as a data-driven approximation of a local adaptive filter bank.
  - **Falsifiable prediction**: as synthetic speckle is increased (ENL L ∈ {1,2,4,8,∞}), DynamicConv's relative gain over baseline should grow monotonically.
  - **Status**: not yet tested (zero-cost inference-only experiment, "E1" in the original plan).

- **H2 — BRA as a structured sparse prior over discrete scatterers.** Aircraft appear as a small set of spatially separated strong scattering centres; dense global attention mixes in clutter-dominated regions. BiFormer's bi-level routing (region-level Top-k selection, then token attention within selected regions) was proposed to raise the target-signal fraction in the aggregated output.
  - **Falsifiable predictions**: target-region routing mass > background; lower attention entropy on target; at equal FLOPs, dense attention degrades no slower than BRA under worsening speckle.
  - **Status**: not yet tested (routing-mask / attention-entropy probes, "E2–E4").

- **H3 — Complementarity.** DynamicConv adapts response *magnitude* locally; BRA adapts *which regions exchange information* globally. Distinct axes ⇒ their combination should yield a super-additive gain in the low-TCR / low-ENL regime.
  - **Falsifiable prediction**: on a TCR × ENL factorial grid, the full model's gain over single modules is largest in the hardest cell; if the interaction term is not significant, only additivity may be claimed.
  - **Status**: **contradicted by the strict ablation.** On mAP50-95, full is significantly *worse* than dynamicconv (−2.60, p=0.047) and than baseline (−2.22, p=0.043). The interaction is negative, not super-additive. The original manuscript's claim of "+9.8 super-additive on AP75" rested on a mislabeled table column (the 63.7 was mAP50-95), so that evidence is void.

## What this means

The mechanism narrative was built to explain a gain that, under controlled testing, did not survive. H1 and H2 remain untested and could still be probed cheaply; H3 is falsified by the data. Anyone citing this work should treat the mechanism story as a **hypothesis register**, not as established explanation.

## Positioning against related work

PGD (IEEE TCSVT 2025, 90.7 mAP50) already established the discreteness/variability narrative with physics-guided supervision (PGSSL + scattering heat maps). This work does not change the supervision signal; it only adapts the detector architecture. With mAP50 88.0 (val) / 65.34 (test), this work does **not** lead on accuracy. Any honest writeup must reposition from "accuracy leadership" to "controlled negative result + mechanism falsification".

## Why publish this at all

Because an uncontrolled positive claim ("we combined two modules and gained points") plus a confounded ablation is the modal failure of applied detection papers. Releasing the controlled negative result with raw numbers, configs, and analysis code makes the record correct and the finding citable. A future paper that claims DynamicConv+BRA helps on SAR now has to reconcile with this evidence.
