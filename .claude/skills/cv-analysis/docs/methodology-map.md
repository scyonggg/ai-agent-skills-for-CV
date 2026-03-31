# Methodology Map & Selection Flowchart

This document visualizes the relationships and dependencies between analysis methods in `cv-analysis.md`.

## Analysis Flow (Recommended Order)

```
┌──────────────────────────────────────────────────────┐
│               §0  Collect Context                    │
│     (modality, task, goals, available resources)     │
└───────────────────────┬──────────────────────────────┘
                        │
         ┌──────────────┼──────────────┐
         ▼              ▼              ▼
  ┌───────────┐  ┌───────────┐  ┌───────────┐
  │  Data EDA  │  │Model Eval │  │  Deploy   │
  └─────┬─────┘  └─────┬─────┘  └─────┬─────┘
        │               │               │
        ▼               ▼               ▼
 ┌────────────┐  ┌────────────┐  ┌────────────┐
 │ §1 Pixel   │  │ §6 Metrics │  │ §8 Robust  │
 │ §2 Struct  │  │ §5 Label   │  │ §9 Effic.  │
 │ §3 Feature │  │ §7 Calib.  │  │            │
 │ §4 OOD     │  │            │  │            │
 └──────┬─────┘  └──────┬─────┘  └──────┬─────┘
        │               │               │
        └───────────────┼───────────────┘
                        ▼
             ┌─────────────────┐
             │  §10 Checklist  │
             │ SUMMARY.md gen  │
             └─────────────────┘
```

## Inter-Method Dependencies

Some analyses depend on outputs from other analyses. Use this table to determine execution order.

| Analysis | Prerequisite | Explanation |
|----------|-------------|-------------|
| §3.2 Dimensionality Reduction | §3.1 Feature Extraction | Need embedding vectors to visualize |
| §3.3 FID/MMD/KID | §3.1 Feature Extraction | Feature distribution distance computation |
| §4.2 C2ST | §3.1 Feature Extraction | Feature-based two-sample test |
| §4.3 OOD Scoring | Trained model | Requires model outputs (logits, activations) |
| §5.1 Confident Learning | Trained model | Requires predicted probabilities |
| §5.2 Loss Distribution | Trained model | Requires per-sample loss values |
| §5.3 Slice Analysis | §1 or §2 metadata | Needs metadata to define slice criteria |
| §5.4 XAI | Trained model | Requires model gradients/activations |
| §7 Calibration | Trained model | Requires model confidence outputs |
| §8 Robustness | Trained model | Requires inference on corrupted data |

## Quick Selection by Goal

### "I just received data. I want a general overview."
→ §1.1 → §1.2 → §1.4 → §2 (if annotated) → §4.1

### "Model performance is poor and I don't know why."
→ §5.2 (Loss analysis) → §5.3 (Slice Analysis) → §5.4 (XAI) → §5.1 (Label Quality)

### "Training data and production data look different."
→ §1.2 (Histogram overlay) → §3.1 + §3.3 (Feature distance) → §4.2 (C2ST)

### "Is this model ready for deployment?"
→ §7 (Calibration) → §8 (Robustness) → §9 (Efficiency) → §4.3 (OOD Detection)

### "I need to evaluate a generative model."
→ §6.4 (FID, KID, IS, LPIPS, CLIP Score) → §1.3 (Frequency artifact check)

### "I suspect labeling quality issues."
→ §5.1 (Confident Learning) → §5.2 (Loss Distribution) → §2.4 (Co-occurrence for spurious correlations)
