# CV Analysis

> Comprehensive methodology reference for Computer Vision data analysis, model evaluation, OOD detection, label quality, and deployment readiness.

## Overview

A practical reference skill for CV Researchers/Engineers to diagnose data, evaluate models, and interpret performance. Designed for AI Agents to read and execute context-appropriate analysis workflows.

## Coverage

| § | Area | Key Topics |
|---|------|------------|
| §1 | Pixel-Level Analysis | Pixel stats, Color Histogram, Frequency Domain, IQA |
| §2 | Structural Analysis | Object size/ratio, Spatial distribution, Co-occurrence, Annotation stats |
| §3 | Feature-Level Analysis | Foundation Model embeddings (DINOv3, SAM3, etc.), Dim. reduction, Distribution distance |
| §4 | Distribution Shift & OOD | Class imbalance, Covariate Shift, OOD Scoring |
| §5 | Label Quality & XAI | Confident Learning, Loss analysis, Slice Analysis, Attribution Maps |
| §6 | Evaluation Metrics | Classification, Detection, Segmentation, Generation metrics |
| §7 | Calibration & Uncertainty | ECE, Temperature Scaling, MC Dropout, Conformal Prediction |
| §8 | Robustness | ImageNet-C/P/R/A, Adversarial, Shape/Texture Bias |
| §9 | Efficiency | FLOPs, Latency, Throughput, Pareto Frontier |
| §10 | Checklist | Collection → Annotation → Training → Deployment stage gates |

## Usage

**Claude Code:** Add to your project's `CLAUDE.md`:

```markdown
For CV analysis tasks, read `skills/cv-analysis-guide/cv-analysis.md` and follow §0.
```

**claude.ai:** Upload `cv-analysis.md` to Project Knowledge.

## Files

```
cv-analysis/
├── README.md
├── cv-analysis.md              # Main skill document
├── docs/methodology-map.md           # Method relationships & quick selection
└── examples/CLAUDE.md.example        # Integration examples
```

## Version

- v1.0.0 — Initial release
