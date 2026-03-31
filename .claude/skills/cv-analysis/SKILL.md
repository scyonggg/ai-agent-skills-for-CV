---
name: cv-analysis
description: >
  Comprehensive methodology reference for Computer Vision data analysis (EDA),
  model training/evaluation, Distribution Shift/OOD detection, label quality
  verification, calibration, robustness testing, and deployment readiness.
  Intended for AI/ML Researchers and Engineers working with visual data.
  Consult this skill whenever a CV-related analysis request comes in: image/video
  EDA, data quality audit, evaluation metrics, OOD detection, XAI, distribution
  shift, calibration, robustness, error analysis, or efficiency benchmarking.
---

# Computer Vision Data & Model Analysis Guide

> A systematic reference covering analysis techniques used across the full CV pipeline:
> **Data → Training → Evaluation → Deployment**.
> Each section is self-contained and can be referenced independently.

---

## 0. Interactive Methodology Selection Workflow

This guide covers a broad range of analysis methods. Not every method applies to every situation. **Before starting any analysis, always identify the user's context and filter to applicable methods only.**

### 0.1 Context Questions

When receiving an analysis request, ask the following. Skip any item already clear from the conversation.

#### Q1. Data Modality
- **Image** (still images)
- **Video** (sequences / clips)
- **3D** (point clouds, meshes, NeRF, etc.)
- **Medical Imaging** (CT, MRI, X-ray, histopathology, etc.)
- **Satellite / Aerial** (remote sensing)

#### Q2. Task Type
- **Classification**
- **Object Detection**
- **Semantic / Instance / Panoptic Segmentation**
- **Image Generation / Reconstruction**
- **Retrieval / Similarity Search**
- **Other** (user specifies)

#### Q3. Analysis Goal (multi-select)
- **Data EDA** (distribution, quality, bias diagnosis)
- **Model Performance Evaluation** (metrics, error analysis)
- **Distribution Shift / OOD Detection**
- **Label Quality Verification** (mislabel detection)
- **Model Interpretability** (XAI, attribution)
- **Calibration & Uncertainty**
- **Robustness Evaluation** (corruption, adversarial)
- **Efficiency / Deployment Readiness**

#### Q4. Available Resources
- **Trained model**: yes / no — No model → Model-centric analyses (§5, §7) are unavailable
- **Annotations**: yes (bbox, mask, label) / no — No annotations → Parts of §2, §5.1 are unavailable
- **Two datasets to compare** (train vs. inference, etc.) / single dataset — Single → Distribution shift comparisons are unavailable
- **GPU available** / CPU only — CPU only → Large foundation model inference (§3.1) is impractical

### 0.2 Method Filtering Matrix

Use this matrix to **exclude inapplicable methods** based on user responses.

| Condition | Excluded Methods | Reason |
|-----------|-----------------|--------|
| Modality = Image (still) | V-JEPA embeddings, video-only analyses | No temporal axis |
| Modality = Video | Some pixel-level stats (need frame sampling strategy) | Must define sampling before applying |
| Modality = 3D | Color Histogram, Frequency Domain, all IQA | 2D pixel-based methods don't apply directly |
| Modality = Medical Imaging | General NR-IQA (BRISQUE, NIQE) | Based on natural scene statistics; unsuitable for medical images |
| No trained model | All of §5 (Confident Learning, Loss Distribution, XAI), §7 (Calibration), §4.3 OOD Scoring (MSP, Energy, etc.) | Require model outputs (logits, loss, activations) |
| No annotations | §2.1–2.5 (object/mask-based spatial analysis), §5.1 (Confident Learning), Co-occurrence Matrix | Require bbox/mask/label information |
| Single dataset | Distribution shift comparisons (§1.2 overlay, §3.3 FID/MMD, §4.2 C2ST) | No comparison target |
| No GPU | Large foundation model feature extraction (DINOv3, SAM3, etc.) | Inference cost impractical on CPU |
| Task = Generation | §6.1–6.3 (Classification/Detection/Segmentation metrics) | Task mismatch |
| Task = Classification | §6.2–6.3 (Detection/Segmentation metrics), bbox/mask spatial analysis | Task mismatch |

### 0.3 Execution Procedure

1. **Collect context:** Ask Q1–Q4. Confirm any items already inferred from conversation.
2. **Filter methods:** Apply the §0.2 matrix to exclude inapplicable methods.
3. **Present recommendations:** Briefly describe applicable methods by section; let the user choose which analyses to run.
4. **Run analyses:** Refer to §1–§10 for detailed instructions on selected methods.
5. **Save results:** Follow §0.4 directory structure and generate a summary document.

### 0.4 Output Directory Structure & Summary Document

All analysis outputs must be **organized systematically**.

#### Directory Naming Rules

- **2-digit numeric prefix:** `01_`, `02_`, ... in execution order.
- **Suffix:** Descriptive `snake_case` name indicating the method applied.
- **Only create directories for selected analyses.** Number sequentially based on what was actually run.

#### Full Directory Example (all analyses)

```
cv-analysis-results/
├── 01_pixel_statistics/
├── 02_color_histogram/
├── 03_frequency_analysis/
├── 04_image_quality/
├── 05_object_size_distribution/
├── 06_aspect_ratio/
├── 07_spatial_heatmap/
├── 08_co_occurrence/
├── 09_annotation_stats/
├── 10_feature_embedding/
├── 11_distribution_distance/
├── 12_class_imbalance/
├── 13_covariate_shift/
├── 14_ood_detection/
├── 15_label_quality/
├── 16_loss_analysis/
├── 17_slice_analysis/
├── 18_attribution_maps/
├── 19_evaluation_metrics/
├── 20_calibration/
├── 21_robustness/
├── 22_efficiency/
└── SUMMARY.md
```

#### Partial Selection Example

If the user selects only §1.1, §2.3, and §4.3:

```
cv-analysis-results/
├── 01_pixel_statistics/
├── 02_spatial_heatmap/
├── 03_ood_detection/
└── SUMMARY.md
```

#### SUMMARY.md Template

Generate this file after all analyses complete:

```markdown
# CV Analysis Summary

## Overview
- **Dataset:** [name, size, source]
- **Modality:** [Image / Video / Medical / ...]
- **Task:** [Classification / Detection / ...]
- **Date:** [YYYY-MM-DD]
- **Analyses Performed:** [list of selected analyses]

## Results

### 01. [Analysis Name]
- **Key Findings:** 1–3 line summary. Lead with the most critical insight.
- **Key Metrics:** Core numeric values
- **Output Files:** `01_xxx/filename`
- **Recommended Actions:** (if any)

### 02. [Analysis Name]
- ...

## Overall Recommendations
1. [Most urgent action]
2. [Second priority]
3. ...

## Excluded Analyses
- [Analysis Name]: [Reason] (e.g., "OOD Detection: no trained model available")
```

---

## 1. Pixel-Level & Low-Level Analysis

Analyze the raw physical properties and statistics of images at the pixel level.

### 1.1 Per-Pixel & Per-Image Statistics

- **Descriptive statistics:** Mean, Std, Min, Max, Median, Percentiles (p1, p5, p95, p99). Identify extreme values to guide preprocessing (clipping, normalization).
- **Image-level characteristics:** Brightness, Contrast (RMS Contrast), Saturation, Color Temperature, Gamma.
- **Inter-channel correlation:** Compute Pearson Correlation between RGB channels to detect color bias. Example: R-channel dominance in infrared camera data.

### 1.2 Color Histogram Distribution

- **Per-channel histograms:** Visualize pixel value distributions for each RGB or HSV channel.
- **Train/Inference overlay:** Superimpose histograms from two datasets to visually inspect distribution alignment.
- **Quantitative distance metrics:**
  - **Wasserstein Distance (Earth Mover's Distance):** Minimum transport cost between histograms. Sensitive to subtle domain shifts.
  - **KL Divergence (D_KL):** Asymmetric. Measures information loss from P to Q. Requires smoothing when one side approaches zero.
  - **Jensen-Shannon Divergence (D_JS):** Symmetric version of KL. Bounded in [0, 1], making interpretation straightforward.

### 1.3 Frequency Domain Analysis

- **Fourier Transform (FFT):** Convert images to the frequency domain. Visualize the power spectrum to identify periodic patterns and noise.
- **Wavelet Transform:** Enables joint spatial-frequency analysis. Better than FFT for capturing texture variations at specific scales.
- **Use cases:**
  - Detecting high-frequency artifacts in generative AI (GAN, Diffusion) outputs.
  - Identifying periodic noise from lens contamination or sensor defects.
  - Auxiliary frequency features for deepfake detection.

### 1.4 Image Quality Assessment (IQA)

- **Blur & Sharpness:**
  - **Variance of Laplacian:** Simplest and most common focus quality metric. Low variance = blurry.
  - **Tenengrad (Sobel-based):** Uses edge intensity variance for focus quality measurement.
- **Exposure Analysis:** Compute the ratio of over-exposed (pixel > 250) and under-exposed (pixel < 5) pixels to filter low-quality data.
- **No-Reference IQA (NR-IQA):**
  - **BRISQUE:** Based on Natural Scene Statistics. Effective for JPEG compression, noise, blur, and other general distortions.
  - **NIQE:** Fully opinion-unaware. Measures deviation from natural image statistical regularities.
  - **CLIP-IQA (2023):** Zero-shot IQA using CLIP's text-image alignment. Compares similarity to prompts like "high quality photo" vs. "low quality photo". No domain-specific training needed.
  - **TOPIQ (2024):** Top-down approach using semantic-aware feature extraction. State-of-the-art on multiple NR-IQA benchmarks, outperforming CLIP-IQA on many distortion types.
- **Full-Reference IQA (when a reference image exists):**
  - **SSIM / MS-SSIM:** Structural similarity. Closer to human perception than MSE/PSNR.
  - **LPIPS (Learned Perceptual Image Patch Similarity):** Feature distance from pretrained networks (VGG, AlexNet). De facto standard for generative model evaluation.

---

## 2. Mid-Level & Structural Analysis

Analyze objects, patches, and spatial relationships within images to find structural biases.

### 2.1 Object & Patch Size Distribution (Relative Area)

- Measure the ratio of regions of interest (bbox, mask) to total image area.
- Detect **scale mismatch**: e.g., training data has mostly close-up (large) objects while inference data has distant (small) objects.
- **COCO-style size bins:** Small (<32²px), Medium (32²–96²px), Large (>96²px). Compare distributions across bins.

### 2.2 Aspect Ratio Density Analysis

- Generate scatter plots or 2D density plots of Width/Height ratios.
- **Applications:** Setting anchor sizes/ratios for anchor-based detectors; defining aspect ratio ranges for random crop/resize augmentation.

### 2.3 Spatial Position Distribution (Spatial Heatmap)

- Accumulate object center points or segmentation mask positions into a 2D heatmap.
- **Center bias diagnosis:** If data is overly concentrated in the image center, expect degraded performance on edge-region objects at inference time.
- **Grid cell density:** Divide images into an N×N grid and display object density per cell for quantitative comparison.

### 2.4 Co-occurrence Matrix

- Tabulate the frequency of class/feature pairs co-appearing within images.
- **Spurious correlation detection:** e.g., if "boat" always appears with "sea" backgrounds, the model may learn to rely on background cues instead of object features.
- **Contextual Bias Score:** Quantify co-occurrence excess over independence assumption using Pointwise Mutual Information (PMI).

### 2.5 Annotation Statistics

- **Instance density:** Mean and distribution of object count per image.
- **Bbox overlap analysis:** IoU-based overlap distribution between bounding boxes. Guides NMS threshold tuning in dense scenes.
- **Mask complexity:** Vertex count or boundary curvature of segmentation masks to assess annotation granularity.
- **Label consistency:** Identify classes with the highest inter-annotator disagreement or annotation guideline ambiguity.

---

## 3. Feature-Level Analysis (High-Level Embeddings)

Analyze semantic-level similarity and structure in high-dimensional latent spaces.

### 3.1 Visual Foundation Model Embeddings

Guide for selecting pretrained models to extract feature vectors. **Always check the user's data modality (§0.1 Q1) before recommending a model.**

#### Image-Only Models

| Model | Characteristics | Recommended Use |
|-------|----------------|-----------------|
| **DINOv3** (2025) | Latest discriminative self-supervised ViT. Surpasses DINOv2 on both patch-level and image-level features with improved training at larger scale. [GitHub](https://github.com/facebookresearch/dinov3) | **Top choice for general-purpose feature extraction.** Clustering, similarity search, classification features, dense prediction |
| **DINOv2** (2023) | Self-supervised ViT with strong patch-level features. Powerful fallback when DINOv3 is impractical (resource constraints, compatibility) | General feature extraction (DINOv3 fallback), lightweight environments |
| **SigLIP 2** (2025) | Latest sigmoid-loss contrastive model. Efficient large-batch training, strong zero-shot classification, improved multilingual alignment | Text-image alignment, zero-shot classification, multimodal analysis |
| **SigLIP** (2023) | Previous generation. Stable ecosystem | Multimodal baseline (when SigLIP 2 is unavailable) |
| **CLIP** (2021) | Pioneered text-image contrastive learning. Widest ecosystem and compatibility | Legacy compatibility, multimodal baseline |
| **MAE** (2022) | Masked Autoencoder. Reconstruction-based self-supervised learning. Features strong in dense prediction | Dense prediction features, texture-based analysis |

#### Image + Video Models

| Model | Characteristics | Recommended Use |
|-------|----------------|-----------------|
| **SAM 3** (2025) | Latest Segment Anything. Improved boundary quality and small-object handling over SAM 2. Supports both image and video. [GitHub](https://github.com/facebookresearch/sam3) | **Top choice for segmentation-based analysis.** Mask quality assessment, auto-annotation assist, per-object feature extraction |
| **SAM 2** (2024) | Previous generation. Strong fallback when SAM 3 is unavailable | Segmentation analysis (SAM 3 fallback) |

#### Video-Only Models

| Model | Characteristics | Recommended Use |
|-------|----------------|-----------------|
| **V-JEPA** (2024) | Video Joint Embedding Predictive Architecture. Learns temporal context representations | Video data analysis, temporal features, action recognition |

> **Quick Selection by Modality:**
> - **General image features** → DINOv3 > DINOv2
> - **Text-image multimodal** → SigLIP 2 > SigLIP > CLIP
> - **Segmentation analysis** → SAM 3 > SAM 2
> - **Video temporal features** → V-JEPA (**cannot be applied to still images**)

> **⚠️ Modality Mismatch Warning:** Video-only models (V-JEPA) cannot be applied directly to still image data. Conversely, applying image-only models to video requires defining a frame sampling strategy (uniform, keyframe, etc.) first.

### 3.2 Dimensionality Reduction & Visualization

- **t-SNE:** Strong at preserving local structure. Sensitive to perplexity — try multiple values (5, 30, 50).
- **UMAP:** Faster than t-SNE, partially preserves global structure. Practical for large datasets.
- **PaCMAP (2021):** Designed to preserve both local and global structure simultaneously. Often produces more stable results than t-SNE/UMAP.
- **LocalMAP (2025):** Improved upon PaCMAP. Designed to solve the issue of overlapping clusters by dynamically evaluate the low-dimensional embedding.
- **PCA:** Linear reduction. Check Explained Variance Ratio to estimate intrinsic dimensionality of features.
- **TriMap (2019):** Uses triplet constraints (near, mid, far) to better preserve global structure than t-SNE. Good alternative when global relationships matter.

**Visualization goals:**
- Assess inter-class separability.
- Discover unlabeled clusters → potential new sub-classes.
- Detect outliers → mislabel or OOD candidates.

### 3.3 Feature-Based Distribution Distance Metrics

- **FID (Fréchet Inception Distance):**
  - Approximates feature distributions as Gaussians and computes the Fréchet distance between them.
  - Originally for generative model evaluation, but useful for measuring **Train/Test domain shift**. Lower = more similar.
  - **Limitation:** Depends on Inception-v3 features. May lose meaning when domains are very different.
- **KID (Kernel Inception Distance):**
  - MMD-based. Provides an **unbiased estimator** even with small sample sizes.
  - Prefer over FID when data is limited.
- **MMD (Maximum Mean Discrepancy):**
  - Uses kernel tricks (RBF, Polynomial) to quantify distance between feature probability distributions.
  - Sensitive to kernel choice and bandwidth. Use median heuristic for bandwidth selection.
- **CKA (Centered Kernel Alignment):**
  - Measures **structural similarity** between two representation spaces. Commonly used for comparing layers within a model or representations across different models.

---

## 4. Distribution Shift & OOD Detection

Quantify dataset-level imbalances and model behavior on unseen (OOD) data.

### 4.1 Data Imbalance & Distribution Shift Measurement

- **Class Imbalance:** Visualize long-tail distributions. Sort class sample counts in descending order and generate a Pareto chart.
  - **Imbalance Ratio (IR):** Max class count / Min class count.
  - **Effective Number of Species:** Exponentiated Shannon Entropy. Represents the "effective number of classes" in the distribution.
- **Train/Test distribution comparison:** Measure class distribution differences using D_KL, D_JS, or χ² test.

### 4.2 Covariate Shift Detection (Feature-Level)

Apply **two-sample tests** to features extracted in §3.1.

- **MMD Test:** Includes statistical significance. Use the p-value to determine whether the null hypothesis (distributions are identical) can be rejected.
- **Classifier Two-Sample Test (C2ST):** Train a binary classifier to distinguish Train/Test. Accuracy of 50% = indistinguishable (same distribution); higher = more severe shift.
- **Domain Classifier Accuracy:** Train a lightweight MLP or logistic regression on domain labels. Track layer-wise feature discriminability to identify which network depth shows the most shift.

### 4.3 OOD Scoring & Detection Methods

Methods for determining whether a new sample x is in-distribution. Ordered from basic to advanced.

#### Basic (Baseline)

- **MSP (Maximum Softmax Probability):**
  Flag as OOD if the model's maximum softmax probability is below a threshold. Simple but unreliable with overconfident models.

- **Temperature Scaling + ODIN (2018):**
  Combines input perturbation with temperature scaling to improve upon MSP.

#### Intermediate (Feature-Based)

- **Mahalanobis Distance (D_M):**
  Assumes per-class Gaussian distributions in feature space. Computes how far a new sample lies from distribution centers.
  ```
  D_M(x) = √((x - μ)ᵀ Σ⁻¹ (x - μ))
  ```

- **KNN-based OOD Detection (2022):**
  Uses the distance to the k-th nearest neighbor in feature space as the OOD score. No distributional assumptions, making it effective for non-Gaussian feature distributions.

- **SSD (SSD Detection, 2021):**
  Uses singular value decomposition of in-distribution features. Detects OOD by measuring distance in the low-rank feature subspace.

#### Advanced (Modern)

- **Energy-based Score (2020):**
  Uses logit outputs, free from the probability constraints of softmax.
  ```
  E(x; f) = -T · log Σᵢ exp(fᵢ(x) / T)
  ```
  Theoretically grounded and consistently outperforms MSP.

- **ViM (Virtual-logit Matching, 2022):**
  Leverages residual energy outside the principal feature subspace. Operates using only in-distribution feature principal components — no OOD data required.

- **ReAct (Rectified Activations, 2021):**
  Clips extreme activation values in the penultimate layer to improve OOD detection. Used **in combination** with existing scoring functions (Energy, MSP, etc.).

- **ASH (Activation Shaping, 2023):**
  Generalization of ReAct. Prunes or scales activations to sharpen the ID/OOD separability.

- **DICE (Directed Sparsification, 2022):**
  Sparsifies weights by contribution to amplify the model's differential response to OOD inputs.

- **SCALE (2024):**
  Leverages the observation that in-distribution samples activate more features than OOD samples. Uses activation count as a scoring function. Simple, fast, and competitive with ensemble methods.

> **Practical tip:** Single methods are rarely sufficient. **Score ensembles** (Energy + ReAct, Mahalanobis + KNN, etc.) are more stable. Use the OpenOOD benchmark (CIFAR-10/100, ImageNet-based) for fair cross-method comparison.

---

## 5. Label Quality & Model-Centric EDA

Leverage the model's perspective to improve data quality and interpret model behavior.

### 5.1 Confident Learning (Label Noise Detection)

- **Principle:** Detect **mislabeled candidates** by computing the discrepancy between predicted probabilities and given labels.
- **Confident Joint Matrix:** Frequency matrix of samples labeled as class i but predicted with high probability as class j. Reveals label-flip patterns at a glance.
- **Tool:** `cleanlab` is the de facto standard. Use `find_label_issues()` to automatically extract mislabel candidates.
- **Cross-validation approach:** Use out-of-fold predicted probabilities (from K-fold CV) instead of in-sample predictions to avoid overfitting-induced false negatives.

### 5.2 Loss Distribution & Hard Example Mining

- Compute loss for the entire dataset and plot the histogram.
- **High-loss analysis:** Extract samples with extremely high loss and classify them as:
  - **Label Error:** Incorrect label → correct or remove.
  - **Hard Example:** Correct label but the model struggles → augmentation or model improvement candidate.
  - **Noisy Data:** Poor image quality → filter out.
- **Curriculum Learning perspective:** Presenting data in Easy → Hard order (by loss) can improve convergence speed and generalization.
- **Forgetting Events (2019):** Track how many times a sample transitions from "correctly classified" to "misclassified" across training epochs. Samples with many forgetting events are ambiguous or mislabeled.

### 5.3 Metadata Slice Analysis

- Go beyond aggregate metrics (Accuracy, mAP) by evaluating performance on **metadata-defined slices**.
- **Example slice criteria:**
  - Bottom 10% brightness, object size (Small/Medium/Large), background type, time of day (day/night), camera model, geographic region.
- **Automated Slice Discovery:**
  - **Domino (2022):** Automatically discovers semantically coherent error slices. Input: feature embeddings + error flags → outputs clustered error slices.
  - **Spotlight (Renumics):** Open-source tool for interactive exploration of problem regions using feature embeddings and metadata.
  - **SliceLine (2021):** Finds slices with statistically significant performance deviations using lattice-based enumeration. More systematic than manual slicing.

### 5.4 Attribution Maps (Explainable AI / XAI)

Visualize which image regions the model focuses on when making predictions.

- **CNN-based:**
  - **Grad-CAM / Grad-CAM++:** Class-specific activation maps. Most widely used.
  - **Integrated Gradients:** Integrates gradients along the path from a baseline to the input. Strong theoretical justification (satisfies axioms).
  - **Score-CAM:** Attribution via forward passes only (no gradients). Avoids gradient noise issues.

- **ViT-based:**
  - **Attention Rollout:** Aggregates multi-head attention weights across layers for patch-level importance visualization.
  - **GradSAM / Attention Flow:** Combines attention with gradient information for more refined attribution.
  - **DINO Attention:** Self-attention maps from DINOv2/v3 produce near-semantic-segmentation results without any additional training.

- **Model-Agnostic:**
  - **SHAP (SHapley Additive exPlanations):** Game-theory-based fair attribution of per-feature contributions. Applied at the superpixel level for images.
  - **LIME:** Local linear approximation-based interpretation. Fast but can be unstable.

---

## 6. Task-Specific Evaluation Metrics

Correct quantitative measurement of model performance is the starting point for all analysis. Refer only to the section matching the user's task type (§0.1 Q2).

### 6.1 Image Classification

| Metric | Description | When to Use |
|--------|-------------|-------------|
| **Top-1 / Top-5 Accuracy** | Whether the ground truth is in the top 1/5 predictions | Baseline performance |
| **Balanced Accuracy** | Mean of per-class Recall | Class-imbalanced datasets |
| **Macro/Micro F1** | Harmonic mean of Precision and Recall | Comprehensive imbalanced-data performance |
| **Cohen's Kappa** | Agreement corrected for chance | Inter-annotator agreement or model-human comparison |
| **Per-Class Precision/Recall** | Fine-grained per-class performance | Identifying weak classes |
| **Confusion Matrix** | Misclassification pattern visualization | Error pattern analysis |
| **AUROC / AUPRC** | Area under ROC / Precision-Recall curve | Binary or multi-label classification with varying thresholds |

### 6.2 Object Detection

| Metric | Description | When to Use |
|--------|-------------|-------------|
| **AP (Average Precision)** | Area under PR curve at specific IoU threshold | Per-class performance |
| **mAP@0.5** | Mean AP at IoU ≥ 0.5 | PASCAL VOC-style evaluation |
| **mAP@[0.5:0.95]** | Mean AP averaged over IoU 0.5–0.95 in 0.05 steps | COCO standard (stricter) |
| **AP_S / AP_M / AP_L** | AP computed separately for Small/Medium/Large objects | Size-specific diagnosis |
| **AR (Average Recall)** | Recall among top-K detections | Detection miss analysis |
| **PR Curve** | Precision-Recall curve across confidence thresholds | Optimal threshold selection |
| **NMS Sensitivity** | Performance variation with NMS IoU threshold | Dense scene optimization |
| **TIDE Error Analysis** | Decomposes errors into classification, localization, duplicate, background, missed, etc. | Systematic error diagnosis |

### 6.3 Semantic / Instance / Panoptic Segmentation

| Metric | Description | When to Use |
|--------|-------------|-------------|
| **mIoU** | Mean Intersection over Union across classes | Semantic segmentation standard |
| **Pixel Accuracy / Mean Accuracy** | Overall / per-class pixel accuracy | Supplementary (alongside mIoU) |
| **Boundary IoU** | IoU computed only in boundary regions | Boundary quality evaluation |
| **Dice Coefficient (F1)** | 2·\|A∩B\| / (\|A\|+\|B\|). Preferred in medical imaging | Medical / biological image segmentation |
| **Hausdorff Distance** | Maximum distance between predicted and ground truth boundaries | Worst-case boundary accuracy |
| **PQ (Panoptic Quality)** | SQ × RQ. Combines Segmentation Quality and Recognition Quality | Panoptic segmentation standard |
| **Mask AP (COCO)** | Mask-based AP for instance segmentation | Instance segmentation standard |

### 6.4 Image Generation / Reconstruction

| Metric | Description | When to Use |
|--------|-------------|-------------|
| **FID** | Feature-space distance between generated and real distributions | Generation quality standard |
| **KID** | Unbiased alternative to FID. Stable with small samples | Small-scale datasets |
| **IS (Inception Score)** | Measures diversity and quality simultaneously | Class-conditional generation |
| **LPIPS** | Perceptual similarity (feature distance) | Reconstruction, Style Transfer |
| **CLIP Score** | Text-image alignment score | Text-to-Image generation |
| **PSNR / SSIM** | Pixel / structural-level similarity | Super-Resolution, Denoising |
| **DreamSim (2023)** | Perceptual metric trained on human similarity judgments. More aligned with human perception than LPIPS for mid-level image differences | Fine-grained perceptual comparison |

---

## 7. Calibration & Uncertainty Analysis

Analyze how accurately a model expresses uncertainty in its predictions. Essential for safety-critical domains (medical, autonomous driving, etc.).

### 7.1 Calibration Metrics

- **ECE (Expected Calibration Error):**
  Bin confidence into M intervals; compute the weighted average of |mean confidence − actual accuracy| per bin. Most widely used calibration metric.
- **MCE (Maximum Calibration Error):**
  Largest bin-wise error. Worst-case calibration.
- **Reliability Diagram:**
  X-axis = Expected Confidence, Y-axis = Observed Accuracy. Closer to the diagonal = better calibrated.
- **Brier Score:**
  MSE of probability predictions. Captures both calibration and discrimination simultaneously.
- **Adaptive ECE (AdaECE):**
  Uses adaptive binning (equal-mass bins instead of equal-width) to reduce bias from uneven bin populations.

### 7.2 Post-hoc Calibration Methods

- **Temperature Scaling:** Divide logits by a single scalar T. Simple yet effective. Tune T by minimizing NLL on a validation set.
- **Platt Scaling:** Logistic regression-based calibration. Suitable for binary classification.
- **Isotonic Regression:** Non-parametric approach. Learns a monotonically increasing function. Flexible when sufficient data is available.
- **Focal Loss Calibration (2020):** Implicitly improves calibration during training via the focal loss term. Can be combined with post-hoc methods for further refinement.

### 7.3 Predictive Uncertainty Estimation

- **MC Dropout:** Enable dropout at inference and run multiple forward passes → use prediction variance as uncertainty.
- **Deep Ensemble:** Prediction variance from N independently trained models. Most reliable uncertainty estimation but incurs N× computation cost.
- **Evidential Deep Learning:** Estimates uncertainty in a single forward pass. Outputs a Dirichlet distribution to separate aleatoric and epistemic uncertainty.
- **SNGP (Spectral-Normalized Neural Gaussian Process, 2022):** Adds spectral normalization + a Gaussian Process output layer to standard architectures. Near-ensemble calibration quality at single-model cost.
- **Conformal Prediction:** Distribution-free framework that provides guaranteed coverage (e.g., "the true label is in this prediction set with 90% probability"). Model-agnostic and increasingly popular for deployment.

---

## 8. Robustness & Corruption Analysis

Evaluate model robustness against various distortions and attacks encountered in deployment.

### 8.1 Common Corruption Benchmarks

- **ImageNet-C (Hendrycks & Dietterich, 2019):**
  15 corruption types (Gaussian Noise, Motion Blur, Snow, JPEG Compression, etc.) × 5 severity levels. Compute mCE (mean Corruption Error).
- **ImageNet-P (Perturbation):**
  Measures prediction stability across continuous perturbation sequences (Flip Probability, mFR).
- **ImageNet-R (Renditions):** Art, cartoons, sketches, etc. of ImageNet classes. Tests generalization beyond photographic images.
- **ImageNet-A (Natural Adversarial Examples):** Real-world images that consistently fool models. No synthetic perturbation — tests natural failure modes.
- **Custom Corruption Pipeline:** Define domain-specific distortions (e.g., contrast agent density changes for medical imaging, rain/fog for autonomous driving).

### 8.2 Adversarial Robustness

- **FGSM / PGD Attack:** Generate perturbations that maximize loss within an ε-ball and measure accuracy against them.
- **AutoAttack (2020):** Ensemble of multiple attacks as a standardized robustness benchmark. Prevents overestimated robustness.
- **Certified Robustness:** Mathematically guarantee prediction invariance within a specific ε range via randomized smoothing.

### 8.3 Domain-Specific Robustness

- **Texture Bias vs. Shape Bias:** Use Stylized ImageNet to assess whether the model relies more on shape or texture. Shape-biased models are generally more robust.
- **Viewpoint / Pose Invariance:** Measure performance variation across multiple viewpoints of the same object.
- **Scale Invariance:** Resize objects to various scales and verify performance stability.

---

## 9. Efficiency & Deployment Analysis

Metrics for assessing practical deployability.

### 9.1 Computational Metrics

| Metric | Description |
|--------|-------------|
| **FLOPs** | Theoretical operation count. Basic unit for architecture comparison |
| **Throughput (images/sec)** | Measured processing speed on specific hardware. Measure across batch sizes |
| **Latency (ms/image)** | Single-image inference time. Critical for real-time applications |
| **Peak Memory** | Maximum GPU memory usage during inference. Deployment constraint for edge devices |
| **Parameter Count** | Number of model parameters. Rough proxy for model size |
| **Model Size (MB)** | Actual file size after quantization/compression. More relevant than param count for edge deployment |

### 9.2 Accuracy-Efficiency Trade-off

- **Pareto Frontier Analysis:** Plot Accuracy (Y) vs. FLOPs/Latency (X) as a scatter plot and identify Pareto-optimal models.
- **Scaling Law Analysis:** Analyze performance trends against model size (parameters) or data size increase on a log scale.
- **Inference Optimization Audit:** Check if TensorRT, ONNX Runtime, quantization (INT8/FP16), pruning, or distillation have been applied and measure their impact on the accuracy-latency trade-off.

---

## 10. Data-Centric AI Checklist

Practical workflow checkpoints organized by pipeline stage.

### 10.1 Data Collection & Preprocessing

- [ ] Image resolution distribution — record min/max/median
- [ ] Duplicate detection (Perceptual Hashing: pHash, dHash)
- [ ] Near-duplicate detection (Feature Cosine Similarity > threshold)
- [ ] Corrupted / unreadable file filtering
- [ ] EXIF metadata collection (camera, timestamp, GPS, etc.)
- [ ] Data source diversity check
- [ ] License and usage rights verification

### 10.2 Annotation Quality

- [ ] Inter-Annotator Agreement (IAA): Cohen's Kappa, Fleiss' Kappa
- [ ] Confident Learning to extract mislabel candidates + expert review
- [ ] Identify annotation guideline ambiguities (most confused class pairs)
- [ ] Boundary case labeling consistency check
- [ ] Class definition review — are classes mutually exclusive and collectively exhaustive?

### 10.3 Pre-Training Distribution Check

- [ ] Class Imbalance Ratio and long-tail visualization
- [ ] Train/Val/Test split distribution consistency (verify stratified split)
- [ ] Feature-level domain shift measurement (FID, MMD, C2ST)
- [ ] Spurious correlation detection (Co-occurrence Matrix, PMI)
- [ ] Data leakage check — ensure no overlap between train and test splits

### 10.4 Training Monitoring

- [ ] Training/Validation loss curve convergence and overfitting detection
- [ ] Learning rate schedule effect monitoring
- [ ] Gradient norm distribution tracking (exploding/vanishing gradient detection)
- [ ] Per-class loss tracking → early detection of class-specific learning failure
- [ ] Validation metric plateau detection → trigger for early stopping or LR adjustment

### 10.5 Evaluation & Pre-Deployment

- [ ] Slice analysis for vulnerable subgroups
- [ ] Calibration check (ECE, Reliability Diagram)
- [ ] OOD detection pipeline setup and threshold tuning
- [ ] Corruption / Adversarial robustness testing
- [ ] Latency / Throughput meets service SLA
- [ ] A/B test or shadow deployment plan
- [ ] Monitoring and alerting strategy for production (data drift, performance degradation)

---

## Appendix: Key Open-Source Tools & Libraries

| Category | Tool | Purpose |
|----------|------|---------|
| Data Exploration | **FiftyOne** (Voxel51) | Visual data exploration, mislabel detection, model evaluation — de facto standard integrated tool |
| Data Exploration | **Renumics Spotlight** | Interactive data exploration via feature embeddings |
| Label Quality | **cleanlab** | Confident Learning-based label noise detection |
| Model Evaluation | **torchmetrics** | Comprehensive metrics library for the PyTorch ecosystem |
| Model Evaluation | **pycocotools** | COCO-format Detection/Segmentation evaluation |
| Error Analysis | **TIDE** | Detailed detection error decomposition (classification, localization, duplicate, etc.) |
| XAI | **captum** (PyTorch) | Integrated Gradients, Grad-CAM, and other attribution methods |
| XAI | **pytorch-grad-cam** | Lightweight Grad-CAM variant implementations |
| OOD Detection | **OpenOOD** | OOD detection benchmark and algorithm framework |
| IQA | **pyiqa** | Unified NR-IQA/FR-IQA metric library |
| Feature Extraction | **timm** | Hundreds of pretrained models. Most practical for feature extraction |
| Robustness | **robustbench** | Adversarial/Corruption robustness benchmark and leaderboard |
| Generation Eval | **torch-fidelity** | Accurate (reproducible) FID, KID, IS implementations |
| Calibration | **netcal** | Post-hoc calibration methods and ECE computation |
| Uncertainty | **uncertainty-toolbox** | Unified interface for calibration metrics, recalibration, and uncertainty visualization |
| Data Drift | **Evidently AI** | Production data drift monitoring and model performance tracking |

---
