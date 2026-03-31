"""
run_all.py — End-to-end feature-level analysis pipeline.

Models:
  - DINOv2 ViT-B/14 (reg4 variant) — pretrained
  - DINOv3 ViT-B/16 — pretrained
  - Custom ConvNeXt — fine-tuned TorchScript model

Usage:
  python run_all.py

Prerequisites:
  - images/  contains ImageFolder-style subdirectories (one per SKU class)
  - ckpts/dinov2_vitb14_reg4_pretrain.pth
  - ckpts/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
  - ckpts/BEMEALBAKERY_...v5m.torchscript
  - ckpts/config.json
  - pip install -r requirements.txt
"""

import os
import datetime

import torch

import config
from data_loader import get_dataset_and_loader, get_sample_images
from models import load_dinov2, load_dinov3, load_custom_convnext, load_dinov3_convnext
from feature_extraction import (
    extract_cls_features,
    extract_attention_maps,
    ConvNeXtFeatureWrapper,
    extract_convnext_features,
)
from analysis_embedding import run_embedding_analysis
from analysis_distance import run_distance_analysis
from analysis_attribution import run_attribution_analysis
from analysis_gradcam import run_gradcam_analysis


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _create_output_dirs() -> None:
    for d in [config.OUTPUT_DIR, config.EMBED_DIR, config.DIST_DIR,
              config.ATTR_DIR, config.GRADCAM_DIR]:
        os.makedirs(d, exist_ok=True)


def _validate_inputs() -> None:
    """Fail fast with helpful messages if inputs are missing."""
    if not os.path.isdir(config.IMAGE_DIR) or not os.listdir(config.IMAGE_DIR):
        raise FileNotFoundError(
            f"Image directory '{config.IMAGE_DIR}' is empty or does not exist. "
            "Please add images in ImageFolder layout: images/class_a/, images/class_b/"
        )
    for ckpt in [config.DINOV2_CKPT, config.DINOV3_CKPT, config.CUSTOM_CKPT, config.DINOV3_CONVNEXT_CKPT]:
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    if not os.path.isfile(config.CUSTOM_CONFIG):
        raise FileNotFoundError(f"Custom model config not found: {config.CUSTOM_CONFIG}")


def _generate_summary(
    class_names,
    n_samples,
    dist_metrics,
    output_dir=config.OUTPUT_DIR,
) -> None:
    cka_str = "N/A"
    cosine_str = ""
    if "cka" in dist_metrics:
        cka_vals = dist_metrics["cka"]
        cka_str = "\n".join(f"  - {k.replace('_vs_', ' vs ')}: **{v:.4f}**"
                            for k, v in cka_vals.items())

    if "cosine" in dist_metrics:
        for model_name, stats in dist_metrics["cosine"].items():
            cosine_str += (
                f"\n### {model_name.upper()}\n"
                f"- Intra-class cosine similarity: {stats['intra_mean']:.4f} ± {stats['intra_std']:.4f}\n"
                f"- Inter-class cosine similarity: {stats['inter_mean']:.4f} ± {stats['inter_std']:.4f}\n"
                f"- Class separation (intra − inter): **{stats['separation']:.4f}**\n"
            )

    confused_pairs_str = "\n".join(
        f"  - {a} vs {b}" for a, b in config.CONFUSED_PAIRS
    )

    content = f"""# CV Analysis Summary

## Overview
- **Classes:** {', '.join(class_names)}
- **Total samples:** {n_samples}
- **Modality:** Image (still)
- **Task:** Fine-grained Classification (SKU confusion analysis)
- **Date:** {datetime.date.today().isoformat()}
- **Models:**
  - DINOv2 ViT-B/14 (reg4, patch14, 16×16=256 patches at 224px, num_registers=4)
  - DINOv3 ViT-B/16 (patch16, 14×14=196 patches at 224px, num_registers=0)
  - Custom ConvNeXt (DINOv3 backbone, 144-class head, fine-tuned, [B, 2048] features)
  - DINOv3 ConvNeXt Base (pretrained backbone, no head, [B, 2048] features)
- **Analyses Performed:**
  1. Feature Embedding Visualization (t-SNE, UMAP, PaCMAP, PCA)
  2. Feature Distance Metrics (Linear CKA all pairs, Cosine Similarity, Per-class Stats)
  3. ViT Attribution Maps (DINO Self-Attention, Attention Rollout — DINOv2 + DINOv3)
  4. Grad-CAM + Feature Maps (Custom ConvNeXt)
- **Confused SKU pairs analyzed:**
{confused_pairs_str}

---

## Results

### 01. Feature Embedding Visualization
- **Output:** `01_feature_embedding/`
- **Files:** `{{model}}_{{tsne|umap|pacmap|pca}}.png`, `comparison_*_vs_*_{{method}}.png`
- **What to look for:** Are the two SKU classes visually separated in feature space?
  Compare how each model (pretrained vs. fine-tuned) clusters the confused SKU groups.

### 02. Feature Distance Metrics

#### Linear CKA (all model pairs)
{cka_str}
*CKA in [0, 1]: high CKA = similar representations, low CKA = different feature spaces.*

#### Cosine Similarity (Intra-class vs Inter-class)
{cosine_str.strip()}
*Higher separation = better class discriminability. Compare pretrained vs. fine-tuned model.*
- **Output:** `02_feature_distance/`
- **Files:** `{{model}}_cosine_dist.png`, `{{model}}_class_stats.csv`, `comparison_*.png`

### 03. ViT Attribution Maps (DINOv2, DINOv3)
- **Output:** `03_attribution_maps/`
- **Files:** `{{model}}_self_attn_img*.png`, `{{model}}_rollout_img*.png`, `comparison_img*.png`
- **What to look for:** Do the ViT models focus on the object or background?
  DINOv2 register tokens are correctly excluded (seq_len=261, 4 registers, 256 patches).

### 04. Grad-CAM Attribution (Custom ConvNeXt)
- **Output:** `04_gradcam_attribution/`
- **Files:**
  - `gradcam_true_img*.png` — Grad-CAM for true class per sample image
  - `feature_map_img*.png` — spatial feature map visualization
  - `pair_{{a}}_vs_{{b}}/{{folder}}_img*.png` — confused pair comparison:
    `[Original | GradCAM(true) | GradCAM(confused)]`
- **What to look for:** For confused pairs, do the GradCAMs for class A and class B
  activate on the same regions? If yes, the model lacks discriminative spatial features
  for that pair → consider contrastive fine-tuning targeting those regions.

---

## Overall Recommendations
1. **Embedding separation** — if custom ConvNeXt shows better cluster separation than
   pretrained DINOv2/v3, the fine-tuning is working. If not, more training data or
   harder negatives are needed.
2. **Cosine separation** — the model with the highest intra−inter separation is the best
   backbone for this SKU classification task.
3. **Confused pair Grad-CAMs** — if heatmaps for class A and class B activate the same
   regions on the same image, the model cannot distinguish these classes spatially.
4. **CKA interpretation** — high CKA between custom model and pretrained DINOv3 suggests
   fine-tuning preserved representation structure; low CKA suggests significant adaptation.

---

## Excluded Analyses
- Video-only analyses (V-JEPA): not applicable (still images)
- Detection/Segmentation metrics: task is classification
- Calibration / OOD scoring: requires task-specific calibration data
"""
    summary_path = os.path.join(output_dir, "SUMMARY.md")
    with open(summary_path, "w") as f:
        f.write(content)
    print(f"\nSUMMARY.md written to {summary_path}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Feature-Level Analysis Pipeline: DINOv2 + DINOv3 + Custom ConvNeXt")
    print("=" * 60)
    print(f"Device: {config.DEVICE}")
    print(f"Image dir: {config.IMAGE_DIR}")
    print(f"Output dir: {config.OUTPUT_DIR}")

    # 0. Validate inputs and create output dirs
    _validate_inputs()
    _create_output_dirs()

    # 1. Load models
    print("\n--- Loading Models ---")
    dinov2 = load_dinov2()
    dinov3 = load_dinov3()
    custom_ts = load_custom_convnext()
    custom_wrapper = ConvNeXtFeatureWrapper(custom_ts)
    dinov3_convnext = load_dinov3_convnext()
    dinov3_convnext_wrapper = ConvNeXtFeatureWrapper(dinov3_convnext)

    vit_models = {"dinov2": dinov2, "dinov3": dinov3}

    # 2. Build DataLoader (shared 224px for all models)
    print("\n--- Building DataLoader ---")
    dataset, loader, class_names, subgroup_indices, subgroup_names = get_dataset_and_loader()
    print(f"  Classes: {class_names}")
    print(f"  Total samples: {len(dataset)}")

    # Filter confused pairs to only include classes present in the loaded dataset
    class_set = set(class_names)
    confused_pairs = [(a, b) for a, b in config.CONFUSED_PAIRS
                      if a in class_set and b in class_set]
    if len(confused_pairs) < len(config.CONFUSED_PAIRS):
        skipped = len(config.CONFUSED_PAIRS) - len(confused_pairs)
        print(f"  Confused pairs: {len(confused_pairs)} active "
              f"({skipped} skipped — classes not in selected set)")
    print(f"  Subgroups detected: {subgroup_names}")

    # 3. Select sample images for attribution analysis
    sample_images, sample_labels, sample_indices, sample_subgroups = get_sample_images(
        dataset, subgroup_indices=subgroup_indices
    )
    print(f"  Sample images for attribution: {len(sample_images)} "
          f"({config.N_SAMPLE_IMAGES // 2} per class)")

    # 4. Extract features for all models
    print("\n--- Extracting Features ---")
    features_dict = {}

    # ViT models: CLS token feature
    for model_name, model in vit_models.items():
        print(f"  {model_name} (CLS token) ...")
        feats, labels = extract_cls_features(model, loader)
        features_dict[model_name] = feats
        print(f"    Features shape: {feats.shape}")

    # Custom ConvNeXt: [cls_token ++ mean_patch] backbone feature
    print("  custom_convnext (backbone feature) ...")
    feats_custom, labels = extract_convnext_features(custom_wrapper, loader)
    features_dict["custom_convnext"] = feats_custom
    print(f"    Features shape: {feats_custom.shape}")

    # Pretrained DINOv3 ConvNeXt Base: same feature construction for CKA comparison
    print("  dinov3_convnext (backbone feature) ...")
    feats_pt, _ = extract_convnext_features(dinov3_convnext_wrapper, loader)
    features_dict["dinov3_convnext"] = feats_pt
    print(f"    Features shape: {feats_pt.shape}")

    # all_labels is the same for all models (same dataset, same order)
    all_labels = labels

    # 5. Extract attention maps for ViT models only
    print("\n--- Extracting Attention Maps (ViT models) ---")
    attention_maps_dict = {}
    for model_name, model in vit_models.items():
        if config.MODEL_CONFIGS[model_name].get("has_attention", False):
            print(f"  {model_name} ...")
            attn_maps = extract_attention_maps(model, sample_images, config.DEVICE)
            attention_maps_dict[model_name] = attn_maps
            print(f"    Attention maps: {len(attn_maps)} images × {len(attn_maps[0])} layers")

    # 6. Embedding analysis (all 3 models)
    print("\n--- Running Embedding Analysis ---")
    run_embedding_analysis(
        features_dict, all_labels, class_names,
        subgroups=subgroup_indices, subgroup_names=subgroup_names,
    )

    # 7. Feature distance analysis (all 3 models, pairwise)
    print("\n--- Running Distance Analysis ---")
    dist_metrics = run_distance_analysis(
        features_dict, all_labels, class_names,
        subgroups=subgroup_indices, subgroup_names=subgroup_names,
    )

    # 8a. ViT attribution (DINOv2, DINOv3 only)
    print("\n--- Running ViT Attribution Analysis ---")
    run_attribution_analysis(
        sample_images,
        sample_labels,
        class_names,
        attention_maps_dict,
        model_configs=config.MODEL_CONFIGS,
    )

    # 8b. Grad-CAM attribution (custom ConvNeXt)
    print("\n--- Running Grad-CAM Attribution (Custom ConvNeXt) ---")
    run_gradcam_analysis(
        wrapper=custom_wrapper,
        images=sample_images,
        labels=sample_labels,
        class_names=class_names,
        confused_pairs=confused_pairs,
        sample_subgroups=sample_subgroups,
        subgroup_names=subgroup_names,
    )

    # 9. Generate SUMMARY.md
    _generate_summary(class_names, len(dataset), dist_metrics)

    print("\n" + "=" * 60)
    print("Pipeline complete!")
    print(f"Results in: {config.OUTPUT_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
