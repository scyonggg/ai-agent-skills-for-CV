"""
Attribution map analysis for DINOv2 and DINOv3.

Two methods per model, for each sample image:
  A. DINO Self-Attention Maps   — last-layer CLS-to-patch attention, per head + mean
  B. Attention Rollout          — Abnar & Zuidema (2020): multiply attention matrices
                                   across all layers (with residual identity averaging)

Produces per-image visualizations overlaid on the original image.
Outputs go to cv-analysis-results/03_attribution_maps/
"""

from __future__ import annotations

import os
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch

import config


# ---------------------------------------------------------------------------
# Attention map computation
# ---------------------------------------------------------------------------

def cls_self_attention_map(
    attn_per_layer: List[np.ndarray],
    num_registers: int = 0,
) -> np.ndarray:
    """
    Extract the self-attention from the last layer's CLS token to patch tokens.
    Patch grid size is derived dynamically from seq_len (works for any patch size).

    Parameters
    ----------
    attn_per_layer : list of L arrays, each [num_heads, seq_len, seq_len]
    num_registers  : number of register tokens inserted between CLS and patch tokens
                     (e.g. 4 for DINOv2 reg4; 0 for DINOv3 and standard ViTs)
                     Sequence layout: [CLS, REG×num_registers, PATCH×n_patches]

    Returns
    -------
    attn_maps : np.ndarray [num_heads, h_patches, w_patches]
    """
    last_attn = attn_per_layer[-1]  # [num_heads, seq_len, seq_len]
    n_heads = last_attn.shape[0]
    seq_len = last_attn.shape[-1]
    # Exclude CLS token and register tokens to get image patch count
    n_patches = seq_len - 1 - num_registers

    # CLS token (row 0) attending to patch tokens only (skip CLS + registers)
    cls_attn = last_attn[:, 0, 1 + num_registers:]  # [num_heads, n_patches]

    h_patches = w_patches = int(n_patches ** 0.5)
    assert h_patches * w_patches == n_patches, (
        f"Non-square patch grid: {n_patches} patches after excluding {num_registers} "
        f"register tokens. seq_len={seq_len}. Expected a perfect square."
    )

    attn_maps = cls_attn.reshape(n_heads, h_patches, w_patches)
    return attn_maps  # [num_heads, h_patches, w_patches]


def attention_rollout(
    attn_per_layer: List[np.ndarray],
    num_registers: int = 0,
) -> np.ndarray:
    """
    Compute Attention Rollout (Abnar & Zuidema, 2020).

    Steps per layer:
      1. Average across attention heads -> [seq_len, seq_len]
      2. Add 0.5 * identity (residual connection approximation)
      3. Re-normalize rows

    Multiply across all layers, then extract the CLS row for patch contributions only
    (skip register tokens if present).

    Parameters
    ----------
    attn_per_layer : list of L arrays, each [num_heads, seq_len, seq_len]
    num_registers  : number of register tokens (e.g. 4 for DINOv2 reg4)

    Returns
    -------
    rollout : np.ndarray [h_patches, w_patches]
    """
    rollout_mat = None
    seq_len = attn_per_layer[0].shape[-1]

    for layer_attn in attn_per_layer:  # [num_heads, seq_len, seq_len]
        if layer_attn is None:
            continue
        attn_avg = layer_attn.mean(axis=0)  # [seq_len, seq_len]
        # Add residual identity
        attn_avg = 0.5 * attn_avg + 0.5 * np.eye(seq_len)
        # Row-normalize
        row_sums = attn_avg.sum(axis=-1, keepdims=True)
        attn_avg = attn_avg / (row_sums + 1e-8)

        if rollout_mat is None:
            rollout_mat = attn_avg
        else:
            rollout_mat = attn_avg @ rollout_mat

    # CLS token (row 0) -> patch tokens only (skip CLS + register tokens)
    cls_rollout = rollout_mat[0, 1 + num_registers:]  # [n_patches]
    n_patches = len(cls_rollout)
    h_patches = w_patches = int(n_patches ** 0.5)
    return cls_rollout.reshape(h_patches, w_patches)


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def _denormalize(tensor: torch.Tensor) -> np.ndarray:
    """Convert normalized tensor [C, H, W] -> uint8 numpy [H, W, 3]."""
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = tensor.permute(1, 2, 0).cpu().numpy()
    img = img * std + mean
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img


def _overlay_heatmap(
    img_np: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    cmap: str = "inferno",
) -> np.ndarray:
    """
    Overlay a 2D heatmap onto an RGB image.

    Parameters
    ----------
    img_np  : [H, W, 3] uint8
    heatmap : [h, w] float, will be normalized and resized to img_np size

    Returns
    -------
    blended : [H, W, 3] uint8
    """
    from PIL import Image
    import matplotlib.cm as cm

    h, w = img_np.shape[:2]
    # Normalize to [0, 1]
    hmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    # Resize to image size
    hmap_img = Image.fromarray((hmap * 255).astype(np.uint8))
    hmap_img = hmap_img.resize((w, h), Image.BICUBIC)
    hmap_resized = np.array(hmap_img).astype(float) / 255.0
    # Colormap
    colormap = cm.get_cmap(cmap)
    hmap_colored = (colormap(hmap_resized)[:, :, :3] * 255).astype(np.uint8)
    # Blend
    blended = (alpha * hmap_colored + (1 - alpha) * img_np).astype(np.uint8)
    return blended


def _save_attn_head_grid(
    img_np: np.ndarray,
    attn_maps: np.ndarray,
    title: str,
    path: str,
) -> None:
    """
    Save a grid: original image + one subplot per attention head + mean head.
    attn_maps: [num_heads, h_patches, w_patches]
    """
    num_heads = attn_maps.shape[0]
    n_cols = num_heads + 2  # original + num_heads + mean
    fig, axes = plt.subplots(1, n_cols, figsize=(3 * n_cols, 3.5))

    axes[0].imshow(img_np)
    axes[0].set_title("Original", fontsize=8)
    axes[0].axis("off")

    for h in range(num_heads):
        blended = _overlay_heatmap(img_np, attn_maps[h])
        axes[h + 1].imshow(blended)
        axes[h + 1].set_title(f"Head {h}", fontsize=8)
        axes[h + 1].axis("off")

    mean_map = attn_maps.mean(axis=0)
    blended_mean = _overlay_heatmap(img_np, mean_map)
    axes[-1].imshow(blended_mean)
    axes[-1].set_title("Mean", fontsize=8)
    axes[-1].axis("off")

    fig.suptitle(title, fontsize=10, y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _save_rollout_overlay(
    img_np: np.ndarray,
    rollout: np.ndarray,
    title: str,
    path: str,
) -> None:
    """Save rollout heatmap overlaid on original image."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].imshow(img_np)
    axes[0].set_title("Original", fontsize=10)
    axes[0].axis("off")

    blended = _overlay_heatmap(img_np, rollout)
    axes[1].imshow(blended)
    axes[1].set_title("Attention Rollout", fontsize=10)
    axes[1].axis("off")

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_comparison(
    img_np: np.ndarray,
    rollout_a: np.ndarray,
    rollout_b: np.ndarray,
    name_a: str,
    name_b: str,
    class_name: str,
    path: str,
) -> None:
    """Side-by-side rollout comparison for two models."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    axes[0].imshow(img_np)
    axes[0].set_title("Original", fontsize=10)
    axes[0].axis("off")

    for ax, rollout, name in [(axes[1], rollout_a, name_a), (axes[2], rollout_b, name_b)]:
        blended = _overlay_heatmap(img_np, rollout)
        ax.imshow(blended)
        ax.set_title(f"{name} Rollout", fontsize=10)
        ax.axis("off")

    fig.suptitle(f"Attention Rollout Comparison — {class_name}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_attribution_analysis(
    images: torch.Tensor,
    labels: torch.Tensor,
    class_names: List[str],
    attention_maps_dict: dict,
    model_configs: Optional[dict] = None,
    output_dir: str = config.ATTR_DIR,
) -> None:
    """
    Generate self-attention and rollout visualizations for all sample images.

    Parameters
    ----------
    images              : [N, C, H, W] tensor (normalized)
    labels              : [N] integer class labels
    class_names         : list of class name strings
    attention_maps_dict : {"dinov2": list_of_N_attn_per_layer, ...}
                          where each element is a list of L arrays [num_heads, seq, seq]
    model_configs       : dict of per-model config (used to read num_registers per model).
                          If None, defaults to 0 registers for all models.
    output_dir          : save directory
    """
    if model_configs is None:
        model_configs = {}
    os.makedirs(output_dir, exist_ok=True)
    model_names = list(attention_maps_dict.keys())
    n_images = images.shape[0]

    print(f"\n[Attribution] Generating maps for {n_images} sample images ...")

    for img_idx in range(n_images):
        img_np = _denormalize(images[img_idx])
        cls_name = class_names[labels[img_idx].item()]
        print(f"  Image {img_idx} (class: {cls_name})")

        rollouts = {}
        for model_name in model_names:
            attn_per_layer = attention_maps_dict[model_name][img_idx]
            n_regs = model_configs.get(model_name, {}).get("num_registers", 0)

            # --- A. DINO Self-Attention (last layer, per head) ---
            try:
                self_attn_maps = cls_self_attention_map(attn_per_layer, num_registers=n_regs)
                attn_path = os.path.join(
                    output_dir, f"{model_name}_self_attn_img{img_idx:02d}.png"
                )
                _save_attn_head_grid(
                    img_np, self_attn_maps,
                    f"{model_name.upper()} Self-Attention — img {img_idx} [{cls_name}]",
                    attn_path,
                )
            except Exception as e:
                print(f"    [warn] Self-attention failed for {model_name}: {e}")

            # --- B. Attention Rollout ---
            try:
                rollout = attention_rollout(attn_per_layer, num_registers=n_regs)
                rollouts[model_name] = rollout
                rollout_path = os.path.join(
                    output_dir, f"{model_name}_rollout_img{img_idx:02d}.png"
                )
                _save_rollout_overlay(
                    img_np, rollout,
                    f"{model_name.upper()} Attention Rollout — img {img_idx} [{cls_name}]",
                    rollout_path,
                )
            except Exception as e:
                print(f"    [warn] Attention Rollout failed for {model_name}: {e}")

        # --- C. Side-by-side comparison (requires two models) ---
        if len(model_names) == 2 and all(m in rollouts for m in model_names):
            m1, m2 = model_names
            comp_path = os.path.join(output_dir, f"comparison_img{img_idx:02d}.png")
            _save_comparison(
                img_np,
                rollouts[m1], rollouts[m2],
                m1.upper(), m2.upper(),
                cls_name,
                comp_path,
            )

    print(f"[Attribution] Done. Outputs in {output_dir}")
