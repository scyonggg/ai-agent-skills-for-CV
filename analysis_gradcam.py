"""
Grad-CAM and feature map visualization for the custom ConvNeXt TorchScript model.

For each sample image:
  - Grad-CAM using the true class index
  - Spatial feature map visualization (mean + top-K channels)

For each confused SKU pair (a, b):
  - For images of class a: Grad-CAM targeting BOTH class_a AND class_b
  - For images of class b: same
  - Side-by-side: [Original | GradCAM(true) | GradCAM(confused)]
  This reveals what the model uses vs. what confuses it.

Outputs go to cv-analysis-results/04_gradcam_attribution/

Grad-CAM strategy for TorchScript
-----------------------------------
ScriptModules do not support backward hooks. Instead we:
  1. Capture spatial features [B, 1024, H, W] via ConvNeXtFeatureWrapper
  2. Make spatial features require grad (requires_grad_(True))
  3. Reconstruct global features (norm → cat) from the spatial features
  4. Run classifier head → get target logit → backprop via torch.autograd.grad()
  5. Weights = GAP(gradients); heatmap = ReLU(Σ w_c * A_c)
"""

from __future__ import annotations

import itertools
import os
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

import config
from feature_extraction import ConvNeXtFeatureWrapper


# ---------------------------------------------------------------------------
# Grad-CAM core
# ---------------------------------------------------------------------------

def compute_gradcam(
    wrapper: ConvNeXtFeatureWrapper,
    image: torch.Tensor,
    target_class_idx: int,
    device: str = config.DEVICE,
) -> np.ndarray:
    """
    Compute Grad-CAM heatmap for a single image.

    Parameters
    ----------
    wrapper          : ConvNeXtFeatureWrapper
    image            : [1, C, H, W] tensor (normalized, on CPU or device)
    target_class_idx : classifier head index to visualize

    Returns
    -------
    heatmap : np.ndarray [h, w] (spatial size of last conv feature map, typically 7×7)
    """
    image = image.to(device)

    # Run backbone to get spatial features
    spatial, _ = wrapper.extract_spatial_and_features(image)  # [1, 1024, H, W]
    spatial = spatial.detach().requires_grad_(True)            # enable grad

    # Reconstruct global features from spatial (differentiable w.r.t. spatial)
    B, C, Hf, Wf = spatial.shape
    x_pool = spatial.mean([-2, -1])                          # [1, 1024]
    x0 = spatial.flatten(2).transpose(1, 2)                  # [1, H*W, 1024]
    combined = torch.cat([x_pool.unsqueeze(1), x0], 1)       # [1, 1+H*W, 1024]
    normed = F.layer_norm(combined, [C],
                          weight=wrapper._norm_weight,
                          bias=wrapper._norm_bias)
    cls_token = normed[:, 0, :]
    mean_patch = normed[:, 1:, :].mean(1)
    features = torch.cat([cls_token, mean_patch], 1)          # [1, 2048]

    # Forward through classifier head
    logits = wrapper.head_forward(features)                    # [1, n_classes]
    target_score = logits[0, target_class_idx]

    # Compute gradients w.r.t. spatial features
    grads = torch.autograd.grad(target_score, spatial)[0]     # [1, 1024, H, W]

    # Grad-CAM: weight channels by their gradient's global average
    weights = grads[0].mean(dim=[-2, -1])                     # [1024]
    activations = spatial[0].detach()                         # [1024, H, W]
    heatmap = (weights[:, None, None] * activations).sum(0)   # [H, W]
    heatmap = F.relu(heatmap).cpu().numpy()

    return heatmap  # [H, W]


# ---------------------------------------------------------------------------
# Feature map visualization
# ---------------------------------------------------------------------------

def extract_feature_maps(
    wrapper: ConvNeXtFeatureWrapper,
    image: torch.Tensor,
    device: str = config.DEVICE,
) -> np.ndarray:
    """
    Extract last-stage spatial feature maps for a single image.

    Returns
    -------
    feature_maps : np.ndarray [C, H, W] (e.g., [1024, 7, 7])
    """
    image = image.to(device)
    with torch.no_grad():
        spatial, _ = wrapper.extract_spatial_and_features(image)  # [1, 1024, H, W]
    return spatial[0].cpu().numpy()  # [1024, H, W]


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def _denormalize(tensor: torch.Tensor) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = tensor.permute(1, 2, 0).cpu().numpy()
    img = img * std + mean
    return np.clip(img * 255, 0, 255).astype(np.uint8)


def _overlay_heatmap(
    img_np: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    cmap: str = "jet",
) -> np.ndarray:
    from PIL import Image
    import matplotlib.cm as cm

    h, w = img_np.shape[:2]
    hmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    hmap_img = Image.fromarray((hmap * 255).astype(np.uint8))
    hmap_img = hmap_img.resize((w, h), Image.BICUBIC)
    hmap_resized = np.array(hmap_img).astype(float) / 255.0
    colormap = cm.get_cmap(cmap)
    hmap_colored = (colormap(hmap_resized)[:, :, :3] * 255).astype(np.uint8)
    return (alpha * hmap_colored + (1 - alpha) * img_np).astype(np.uint8)


def _save_gradcam_single(
    img_np: np.ndarray,
    heatmap: np.ndarray,
    title: str,
    path: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].imshow(img_np);  axes[0].set_title("Original");        axes[0].axis("off")
    axes[1].imshow(_overlay_heatmap(img_np, heatmap))
    axes[1].set_title("Grad-CAM");  axes[1].axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_gradcam_pair(
    img_np: np.ndarray,
    heatmap_true: np.ndarray,
    heatmap_confused: np.ndarray,
    true_label: str,
    confused_label: str,
    title: str,
    path: str,
) -> None:
    """3-panel: Original | GradCAM(true class) | GradCAM(confused class)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    axes[0].imshow(img_np);  axes[0].set_title("Original");  axes[0].axis("off")
    axes[1].imshow(_overlay_heatmap(img_np, heatmap_true))
    axes[1].set_title(f"GradCAM: {true_label} (true)");  axes[1].axis("off")
    axes[2].imshow(_overlay_heatmap(img_np, heatmap_confused))
    axes[2].set_title(f"GradCAM: {confused_label} (confused)");  axes[2].axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_feature_map_grid(
    img_np: np.ndarray,
    feature_maps: np.ndarray,
    title: str,
    path: str,
    top_k: int = 4,
) -> None:
    """Original + mean activation + top-K channel activations by magnitude."""
    mean_map = feature_maps.mean(axis=0)
    # Top-K channels by mean activation magnitude
    channel_magnitudes = feature_maps.mean(axis=(-2, -1))
    top_indices = np.argsort(channel_magnitudes)[::-1][:top_k]

    n_cols = 2 + top_k
    fig, axes = plt.subplots(1, n_cols, figsize=(3.5 * n_cols, 4))
    axes[0].imshow(img_np);  axes[0].set_title("Original", fontsize=8);  axes[0].axis("off")
    axes[1].imshow(_overlay_heatmap(img_np, mean_map, cmap="viridis"))
    axes[1].set_title("Mean activation", fontsize=8);  axes[1].axis("off")
    for i, ch in enumerate(top_indices):
        axes[2 + i].imshow(_overlay_heatmap(img_np, feature_maps[ch], cmap="viridis"))
        axes[2 + i].set_title(f"Ch {ch}", fontsize=8)
        axes[2 + i].axis("off")
    fig.suptitle(title, fontsize=10, y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_gradcam_analysis(
    wrapper: ConvNeXtFeatureWrapper,
    images: torch.Tensor,
    labels: torch.Tensor,
    class_names: List[str],
    confused_pairs: List[Tuple[str, str]] = config.CONFUSED_PAIRS,
    product_class_index: Dict[str, int] = config.PRODUCT_CLASS_INDEX,
    output_dir: str = config.GRADCAM_DIR,
    device: str = config.DEVICE,
    sample_subgroups: Optional[torch.Tensor] = None,
    subgroup_names: Optional[List[str]] = None,
) -> None:
    """
    Generate Grad-CAM and feature map visualizations for the custom ConvNeXt model.

    Parameters
    ----------
    wrapper             : ConvNeXtFeatureWrapper
    images              : [N, C, H, W] sample images (normalized)
    labels              : [N] integer class indices (matching class_names)
    class_names         : list of class name strings (folder names, e.g. '4799')
    confused_pairs      : list of (folder_a, folder_b) tuples to analyze
    product_class_index : folder_name → classifier head index
    output_dir          : save directory
    device              : compute device
    sample_subgroups    : [N] optional integer subgroup indices per sample
    subgroup_names      : list of subgroup name strings
    """
    os.makedirs(output_dir, exist_ok=True)
    n_images = images.shape[0]

    has_subgroups = (
        sample_subgroups is not None
        and subgroup_names is not None
        and not (len(subgroup_names) == 1 and subgroup_names[0] == "default")
    )

    def _subgroup_tag(img_idx: int) -> str:
        """Return '_<subgroup>' suffix if subgroups active, else ''."""
        if not has_subgroups:
            return ""
        sub_idx = int(sample_subgroups[img_idx].item())
        return f"_{subgroup_names[sub_idx]}"

    print(f"\n[GradCAM] Generating attributions for {n_images} sample images ...")

    # --- 1. Per-image: Grad-CAM for true class + feature maps ---
    for img_idx in range(n_images):
        img_tensor = images[img_idx : img_idx + 1]
        img_np = _denormalize(images[img_idx])
        folder_name = class_names[labels[img_idx].item()]
        cls_idx = product_class_index.get(folder_name, -1)
        sg_tag = _subgroup_tag(img_idx)
        display_name = f"{folder_name}{sg_tag.replace('_', '/', 1)}" if sg_tag else folder_name

        # Feature map visualization (always)
        try:
            fmaps = extract_feature_maps(wrapper, img_tensor, device)
            _save_feature_map_grid(
                img_np, fmaps,
                f"ConvNeXt Feature Maps — img {img_idx} [{display_name}]",
                os.path.join(output_dir, f"feature_map_img{img_idx:02d}{sg_tag}.png"),
            )
        except Exception as e:
            print(f"  [warn] Feature map failed for img {img_idx}: {e}")

        # Grad-CAM for true class (skip if index=-1)
        if cls_idx < 0:
            print(f"  img {img_idx} [{display_name}]: skipping Grad-CAM (index=-1)")
            continue
        try:
            heatmap = compute_gradcam(wrapper, img_tensor, cls_idx, device)
            _save_gradcam_single(
                img_np, heatmap,
                f"Grad-CAM [{display_name}] → class {cls_idx} — img {img_idx}",
                os.path.join(output_dir, f"gradcam_true_img{img_idx:02d}{sg_tag}.png"),
            )
        except Exception as e:
            print(f"  [warn] Grad-CAM failed for img {img_idx}: {e}")

    # --- 2. Confused pair analysis ---
    print(f"\n[GradCAM] Running confused pair analysis ({len(confused_pairs)} pairs) ...")

    # Index images by (folder_name, subgroup_tag) for richer grouping
    folder_to_img_indices: Dict[str, List[int]] = {}
    for img_idx in range(n_images):
        folder = class_names[labels[img_idx].item()]
        key = f"{folder}{_subgroup_tag(img_idx)}" if has_subgroups else folder
        folder_to_img_indices.setdefault(key, []).append(img_idx)
        # Also index by bare folder name so pair lookup still works
        folder_to_img_indices.setdefault(folder, [])
        if img_idx not in folder_to_img_indices[folder]:
            folder_to_img_indices[folder].append(img_idx)

    for pair_idx, (folder_a, folder_b) in enumerate(confused_pairs):
        idx_a = product_class_index.get(folder_a, -1)
        idx_b = product_class_index.get(folder_b, -1)
        if idx_a < 0 or idx_b < 0:
            print(f"  Skipping pair ({folder_a}, {folder_b}): one or both have index=-1")
            continue

        pair_dir = os.path.join(output_dir, f"pair_{folder_a}_vs_{folder_b}")
        os.makedirs(pair_dir, exist_ok=True)

        for folder, cls_true, cls_confused in [
            (folder_a, idx_a, idx_b),
            (folder_b, idx_b, idx_a),
        ]:
            img_indices = folder_to_img_indices.get(folder, [])
            if not img_indices:
                continue
            for img_idx in img_indices:
                img_tensor = images[img_idx : img_idx + 1]
                img_np = _denormalize(images[img_idx])
                sg_tag = _subgroup_tag(img_idx)
                try:
                    hm_true = compute_gradcam(wrapper, img_tensor, cls_true, device)
                    hm_confused = compute_gradcam(wrapper, img_tensor, cls_confused, device)
                    confused_folder = folder_a if folder == folder_b else folder_b
                    _save_gradcam_pair(
                        img_np, hm_true, hm_confused,
                        true_label=f"{folder}{sg_tag.replace('_', '/', 1)}" if sg_tag else folder,
                        confused_label=confused_folder,
                        title=(
                            f"Confused Pair: {folder_a} vs {folder_b} "
                            f"| img {img_idx} from [{folder}{sg_tag.replace('_', '/', 1) if sg_tag else ''}]"
                        ),
                        path=os.path.join(
                            pair_dir,
                            f"{folder}_img{img_idx:02d}{sg_tag}.png",
                        ),
                    )
                except Exception as e:
                    print(f"  [warn] Confused pair Grad-CAM failed for img {img_idx}: {e}")

    print(f"[GradCAM] Done. Outputs in {output_dir}")
