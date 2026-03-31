"""
Feature extraction utilities for DINOv2/v3 ViT models and custom ConvNeXt TorchScript model.

Operations:
  1. extract_cls_features        — CLS token embeddings for ViT models (full dataset)
  2. extract_attention_maps      — raw attention weights per layer (ViT models only)
  3. ConvNeXtFeatureWrapper      — wraps ScriptModule for manual backbone feature extraction
  4. extract_convnext_features   — [B, 2048] features from custom ConvNeXt (full dataset)

Attention capture strategy (ViT)
---------------------------------
DINOv2/v3 may use xformers MemEffAttention which does NOT return attention weights.
We temporarily monkey-patch each attention block's forward method to compute and
store softmax attention weights, then restore the original forward after extraction.

ConvNeXt extraction strategy
------------------------------
TorchScript ScriptModules do NOT support register_forward_hook(). The model also has
a hardcoded CUDA dependency in its c_wrapper submodule. We manually reconstruct the
backbone forward by calling individual submodules sequentially (downsample_layers[i],
stages[i]), then build the feature as: cat([cls_token, mean(patch_tokens)]) → [B, 2048].
"""

from __future__ import annotations

import types
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

import config


# ---------------------------------------------------------------------------
# CLS feature extraction
# ---------------------------------------------------------------------------

def extract_cls_features(
    model: nn.Module,
    loader,
    device: str = config.DEVICE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract CLS token features for the entire dataset.

    Returns
    -------
    features : np.ndarray, shape [N, D]
    labels   : np.ndarray, shape [N]
    """
    all_features = []
    all_labels = []

    # Hook to capture the output of the final norm layer
    captured = {}

    def _hook(module, input, output):
        # output: [B, seq_len, D]; take CLS token (index 0)
        captured["cls"] = output[:, 0, :].detach().cpu()

    # Attach hook to the last LayerNorm (norm) in the ViT
    hook_handle = _attach_final_norm_hook(model, _hook)

    model.eval()
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Extracting CLS features"):
            images = images.to(device)
            _ = model(images)
            all_features.append(captured["cls"].float().numpy())
            all_labels.append(labels.numpy())

    hook_handle.remove()

    return np.concatenate(all_features, axis=0), np.concatenate(all_labels, axis=0)


def _attach_final_norm_hook(model: nn.Module, hook_fn) -> torch.utils.hooks.RemovableHook:
    """
    Attach a forward hook to the last LayerNorm (or norm) in the ViT.
    Tries common attribute names used by DINOv2 / timm ViT implementations.
    """
    for attr in ("norm", "fc_norm", "norm_pre"):
        if hasattr(model, attr):
            layer = getattr(model, attr)
            if isinstance(layer, nn.LayerNorm):
                return layer.register_forward_hook(hook_fn)

    # Fallback: find the last LayerNorm in the model
    last_ln = None
    for module in model.modules():
        if isinstance(module, nn.LayerNorm):
            last_ln = module
    if last_ln is None:
        raise RuntimeError("Could not find a LayerNorm to hook for CLS extraction.")
    return last_ln.register_forward_hook(hook_fn)


# ---------------------------------------------------------------------------
# Attention weight extraction
# ---------------------------------------------------------------------------

def extract_attention_maps(
    model: nn.Module,
    images: torch.Tensor,
    device: str = config.DEVICE,
) -> List[List[np.ndarray]]:
    """
    Extract attention weight matrices for a batch of images.

    Returns a list of length B (batch size), where each element is a list of
    L numpy arrays (one per transformer layer), each of shape [num_heads, seq_len, seq_len].

    Processing is done one image at a time to avoid OOM (1370x1370 attention matrices).
    """
    results = []
    for i in range(images.shape[0]):
        img = images[i : i + 1].to(device)  # [1, C, H, W]
        attn_per_layer = _extract_single_image_attention(model, img)
        results.append(attn_per_layer)
    return results


def _extract_single_image_attention(
    model: nn.Module,
    image: torch.Tensor,
) -> List[np.ndarray]:
    """
    Run one image through the model with monkey-patched attention blocks,
    collecting attention weights from every transformer layer.

    Returns list of length L, each [num_heads, seq_len, seq_len].
    """
    attn_blocks = _get_attention_blocks(model)
    original_forwards = {}
    collected_weights = {}

    # Monkey-patch each attention block to capture weights
    for idx, attn_module in enumerate(attn_blocks):
        original_forwards[idx] = attn_module.forward
        collected_weights[idx] = None

        def make_patched_forward(block_idx, orig_forward, attn_mod):
            def patched_forward(x, *args, **kwargs):
                return _attention_forward_with_capture(
                    attn_mod, x, block_idx, collected_weights, *args, **kwargs
                )
            return patched_forward

        attn_module.forward = make_patched_forward(idx, attn_module.forward, attn_module)

    model.eval()
    try:
        with torch.no_grad():
            _ = model(image)
    finally:
        # Always restore original forwards
        for idx, attn_module in enumerate(attn_blocks):
            attn_module.forward = original_forwards[idx]

    # Collect results in layer order
    result = []
    for idx in range(len(attn_blocks)):
        w = collected_weights.get(idx)
        if w is not None:
            result.append(w.cpu().numpy()[0])  # remove batch dim -> [heads, seq, seq]
        else:
            result.append(None)
    return result


def _attention_forward_with_capture(
    attn_module: nn.Module,
    x: torch.Tensor,
    block_idx: int,
    collected: dict,
    *args,
    **kwargs
) -> torch.Tensor:
    """
    A replacement attention forward that explicitly computes softmax attention
    weights and stores them, regardless of whether the original uses xformers.

    Supports DINOv2-style (qkv projection) and timm-style (separate q/k/v) modules.
    """
    B, N, C = x.shape

    # Try to get qkv from common attribute names
    if hasattr(attn_module, "qkv"):
        qkv = attn_module.qkv(x)
        num_heads = getattr(attn_module, "num_heads", 1)  # Fallback to 1 if not found
        head_dim = C // num_heads
        qkv = qkv.reshape(B, N, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each [B, heads, N, head_dim]
    elif hasattr(attn_module, "q") and hasattr(attn_module, "k") and hasattr(attn_module, "v"):
        num_heads = getattr(attn_module, "num_heads", 1)  # Fallback to 1 if not found
        head_dim = C // num_heads
        q = attn_module.q(x).reshape(B, N, num_heads, head_dim).transpose(1, 2)
        k = attn_module.k(x).reshape(B, N, num_heads, head_dim).transpose(1, 2)
        v = attn_module.v(x).reshape(B, N, num_heads, head_dim).transpose(1, 2)
    else:
        raise RuntimeError(
            f"Cannot extract qkv from attention module at block {block_idx}: "
            f"unknown attribute layout. Attributes: {list(attn_module.__dict__.keys())}"
        )

    scale = head_dim ** -0.5
    attn_weights = (q @ k.transpose(-2, -1)) * scale  # [B, heads, N, N]
    
    # Attention mask
    attn_mask = kwargs.get('attn_mask', None)
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            # If it's a boolean mask (assume False means mask out)
            attn_weights.masked_fill_(~attn_mask, float('-inf'))
        else:
            # If it's an additive mask (like DINO/xformers bias)
            attn_weights = attn_weights + attn_mask

    attn_weights = attn_weights.softmax(dim=-1)        # [B, heads, N, N]

    # Store weights (detached, keep on same device)
    collected[block_idx] = attn_weights.detach()

    # Compute output
    out = (attn_weights @ v).transpose(1, 2).reshape(B, N, C)

    # Apply output projection if present
    if hasattr(attn_module, "proj"):
        out = attn_module.proj(out)
        if hasattr(attn_module, "proj_drop"):
            out = attn_module.proj_drop(out)
    elif hasattr(attn_module, "out_proj"):
        out = attn_module.out_proj(out)

    return out


def _get_attention_blocks(model: nn.Module) -> List[nn.Module]:
    """
    Find all attention sub-modules inside transformer blocks.
    Tries common attribute paths used by DINOv2 and timm ViT.
    """
    # DINOv2 / timm: model.blocks is a ModuleList of Block, each with .attn
    if hasattr(model, "blocks"):
        attn_blocks = []
        for block in model.blocks:
            if hasattr(block, "attn"):
                attn_blocks.append(block.attn)
        if attn_blocks:
            return attn_blocks

    raise RuntimeError(
        "Cannot locate transformer attention blocks. "
        "Expected model.blocks[i].attn structure (DINOv2/timm ViT)."
    )


# ---------------------------------------------------------------------------
# Custom ConvNeXt TorchScript feature extraction
# ---------------------------------------------------------------------------

class ConvNeXtFeatureWrapper:
    """
    Manually reconstructs the forward pass of the custom DINOv3-ConvNeXt TorchScript model
    to extract the 2048-dim backbone feature (input0 = cat([cls_token, mean(patch_tokens)])).

    TorchScript ScriptModules do NOT support register_forward_hook(), so we call each
    backbone submodule sequentially and replicate the LayerNorm + token concatenation logic
    read from the serialized TorchScript code.

    Feature shape: [B, 2048]  (cls_token [B,1024] ++ mean_patch [B,1024])
    Spatial features: [B, 1024, H, W] from the last backbone stage (before norm/pool).
    """

    def __init__(self, model: "torch.jit.ScriptModule") -> None:
        self._model = model
        # Cache submodule references for fast repeated access
        mods = dict(model.named_modules())
        self._ds = [mods[f"downsample_layers.{i}"] for i in range(4)]
        self._st = [mods[f"stages.{i}"] for i in range(4)]
        self._norm_weight = model.norm.weight   # [D]
        self._norm_bias = model.norm.bias       # [D]

    def _backbone_spatial(self, x: torch.Tensor) -> torch.Tensor:
        """Run backbone stages; return spatial feature map [B, C, H, W]."""
        for i in range(4):
            x = self._ds[i](x)
            x = self._st[i](x)
        return x  # [B, 1024, H, W]

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute [B, 2048] features:
          1. backbone → [B, 1024, H, W]
          2. x_pool = mean(spatial, [-2,-1]) → [B, 1024]  (acts as CLS)
          3. x0 = spatial.flatten(2).T → [B, H*W, 1024]  (patch tokens)
          4. combined = cat([x_pool.unsqueeze(1), x0], 1) → [B, 1+H*W, 1024]
          5. LayerNorm → [B, 1+H*W, 1024]
          6. cls_token = normed[:, 0, :]          → [B, 1024]
          7. mean_patch = normed[:, 1:, :].mean(1) → [B, 1024]
          8. feature = cat([cls_token, mean_patch], 1) → [B, 2048]
        """
        spatial = self._backbone_spatial(x)              # [B, 1024, H, W]
        x_pool = spatial.mean([-2, -1])                  # [B, 1024]
        x0 = spatial.flatten(2).transpose(1, 2)          # [B, H*W, 1024]
        combined = torch.cat([x_pool.unsqueeze(1), x0], 1)  # [B, 1+H*W, 1024]
        D = combined.shape[-1]
        normed = F.layer_norm(combined, [D], weight=self._norm_weight, bias=self._norm_bias)
        cls_token = normed[:, 0, :]                      # [B, 1024]
        mean_patch = normed[:, 1:, :].mean(1)            # [B, 1024]
        return torch.cat([cls_token, mean_patch], 1)     # [B, 2048]

    def extract_spatial_and_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (spatial_features [B, 1024, H, W], features [B, 2048]).
        Used by Grad-CAM (needs spatial map for gradient computation).
        """
        spatial = self._backbone_spatial(x)
        x_pool = spatial.mean([-2, -1])
        x0 = spatial.flatten(2).transpose(1, 2)
        combined = torch.cat([x_pool.unsqueeze(1), x0], 1)
        D = combined.shape[-1]
        normed = F.layer_norm(combined, [D], weight=self._norm_weight, bias=self._norm_bias)
        cls_token = normed[:, 0, :]
        mean_patch = normed[:, 1:, :].mean(1)
        features = torch.cat([cls_token, mean_patch], 1)
        return spatial, features

    def head_forward(self, features: torch.Tensor) -> torch.Tensor:
        """Apply the classifier head to features [B, 2048] → logits [B, n_classes]."""
        return F.linear(features, self._model.head.weight, self._model.head.bias)


def extract_convnext_features(
    wrapper: ConvNeXtFeatureWrapper,
    loader,
    device: str = config.DEVICE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract 2048-dim backbone features from the custom ConvNeXt model for the full dataset.

    Parameters
    ----------
    wrapper : ConvNeXtFeatureWrapper (created from the loaded ScriptModule)
    loader  : DataLoader
    device  : compute device

    Returns
    -------
    features : np.ndarray [N, 2048]
    labels   : np.ndarray [N]
    """
    all_features = []
    all_labels = []

    for images, labels in tqdm(loader, desc="Extracting ConvNeXt features"):
        images = images.to(device)
        with torch.no_grad():
            feats = wrapper.extract_features(images)
        all_features.append(feats.float().cpu().numpy())
        all_labels.append(labels.numpy())

    return np.concatenate(all_features, axis=0), np.concatenate(all_labels, axis=0)
