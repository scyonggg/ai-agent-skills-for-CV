"""
Load DINOv2 (ViT-B/14) and DINOv3 (ViT-B/16) models from local .pth checkpoints.

Loading strategy (tried in order):
  1. torch.hub.load from facebookresearch/{dinov2,dinov3} (downloads code only, not weights)
  2. timm.create_model fallback (if hub unavailable)

In both cases, pretrained=False so we load our local checkpoint weights.
"""

import torch
import torch.nn as nn

import config


def _load_state_dict(model: nn.Module, ckpt_path: str) -> nn.Module:
    """Load a state dict from ckpt_path into model, handling common key mismatches."""
    state_dict = torch.load(ckpt_path, map_location="cpu")

    # Unwrap common checkpoint wrappers
    for key in ("model", "state_dict", "teacher", "student"):
        if isinstance(state_dict, dict) and key in state_dict:
            state_dict = state_dict[key]
            break

    # Strip 'module.' prefix from DataParallel / DDP checkpoints
    if any(k.startswith("module.") for k in state_dict):
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

    # Try strict load; fall back to non-strict if there are mismatches
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  [warn] Missing keys ({len(missing)}): {missing[:5]}{'...' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"  [warn] Unexpected keys ({len(unexpected)}): {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")
    return model


def _hub_load(repo: str, model_name: str) -> nn.Module:
    """Load model architecture from torch.hub (no weights)."""
    return torch.hub.load(repo, model_name, pretrained=False)


def _timm_load(timm_name: str) -> nn.Module:
    """Fallback: construct ViT-B/14 via timm."""
    import timm
    return timm.create_model(timm_name, pretrained=False)


def load_dinov2(ckpt_path: str = config.DINOV2_CKPT, device: str = config.DEVICE) -> nn.Module:
    """Load DINOv2 ViT-B/14 from a local checkpoint."""
    print(f"Loading DINOv2 from {ckpt_path} ...")
    try:
        # model = _hub_load("facebookresearch/dinov2", "dinov2_vitb14")
        model = _hub_load('facebookresearch/dinov2', 'dinov2_vitb14_reg')
        print("  Architecture loaded via torch.hub (facebookresearch/dinov2)")
    except Exception as e:
        print(f"  torch.hub failed ({e}), falling back to timm")
        model = _timm_load("vit_base_patch14_dinov2.lvd142m")

    model = _load_state_dict(model, ckpt_path)
    model = model.eval().to(device)
    print(f"  DINOv2 ready on {device}")
    return model


def load_custom_convnext(
    ckpt_path: str = config.CUSTOM_CKPT,
    device: str = config.DEVICE,
) -> "torch.jit.ScriptModule":
    """
    Load the custom DINOv3-ConvNeXt TorchScript model (fine-tuned for SKU classification).

    Notes
    -----
    - Hooks (register_forward_hook) are NOT supported on ScriptModules.
    - The c_wrapper submodule has a hardcoded CUDA dependency
      (torch.to(..., torch.device("cuda"))), so model(x) on CPU raises an error.
      We bypass this by manually reconstructing the backbone forward via
      ConvNeXtFeatureWrapper in feature_extraction.py.
    - model(x) returns a list of 5 tensors:
        [head_out, head_bg_out, head_empty_out, c_wrapper_product_ids, c_wrapper_scores]
      where:
        - head_out          [B, 62]   main classification logits, one per training
                                      class (alphabetical ImageFolder order).
        - head_bg_out       [B, 1]    background logit  (sigmoid → P(bg)).
        - head_empty_out    [B, 1]    empty-shelf logit (sigmoid → P(empty)).
        - c_wrapper_product_ids [B, 64]  deployment product IDs sorted by
                                      descending score: bg→-1, empty→-2,
                                      objects→product_list["index"] values.
        - c_wrapper_scores  [B, 64]  corresponding scores (softmax for objects,
                                      sigmoid for bg/empty).
      The c_wrapper maps head positions to product IDs using product_ids[i] =
      config.json product_list[sorted_class_i]["index"], registered at export
      time via model.register_indexes(indexes) or model.register_product_ids(indexes).
    - Classifier head: Linear(2048, 62). Head position i corresponds to the i-th
      product when all 62 product_list keys are sorted alphabetically (use
      config.PRODUCT_CLASS_INDEX for the folder → head position mapping).
    """
    print(f"Loading custom ConvNeXt from {ckpt_path} ...")
    model = torch.jit.load(ckpt_path, map_location=device)
    model = model.eval()
    print(f"  Custom ConvNeXt ready on {device}")
    return model


def _build_dinov3_convnext_base() -> nn.Module:
    """
    Construct DINOv3 ConvNeXt Base architecture from cached hub code.
    Architecture: depths=[3,3,27,3], dims=[128,256,512,1024].
    """
    import sys
    import os
    hub_cache = os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov3_main")
    if not os.path.isdir(hub_cache):
        # Download hub repo code (no weights)
        try:
            torch.hub.list("facebookresearch/dinov3")
        except Exception:
            pass
    if os.path.isdir(hub_cache) and hub_cache not in sys.path:
        sys.path.insert(0, hub_cache)
    from dinov3.models.convnext import ConvNeXt
    return ConvNeXt(
        in_chans=3,
        depths=[3, 3, 27, 3],
        dims=[128, 256, 512, 1024],
        drop_path_rate=0.0,
        layer_scale_init_value=1e-6,
    )


def load_dinov3_convnext(
    ckpt_path: str = config.DINOV3_CONVNEXT_CKPT,
    device: str = config.DEVICE,
) -> nn.Module:
    """Load pretrained DINOv3 ConvNeXt Base from a local checkpoint."""
    print(f"Loading DINOv3 ConvNeXt from {ckpt_path} ...")
    try:
        model = _hub_load("facebookresearch/dinov3", "dinov3_convnext_base")
        print("  Architecture loaded via torch.hub (facebookresearch/dinov3)")
    except Exception as e:
        print(f"  torch.hub failed ({e}), falling back to direct ConvNeXt construction")
        model = _build_dinov3_convnext_base()

    model = _load_state_dict(model, ckpt_path)
    model = model.eval().to(device)
    print(f"  DINOv3 ConvNeXt ready on {device}")
    return model


def load_dinov3(ckpt_path: str = config.DINOV3_CKPT, device: str = config.DEVICE) -> nn.Module:
    """Load DINOv3 ViT-B/16 from a local checkpoint."""
    print(f"Loading DINOv3 from {ckpt_path} ...")
    try:
        model = _hub_load("facebookresearch/dinov3", "dinov3_vitb16")
        print("  Architecture loaded via torch.hub (facebookresearch/dinov3)")
    except Exception as e:
        print(f"  torch.hub failed ({e}), falling back to timm")
        # DINOv3 ViT-B/16 — use standard ViT-B/16 as architecture base
        model = _timm_load("vit_base_patch16_224")

    model = _load_state_dict(model, ckpt_path)
    model = model.eval().to(device)
    print(f"  DINOv3 ready on {device}")
    return model
