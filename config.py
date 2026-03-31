import os
import torch

# Paths
IMAGE_DIR = "inference_images_260320_260322"
CKPT_DIR = "ckpts"
OUTPUT_DIR = "result_inference_images_260320_260322"

DINOV2_CKPT = os.path.join(CKPT_DIR, "dinov2_vitb14_reg4_pretrain.pth")
DINOV3_CKPT = os.path.join(CKPT_DIR, "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth")
CUSTOM_CKPT = os.path.join(CKPT_DIR, "BEMEALBAKERY_bemealbakerykyodae_classification_20260323_051728_v5m.torchscript")
CUSTOM_CONFIG = os.path.join(CKPT_DIR, "config.json")
DINOV3_CONVNEXT_CKPT = os.path.join(CKPT_DIR, "dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth")

# Output subdirectories
EMBED_DIR = os.path.join(OUTPUT_DIR, "01_feature_embedding")
DIST_DIR = os.path.join(OUTPUT_DIR, "02_feature_distance")
ATTR_DIR = os.path.join(OUTPUT_DIR, "03_attribution_maps")
GRADCAM_DIR = os.path.join(OUTPUT_DIR, "04_gradcam_attribution")

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# DataLoader
BATCH_SIZE = 32
NUM_WORKERS = 4
IMAGE_SIZE = 224  # divisible by both patch14 (16x16=256 patches) and patch16 (14x14=196 patches)

# Per-model architecture config
MODEL_CONFIGS = {
    "dinov2": {
        "hub_repo": "facebookresearch/dinov2",
        "hub_name": "dinov2_vitb14_reg",   # reg4 variant
        "timm_name": "vit_base_patch14_dinov2.lvd142m",
        "patch_size": 14,
        "num_registers": 4,      # [CLS, REG×4, PATCHES] → seq_len = 1+4+256 = 261
        "has_attention": True,
        "has_gradcam": False,
    },
    "dinov3": {
        "hub_repo": "facebookresearch/dinov3",
        "hub_name": "dinov3_vitb16",
        "timm_name": "vit_base_patch16_224",
        "patch_size": 16,
        "num_registers": 0,
        "has_attention": True,
        "has_gradcam": False,
    },
    "custom_convnext": {
        "type": "torchscript_convnext",
        "has_attention": False,   # CNN — no self-attention mechanism
        "has_gradcam": True,
        "num_registers": 0,
    },
    "dinov3_convnext": {
        "type": "pretrained_convnext",
        "hub_repo": "facebookresearch/dinov3",
        "hub_name": "dinov3_convnext_base",
        "has_attention": False,   # CNN — no self-attention mechanism
        "has_gradcam": False,     # pretrained backbone only, no classifier head
        "num_registers": 0,
    },
}

# Attribution map sampling
N_SAMPLE_IMAGES = 8  # balanced across classes

# Embedding reduction
TSNE_PERPLEXITY = 30
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1

# Distance analysis
MAX_COSINE_PAIRS = 2000  # max pairwise samples to avoid O(N^2) blowup
MAX_SUBGROUPS = 10       # soft cap; more subgroups work but visual quality degrades

# Class selection — set to a list of folder names to restrict analysis to a subset,
# or None to include all classes discovered in IMAGE_DIR.
# Example: SELECTED_CLASSES = ["4799", "4800", "4802", "4816", "4820", "4821"]
SELECTED_CLASSES = ["4788", "4789", "4790", "4791", "4957", "4799", "4800", "4802", "4816", "4820", "4821"]

RANDOM_SEED = 42

# Confused SKU pairs for Grad-CAM targeted analysis
# Group 1: {4799, 4800, 4802, 4816} — all 4C2 = 6 pairs
# Group 2: {4820, 4821} — 1 pair
CONFUSED_PAIRS = [
    ("4788", "4789"), ("4788", "4790"), ("4788", "4791"), ("4788", "4957"),
    ("4789", "4790"), ("4789", "4791"), ("4789", "4957"),
    ("4790", "4791"), ("4790", "4957"),
    ("4791", "4957"),
    ("4799", "4800"), ("4799", "4802"), ("4799", "4816"),
    ("4800", "4802"), ("4800", "4816"), ("4802", "4816"),
    ("4820", "4821"),
]

def _build_product_class_index(config_path: str) -> dict:
    """
    Build folder_name → classifier head output position mapping.

    The head has 62 outputs, one per training class. Head position i corresponds
    to the i-th class when all 62 product_list keys are sorted alphabetically
    (matching PyTorch ImageFolder's class ordering).

    Products whose product_list["index"] == -1 (tray, utensils — non-product
    classes) are mapped to -1 so Grad-CAM is skipped for them.
    """
    import json as _json
    with open(config_path) as _f:
        _data = _json.load(_f)
    _product_list = _data["product_list"]
    _sorted_keys = sorted(_product_list.keys())  # same order as ImageFolder
    _mapping = {}
    for _pos, _folder in enumerate(_sorted_keys):
        if _product_list[_folder]["index"] == -1:
            _mapping[_folder] = -1  # non-product class — skip Grad-CAM
        else:
            _mapping[_folder] = _pos
    return _mapping

# folder_name → classifier head output position (0-61, or -1 to skip Grad-CAM)
# Computed dynamically from config.json so it stays in sync if product_list changes.
PRODUCT_CLASS_INDEX = _build_product_class_index(CUSTOM_CONFIG)
