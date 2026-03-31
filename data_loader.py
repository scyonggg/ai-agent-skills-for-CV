import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

import config


def build_transform(image_size: int = config.IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(image_size, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def _extract_subgroups(dataset, image_dir: str = config.IMAGE_DIR):
    """
    Parse intra-class subgroup labels from file paths.

    Supported layouts (auto-detected per sample):
      images/<class>/<file>              → subgroup = "default"
      images/<class>/<subgroup>/<file>   → subgroup = "<subgroup>"

    Classes without subdirectories get subgroup "default". Classes with
    subdirectories (e.g., board/, tray/) get the subdirectory name.
    Both layouts may coexist across different classes in the same dataset.

    Returns
    -------
    subgroup_indices : np.ndarray [N], integer index into subgroup_names per sample
    subgroup_names   : list[str], sorted unique subgroup strings
    """
    abs_root = os.path.abspath(image_dir)
    subgroup_strings = []
    for path, _ in dataset.samples:
        rel = os.path.relpath(os.path.abspath(path), abs_root)
        parts = rel.split(os.sep)
        # parts[0] = class folder, parts[-1] = filename
        # any part in between is a subgroup directory
        if len(parts) >= 3:
            subgroup_strings.append(parts[1])
        else:
            subgroup_strings.append("default")

    subgroup_names = sorted(set(subgroup_strings))
    if len(subgroup_names) > config.MAX_SUBGROUPS:
        print(f"  [warn] {len(subgroup_names)} subgroups detected "
              f"(soft cap is {config.MAX_SUBGROUPS}). "
              f"Visual quality of embedding plots may degrade.")
    name_to_idx = {name: i for i, name in enumerate(subgroup_names)}
    subgroup_indices = np.array([name_to_idx[s] for s in subgroup_strings])
    return subgroup_indices, subgroup_names


def _filter_dataset(dataset, selected_classes: list) -> None:
    """
    In-place filter of an ImageFolder dataset to keep only `selected_classes`.

    Rebuilds dataset.samples, dataset.targets, dataset.classes,
    dataset.class_to_idx, and dataset.imgs with contiguous label indices.
    """
    keep = set(selected_classes)
    missing = keep - set(dataset.classes)
    if missing:
        print(f"  [warn] Classes not found in dataset (will be skipped): {sorted(missing)}")
        keep -= missing
    if not keep:
        raise ValueError(f"None of the requested classes found in {dataset.root}.")

    new_classes = sorted(keep)
    new_class_to_idx = {c: i for i, c in enumerate(new_classes)}
    old_to_new = {dataset.class_to_idx[c]: new_class_to_idx[c] for c in new_classes}

    dataset.samples = [(p, old_to_new[t]) for p, t in dataset.samples if t in old_to_new]
    dataset.targets = [t for _, t in dataset.samples]
    dataset.classes = new_classes
    dataset.class_to_idx = new_class_to_idx
    dataset.imgs = dataset.samples  # ImageFolder alias

    print(f"  Class filter applied: {len(new_classes)} classes, {len(dataset.samples)} samples")


def get_dataset_and_loader(
    image_dir: str = config.IMAGE_DIR,
    image_size: int = config.IMAGE_SIZE,
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
    shuffle: bool = False,
    selected_classes: list = config.SELECTED_CLASSES,
) -> tuple:
    """
    Returns (dataset, loader, class_names, subgroup_indices, subgroup_names).

    - class_names[i]      : string class name for label index i
    - subgroup_indices[n] : integer subgroup index for the n-th dataset sample
    - subgroup_names[k]   : string name for subgroup index k
                            (e.g. "board", "tray", "default")

    If selected_classes is set (via config.SELECTED_CLASSES or the parameter),
    only those class folders are included in the analysis.
    """
    transform = build_transform(image_size)
    dataset = datasets.ImageFolder(image_dir, transform=transform)
    if selected_classes is not None:
        _filter_dataset(dataset, selected_classes)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=(config.DEVICE == "cuda"),
        drop_last=False,
    )
    subgroup_indices, subgroup_names = _extract_subgroups(dataset, image_dir)
    return dataset, loader, dataset.classes, subgroup_indices, subgroup_names


def get_sample_images(
    dataset,
    subgroup_indices=None,
    n_per_class: int = config.N_SAMPLE_IMAGES // 2,
) -> tuple:
    """
    Return (images [N,C,H,W], labels [N], indices [N], sample_subgroups [N]).

    Selects n_per_class samples from each class (first n_per_class in dataset order).
    sample_subgroups is a LongTensor of subgroup indices if subgroup_indices is
    provided, otherwise None.
    """
    from collections import defaultdict

    class_indices = defaultdict(list)
    for idx, (_, label) in enumerate(dataset.samples):
        class_indices[label].append(idx)

    selected_indices = []
    selected_labels = []
    for cls_idx in sorted(class_indices.keys()):
        idxs = class_indices[cls_idx][:n_per_class]
        selected_indices.extend(idxs)
        selected_labels.extend([cls_idx] * len(idxs))

    images = torch.stack([dataset[i][0] for i in selected_indices])
    labels = torch.tensor(selected_labels)

    if subgroup_indices is not None:
        sample_subgroups = torch.tensor([int(subgroup_indices[i]) for i in selected_indices])
    else:
        sample_subgroups = None

    return images, labels, selected_indices, sample_subgroups
