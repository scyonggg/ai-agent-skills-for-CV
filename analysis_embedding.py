"""
Embedding visualization for CLS features from DINOv2 and DINOv3.

For each model, runs t-SNE, UMAP, and PaCMAP on the CLS feature vectors,
producing scatter plots colored by class label.
Also generates side-by-side comparison figures (DINOv2 vs DINOv3 per method).

Outputs go to cv-analysis-results/01_feature_embedding/
"""

from __future__ import annotations

import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

import config

sns.set_theme(style="whitegrid", font_scale=1.1)
PALETTE = sns.color_palette("tab20", 20)
# Marker cycle for intra-class subgroups (one marker per subgroup type)
SUBGROUP_MARKERS = ["o", "^", "s", "D", "v", "P", "X", "*", "h", "d"]


# ---------------------------------------------------------------------------
# Dimensionality reduction
# ---------------------------------------------------------------------------

def run_tsne(features: np.ndarray, seed: int = config.RANDOM_SEED) -> np.ndarray:
    from sklearn.manifold import TSNE
    perp = min(config.TSNE_PERPLEXITY, max(5, features.shape[0] // 3 - 1))
    reducer = TSNE(n_components=2, perplexity=perp, random_state=seed, max_iter=1000)
    return reducer.fit_transform(features)


def run_umap(features: np.ndarray, seed: int = config.RANDOM_SEED) -> np.ndarray:
    import umap
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=min(config.UMAP_N_NEIGHBORS, features.shape[0] - 1),
        min_dist=config.UMAP_MIN_DIST,
        random_state=seed,
    )
    return reducer.fit_transform(features)


def run_pacmap(features: np.ndarray, seed: int = config.RANDOM_SEED) -> np.ndarray:
    import pacmap
    reducer = pacmap.PaCMAP(n_components=2, random_state=seed)
    return reducer.fit_transform(features)


METHODS = {
    "tsne": run_tsne,
    "umap": run_umap,
    "pacmap": run_pacmap,
}


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _scatter_plot(
    coords: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    title: str,
    ax: plt.Axes,
    subgroups: np.ndarray = None,
    subgroup_names: List[str] = None,
) -> None:
    """
    Scatter plot colored by class. When subgroups are present (and more than
    just "default"), marker shape further distinguishes intra-class subgroups.
    """
    has_subgroups = (
        subgroups is not None
        and subgroup_names is not None
        and not (len(subgroup_names) == 1 and subgroup_names[0] == "default")
    )

    from matplotlib.lines import Line2D

    if not has_subgroups:
        for cls_idx, cls_name in enumerate(class_names):
            mask = labels == cls_idx
            if not mask.any():
                continue
            ax.scatter(
                coords[mask, 0], coords[mask, 1],
                label=cls_name, alpha=0.7, s=20,
                color=PALETTE[cls_idx % len(PALETTE)], linewidths=0,
            )
        ax.legend(loc="best", markerscale=2, framealpha=0.8)
    else:
        # Draw points (no per-combo legend labels — handled by proxy legend below)
        for cls_idx, cls_name in enumerate(class_names):
            for sub_idx, sub_name in enumerate(subgroup_names):
                mask = (labels == cls_idx) & (subgroups == sub_idx)
                if not mask.any():
                    continue
                marker = SUBGROUP_MARKERS[sub_idx % len(SUBGROUP_MARKERS)]
                ax.scatter(
                    coords[mask, 0], coords[mask, 1],
                    alpha=0.7, s=25,
                    color=PALETTE[cls_idx % len(PALETTE)],
                    marker=marker, linewidths=0,
                )

        # Compact two-part legend: class colors + subgroup markers
        handles: List = []
        for cls_idx, cls_name in enumerate(class_names):
            if (labels == cls_idx).any():
                handles.append(Line2D(
                    [0], [0], marker="o", color="w",
                    markerfacecolor=PALETTE[cls_idx % len(PALETTE)],
                    markersize=8, label=cls_name,
                ))
        non_default_subs = [(i, n) for i, n in enumerate(subgroup_names) if n != "default"]
        for sub_idx, sub_name in non_default_subs:
            handles.append(Line2D(
                [0], [0], marker=SUBGROUP_MARKERS[sub_idx % len(SUBGROUP_MARKERS)],
                color="w", markerfacecolor="gray",
                markersize=8, label=f"[{sub_name}]",
            ))
        n_cols = max(1, len(handles) // 15)
        if len(class_names) > 20:
            ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1),
                      ncol=n_cols, fontsize=7, markerscale=1.5, framealpha=0.8,
                      borderaxespad=0)
        else:
            ax.legend(handles=handles, loc="best", ncol=n_cols,
                      fontsize=8, markerscale=1.5, framealpha=0.8)

    ax.set_title(title, fontsize=12, pad=8)
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")


def _save_single(
    coords: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    title: str,
    path: str,
    subgroups: np.ndarray = None,
    subgroup_names: List[str] = None,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    _scatter_plot(coords, labels, class_names, title, ax, subgroups, subgroup_names)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_comparison(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    title_a: str,
    title_b: str,
    model_pair_label: str,
    path: str,
    subgroups: np.ndarray = None,
    subgroup_names: List[str] = None,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    _scatter_plot(coords_a, labels, class_names, title_a, axes[0], subgroups, subgroup_names)
    _scatter_plot(coords_b, labels, class_names, title_b, axes[1], subgroups, subgroup_names)
    fig.suptitle(f"Comparison: {model_pair_label}", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_embedding_analysis(
    features_dict: Dict[str, np.ndarray],
    labels: np.ndarray,
    class_names: List[str],
    output_dir: str = config.EMBED_DIR,
    subgroups: np.ndarray = None,
    subgroup_names: List[str] = None,
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Run t-SNE, UMAP, PaCMAP for each model in features_dict.

    Parameters
    ----------
    features_dict  : {"model_name": np.ndarray [N, D], ...}
    labels         : np.ndarray [N], integer class indices
    class_names    : list of class name strings
    output_dir     : where to save plots
    subgroups      : np.ndarray [N] optional integer subgroup indices.
                     When provided, marker shape distinguishes intra-class
                     subgroups (board vs tray) while color still encodes class.
    subgroup_names : list[str], names for each subgroup index

    Returns
    -------
    coords_dict : {"model_name": {"tsne": ..., "umap": ..., "pacmap": ...}, ...}
    """
    os.makedirs(output_dir, exist_ok=True)
    coords_dict: Dict[str, Dict[str, np.ndarray]] = {}

    model_names = list(features_dict.keys())

    for model_name, features in features_dict.items():
        print(f"\n[Embedding] Running reductions for {model_name} ...")
        coords_dict[model_name] = {}

        for method_name, reduce_fn in METHODS.items():
            print(f"  {method_name.upper()} ...", end=" ", flush=True)
            coords = reduce_fn(features)
            coords_dict[model_name][method_name] = coords
            print("done")

            title = f"{model_name.upper()} — {method_name.upper()}"
            out_path = os.path.join(output_dir, f"{model_name}_{method_name}.png")
            _save_single(coords, labels, class_names, title, out_path,
                         subgroups, subgroup_names)
            print(f"    Saved: {out_path}")

    # Pairwise side-by-side comparisons (all NmodelsC2 pairs)
    import itertools
    for m1, m2 in itertools.combinations(model_names, 2):
        for method_name in METHODS:
            if method_name in coords_dict[m1] and method_name in coords_dict[m2]:
                comp_path = os.path.join(output_dir, f"comparison_{m1}_vs_{m2}_{method_name}.png")
                _save_comparison(
                    coords_dict[m1][method_name],
                    coords_dict[m2][method_name],
                    labels,
                    class_names,
                    f"{m1.upper()} — {method_name.upper()}",
                    f"{m2.upper()} — {method_name.upper()}",
                    f"{m1} vs {m2}",
                    comp_path,
                    subgroups, subgroup_names,
                )
                print(f"  Comparison saved: {comp_path}")

    # PCA overview (2 components, fast and complementary to nonlinear methods)
    print("\n[Embedding] Running PCA overview ...")
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=config.RANDOM_SEED)

    for m, feats in features_dict.items():
        coords_pca = pca.fit_transform(feats)
        evr = pca.explained_variance_ratio_
        _save_single(
            coords_pca, labels, class_names,
            f"{m.upper()} PCA (EVR: {evr[0]:.1%}, {evr[1]:.1%})",
            os.path.join(output_dir, f"{m}_pca.png"),
            subgroups, subgroup_names,
        )

    # Pairwise PCA comparisons
    for m1, m2 in itertools.combinations(model_names, 2):
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        for ax, m in zip(axes, [m1, m2]):
            coords_pca = pca.fit_transform(features_dict[m])
            evr = pca.explained_variance_ratio_
            _scatter_plot(
                coords_pca, labels, class_names,
                f"{m.upper()} PCA (EVR: {evr[0]:.1%}, {evr[1]:.1%})", ax,
                subgroups, subgroup_names,
            )
        fig.suptitle(f"PCA Comparison: {m1} vs {m2}", fontsize=13, y=1.01)
        fig.tight_layout()
        pca_path = os.path.join(output_dir, f"comparison_{m1}_vs_{m2}_pca.png")
        fig.savefig(pca_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  PCA comparison saved: {pca_path}")

    return coords_dict
