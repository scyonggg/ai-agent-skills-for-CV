"""
Feature distance and similarity analysis for DINOv2 vs DINOv3 CLS features.

Analyses:
  1. Linear CKA between the two models' feature spaces (scalar similarity)
  2. Cosine similarity distributions: intra-class vs inter-class, per model
  3. Per-class feature statistics: centroid distance (L2 + cosine), intra-class spread

Outputs go to cv-analysis-results/02_feature_distance/
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import config

sns.set_theme(style="whitegrid", font_scale=1.1)


# ---------------------------------------------------------------------------
# CKA
# ---------------------------------------------------------------------------

def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Compute Linear Centered Kernel Alignment between X [N, D1] and Y [N, D2].
    Returns scalar in [0, 1]; 1 = identical representations.
    """
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)
    hsic_xy = np.linalg.norm(X.T @ Y, "fro") ** 2
    hsic_xx = np.linalg.norm(X.T @ X, "fro") ** 2
    hsic_yy = np.linalg.norm(Y.T @ Y, "fro") ** 2
    denom = np.sqrt(hsic_xx * hsic_yy)
    return float(hsic_xy / denom) if denom > 0 else 0.0


# ---------------------------------------------------------------------------
# Cosine similarity distributions
# ---------------------------------------------------------------------------

def _cosine_similarity_pairs(
    features: np.ndarray,
    labels: np.ndarray,
    max_pairs: int = config.MAX_COSINE_PAIRS,
    seed: int = config.RANDOM_SEED,
    subgroups: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute pairwise cosine similarities split by class/subgroup membership.

    Returns
    -------
    intra_sims  : similarities for same-class, same-subgroup pairs
                  (or all intra-class pairs when subgroups is None)
    cross_sims  : similarities for same-class, different-subgroup pairs
                  (empty array when subgroups is None or all in same subgroup)
    inter_sims  : similarities for different-class pairs
    """
    rng = np.random.default_rng(seed)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    feats_norm = features / (norms + 1e-8)

    n = len(features)
    intra_pairs = []
    cross_pairs = []   # same class, different subgroup
    inter_pairs = []

    for i in range(n):
        for j in range(i + 1, n):
            if labels[i] == labels[j]:
                if subgroups is not None and subgroups[i] != subgroups[j]:
                    cross_pairs.append((i, j))
                else:
                    intra_pairs.append((i, j))
            else:
                inter_pairs.append((i, j))

    def _subsample(pairs):
        if len(pairs) > max_pairs:
            idxs = rng.choice(len(pairs), size=max_pairs, replace=False)
            return [pairs[k] for k in idxs]
        return pairs

    intra_pairs = _subsample(intra_pairs)
    cross_pairs = _subsample(cross_pairs)
    inter_pairs = _subsample(inter_pairs)

    _sim = lambda pairs: np.array([feats_norm[i] @ feats_norm[j] for i, j in pairs]) if pairs else np.array([])
    return _sim(intra_pairs), _sim(cross_pairs), _sim(inter_pairs)


def _plot_cosine_dist(
    intra_sims: np.ndarray,
    inter_sims: np.ndarray,
    model_name: str,
    output_path: str,
    cross_sims: np.ndarray = None,
) -> None:
    """
    KDE plot of cosine similarity distributions.
    When cross_sims is provided (and non-empty), plots a 3-distribution figure:
      intra-subgroup (blue) / cross-subgroup (orange) / inter-class (red).
    Otherwise plots the standard 2-distribution figure.
    """
    has_cross = cross_sims is not None and len(cross_sims) > 0
    fig, ax = plt.subplots(figsize=(8, 5))
    intra_label = "Intra-subgroup" if has_cross else "Intra-class"
    sns.kdeplot(intra_sims, ax=ax, label=intra_label, fill=True, alpha=0.4, color="steelblue")
    if has_cross:
        sns.kdeplot(cross_sims, ax=ax, label="Cross-subgroup (same class)",
                    fill=True, alpha=0.4, color="darkorange")
    sns.kdeplot(inter_sims, ax=ax, label="Inter-class", fill=True, alpha=0.4, color="tomato")
    ax.set_xlabel("Cosine Similarity")
    ax.set_ylabel("Density")
    ax.set_title(f"{model_name.upper()} — Cosine Similarity Distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-class feature statistics
# ---------------------------------------------------------------------------

def _per_class_stats(
    features: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    subgroups: np.ndarray = None,
    subgroup_names: List[str] = None,
) -> pd.DataFrame:
    """
    Returns a DataFrame with per-class centroid, intra-class std (mean over dims).
    When subgroups are provided, also adds per-subgroup spread and cross-subgroup
    centroid distance for classes that have more than one subgroup.
    """
    rows = []
    centroids = {}
    for cls_idx, cls_name in enumerate(class_names):
        mask = labels == cls_idx
        cls_feats = features[mask]
        centroid = cls_feats.mean(axis=0)
        centroids[cls_idx] = centroid
        spread = cls_feats.std(axis=0).mean()
        row: Dict = {"class": cls_name, "n_samples": int(mask.sum()), "intra_spread": spread}

        # Per-subgroup breakdown
        if subgroups is not None and subgroup_names is not None:
            sub_centroids = {}
            for sub_idx, sub_name in enumerate(subgroup_names):
                sub_mask = mask & (subgroups == sub_idx)
                if not sub_mask.any():
                    continue
                sub_feats = features[sub_mask]
                sub_centroids[sub_idx] = sub_feats.mean(axis=0)
                row[f"spread_{sub_name}"] = float(sub_feats.std(axis=0).mean())
                row[f"n_{sub_name}"] = int(sub_mask.sum())
            # Cross-subgroup centroid distances
            import itertools as _itertools
            sub_keys = list(sub_centroids.keys())
            if len(sub_keys) >= 2:
                if len(sub_keys) <= 5:
                    # Few subgroups: emit individual pairwise columns
                    for si, sj in _itertools.combinations(range(len(sub_keys)), 2):
                        ci_v = sub_centroids[sub_keys[si]]
                        cj_v = sub_centroids[sub_keys[sj]]
                        sn_i = subgroup_names[sub_keys[si]]
                        sn_j = subgroup_names[sub_keys[sj]]
                        l2 = float(np.linalg.norm(ci_v - cj_v))
                        ni_n = np.linalg.norm(ci_v)
                        nj_n = np.linalg.norm(cj_v)
                        cos_d = 1.0 - float(ci_v @ cj_v) / (ni_n * nj_n + 1e-8)
                        row[f"cross_sub_l2_{sn_i}_vs_{sn_j}"] = l2
                        row[f"cross_sub_cos_{sn_i}_vs_{sn_j}"] = cos_d
                else:
                    # Many subgroups (>5): aggregate to avoid column explosion
                    l2s, cos_ds = [], []
                    for si, sj in _itertools.combinations(range(len(sub_keys)), 2):
                        ci_v = sub_centroids[sub_keys[si]]
                        cj_v = sub_centroids[sub_keys[sj]]
                        l2s.append(float(np.linalg.norm(ci_v - cj_v)))
                        ni_n = np.linalg.norm(ci_v)
                        nj_n = np.linalg.norm(cj_v)
                        cos_ds.append(1.0 - float(ci_v @ cj_v) / (ni_n * nj_n + 1e-8))
                    row["cross_sub_l2_mean"] = float(np.mean(l2s))
                    row["cross_sub_cos_mean"] = float(np.mean(cos_ds))

        rows.append(row)

    # Inter-class centroid distances (pairwise)
    cls_indices = list(centroids.keys())
    for i in range(len(cls_indices)):
        for j in range(i + 1, len(cls_indices)):
            ci, cj = cls_indices[i], cls_indices[j]
            l2_dist = float(np.linalg.norm(centroids[ci] - centroids[cj]))
            ni, nj = np.linalg.norm(centroids[ci]), np.linalg.norm(centroids[cj])
            cos_dist = 1.0 - float(centroids[ci] @ centroids[cj]) / (ni * nj + 1e-8)
            for row in rows:
                if row["class"] == class_names[ci]:
                    row[f"centroid_l2_vs_{class_names[cj]}"] = l2_dist
                    row[f"centroid_cos_dist_vs_{class_names[cj]}"] = cos_dist

    return pd.DataFrame(rows)


def _plot_per_class_stats(df: pd.DataFrame, model_name: str, output_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.barplot(data=df, x="class", y="intra_spread", ax=axes[0], palette="tab20")
    axes[0].set_title(f"{model_name.upper()} — Intra-class Feature Spread")
    axes[0].set_ylabel("Mean Std across Dims")

    # Centroid L2 distance columns
    l2_cols = [c for c in df.columns if c.startswith("centroid_l2")]
    if l2_cols:
        vals = df[l2_cols[0]].dropna().values
        axes[1].bar([f"L2 ({l2_cols[0].split('vs_')[-1]})"], [vals.mean()], color="steelblue")
        axes[1].set_title(f"{model_name.upper()} — Centroid Distance")
        axes[1].set_ylabel("Distance")
    else:
        axes[1].text(0.5, 0.5, "N/A", ha="center", va="center", transform=axes[1].transAxes)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CKA heatmap between all model-layer pairs (optional, if multi-layer features provided)
# ---------------------------------------------------------------------------

def _plot_cka_bar(cka_scores: Dict[str, float], output_path: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    models = list(cka_scores.keys())
    scores = [cka_scores[m] for m in models]
    sns.barplot(x=models, y=scores, ax=ax, palette="muted")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Linear CKA")
    ax.set_title("Feature Space Similarity (Linear CKA)")
    for i, s in enumerate(scores):
        ax.text(i, s + 0.01, f"{s:.3f}", ha="center", fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_distance_analysis(
    features_dict: Dict[str, np.ndarray],
    labels: np.ndarray,
    class_names: List[str],
    output_dir: str = config.DIST_DIR,
    subgroups: np.ndarray = None,
    subgroup_names: List[str] = None,
) -> Dict:
    """
    Run all feature distance analyses.

    Parameters
    ----------
    features_dict  : {"dinov2": [N, D], "dinov3": [N, D]}
    labels         : [N] integer class indices
    class_names    : list of class name strings
    subgroups      : [N] optional integer subgroup indices
    subgroup_names : list of subgroup name strings

    Returns
    -------
    metrics : dict with CKA score and per-model cosine similarity stats
    """
    os.makedirs(output_dir, exist_ok=True)
    metrics = {}

    has_subgroups = (
        subgroups is not None
        and subgroup_names is not None
        and not (len(subgroup_names) == 1 and subgroup_names[0] == "default")
    )

    model_names = list(features_dict.keys())

    # 1. Linear CKA — all pairwise combinations
    import itertools
    cka_scores = {}
    for m1, m2 in itertools.combinations(model_names, 2):
        cka_score = linear_cka(features_dict[m1], features_dict[m2])
        key = f"{m1}_vs_{m2}"
        cka_scores[key] = cka_score
        print(f"\n[Distance] Linear CKA ({m1} vs {m2}): {cka_score:.4f}")
    if cka_scores:
        metrics["cka"] = cka_scores
        _plot_cka_bar(
            {k.replace("_vs_", " vs "): v for k, v in cka_scores.items()},
            os.path.join(output_dir, "cka_score.png"),
        )

    # 2. Cosine similarity distributions per model
    print("\n[Distance] Computing cosine similarity distributions ...")
    cosine_stats = {}
    sg_arg = subgroups if has_subgroups else None
    for model_name, features in features_dict.items():
        intra_sims, cross_sims, inter_sims = _cosine_similarity_pairs(
            features, labels, subgroups=sg_arg
        )
        stats: Dict = {
            "intra_mean": float(intra_sims.mean()),
            "intra_std": float(intra_sims.std()),
            "inter_mean": float(inter_sims.mean()),
            "inter_std": float(inter_sims.std()),
            "separation": float(intra_sims.mean() - inter_sims.mean()),
        }
        if has_subgroups and len(cross_sims) > 0:
            stats["cross_mean"] = float(cross_sims.mean())
            stats["cross_std"] = float(cross_sims.std())
            stats["separation_sub"] = float(intra_sims.mean() - cross_sims.mean())
            stats["separation_cls"] = float(intra_sims.mean() - inter_sims.mean())
        cosine_stats[model_name] = stats
        print(f"  {model_name}: intra={intra_sims.mean():.4f}±{intra_sims.std():.4f}  "
              f"inter={inter_sims.mean():.4f}±{inter_sims.std():.4f}  "
              f"sep={stats['separation']:.4f}"
              + (f"  cross={cross_sims.mean():.4f}±{cross_sims.std():.4f}" if has_subgroups and len(cross_sims) > 0 else ""))
        _plot_cosine_dist(
            intra_sims, inter_sims, model_name,
            os.path.join(output_dir, f"{model_name}_cosine_dist.png"),
            cross_sims=cross_sims if has_subgroups else None,
        )
    metrics["cosine"] = cosine_stats

    # Pairwise side-by-side cosine comparison
    # Cache computed similarities to avoid recomputation
    cosine_cache = {}
    for model_name in model_names:
        cosine_cache[model_name] = _cosine_similarity_pairs(
            features_dict[model_name], labels, subgroups=sg_arg
        )

    for m1, m2 in itertools.combinations(model_names, 2):
        intra1, cross1, inter1 = cosine_cache[m1]
        intra2, cross2, inter2 = cosine_cache[m2]
        fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=True)
        for ax, model_name, intra, cross, inter in [
            (axes[0], m1, intra1, cross1, inter1),
            (axes[1], m2, intra2, cross2, inter2),
        ]:
            intra_label = "Intra-subgroup" if (has_subgroups and len(cross) > 0) else "Intra-class"
            sns.kdeplot(intra, ax=ax, label=intra_label, fill=True, alpha=0.4, color="steelblue")
            if has_subgroups and len(cross) > 0:
                sns.kdeplot(cross, ax=ax, label="Cross-subgroup (same class)",
                            fill=True, alpha=0.4, color="darkorange")
            sns.kdeplot(inter, ax=ax, label="Inter-class", fill=True, alpha=0.4, color="tomato")
            ax.set_title(f"{model_name.upper()}")
            ax.set_xlabel("Cosine Similarity")
            ax.legend()
        fig.suptitle(f"Cosine Similarity: {m1} vs {m2}", fontsize=13)
        axes[0].set_ylabel("Density")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"comparison_cosine_{m1}_vs_{m2}.png"), dpi=150)
        plt.close(fig)

    # 3. Per-class feature statistics
    print("\n[Distance] Computing per-class feature statistics ...")
    all_stats = {}
    for model_name, features in features_dict.items():
        df = _per_class_stats(features, labels, class_names,
                              subgroups=sg_arg, subgroup_names=subgroup_names)
        all_stats[model_name] = df
        csv_path = os.path.join(output_dir, f"{model_name}_class_stats.csv")
        df.to_csv(csv_path, index=False)
        print(f"  {model_name} stats saved: {csv_path}")
        _plot_per_class_stats(
            df, model_name,
            os.path.join(output_dir, f"{model_name}_class_stats.png"),
        )
    metrics["class_stats"] = {k: v.to_dict() for k, v in all_stats.items()}

    # Combined class stats bar chart (all models)
    if len(model_names) >= 2:
        colors = ["steelblue", "darkorange", "forestgreen", "orchid"]
        fig, ax = plt.subplots(figsize=(max(9, len(class_names) * 1.5), 5))
        x = np.arange(len(class_names))
        n = len(model_names)
        total_w = 0.8
        w = total_w / n
        for i, model_name in enumerate(model_names):
            spreads = [
                all_stats[model_name].loc[
                    all_stats[model_name]["class"] == c, "intra_spread"
                ].values[0]
                for c in class_names
            ]
            offset = (i - n / 2 + 0.5) * w
            ax.bar(x + offset, spreads, w, label=model_name.upper(),
                   color=colors[i % len(colors)])
        ax.set_xticks(x)
        ax.set_xticklabels(class_names, rotation=30, ha="right")
        ax.set_ylabel("Intra-class Feature Spread (mean std)")
        ax.set_title("Per-class Intra-class Spread: All Models")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "comparison_class_spread.png"), dpi=150)
        plt.close(fig)

    return metrics
