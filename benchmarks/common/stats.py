"""Statistical analysis, outlier-aware external validation, and CD diagrams.

Implements:
- ``outlier_f_star``: Exact ``F^*_{wo}`` external clustering comparison
  measure with outliers from DeWolfe, Prałat, and Théberge (2026),
  *"A Pragmatic Method for Comparing Clusterings with Overlaps and Outliers"*,
  arXiv:2602.14855.
- ``paired_wilcoxon``: Two-sided Wilcoxon signed-rank test with zero-diff
  handling and win/tie/loss accounting.
- ``sign_test``: Exact two-sided binomial sign test on non-zero differences.
- ``friedman_wilcoxon_holm``: Friedman chi-square test, average ranks,
  all-pairs Wilcoxon tests with Holm–Bonferroni correction, and Nemenyi
  critical difference ``CD``.
- ``plot_cd_diagram``: Publication-ready Critical Difference (CD) diagram
  supporting 3–12+ methods without overlapping labels (SVG / PDF / PNG).
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats


def _labels_to_csr(labels: np.ndarray) -> tuple[sp.csr_matrix, np.ndarray]:
    """Convert 1D integer label vector (< 0 = outlier) to cluster indicator CSR."""
    n_objects = len(labels)
    non_outlier_mask = labels >= 0
    if not np.any(non_outlier_mask):
        return sp.csr_matrix((0, n_objects), dtype=np.float64), np.ones(
            n_objects, dtype=bool
        )
    obj_idx = np.flatnonzero(non_outlier_mask)
    _, cluster_idx = np.unique(labels[obj_idx], return_inverse=True)
    n_clusters = int(cluster_idx.max()) + 1
    data = np.ones(len(obj_idx), dtype=np.float64)
    mat = sp.csr_matrix(
        (data, (cluster_idx, obj_idx)),
        shape=(n_clusters, n_objects),
        dtype=np.float64,
    )
    return mat, ~non_outlier_mask


def outlier_f_star(y_true: np.ndarray | list[int], y_pred: np.ndarray | list[int]) -> float:
    """Compute outlier-aware ``F^*_{wo}`` similarity (arXiv:2602.14855).

    Reference:
        Ryan DeWolfe, Paweł Prałat, and François Théberge (2026).
        *A Pragmatic Method for Comparing Clusterings with Overlaps and Outliers*.
        arXiv:2602.14855v2, Section 3 & Appendix B.

    Objects with label ``< 0`` (e.g., ``-1`` background or ``-2`` abstention)
    are treated as unclustered outliers (``O^{(1)}``, ``O^{(2)}``). Objects with
    label ``>= 0`` belong to their respective cluster ``C_i``.

    Args:
        y_true: Ground-truth label array of shape ``(N,)`` (``< 0`` = outlier).
        y_pred: Predicted label array of shape ``(N,)`` (``< 0`` = outlier).

    Returns:
        Scalar similarity score in ``[0.0, 1.0]``.
    """
    y1 = np.asarray(y_true, dtype=np.int64).ravel()
    y2 = np.asarray(y_pred, dtype=np.int64).ravel()
    if y1.shape[0] != y2.shape[0]:
        raise ValueError(
            f"y_true and y_pred must have the same length, got {y1.shape[0]} vs {y2.shape[0]}"
        )
    n_objects = y1.shape[0]
    if n_objects == 0:
        return 1.0

    c1, o1_mask = _labels_to_csr(y1)
    c2, o2_mask = _labels_to_csr(y2)

    k1 = c1.shape[0]
    k2 = c2.shape[0]
    if k1 == 0 and k2 == 0:
        return 1.0

    o1_count = int(np.sum(o1_mask))
    o2_count = int(np.sum(o2_mask))
    o_intersect = int(np.sum(o1_mask & o2_mask))
    o_union = o1_count + o2_count - o_intersect
    o_fs = (o_intersect / o_union) if o_union > 0 else 0.0

    alpha = 1.0 - (o1_count / n_objects)
    beta = 1.0 - (o2_count / n_objects)

    if k1 == 0:
        # C^(1) is empty => O^(1) = X, alpha = 0, F^*(C_j, empty) = 0 => fs_rw = 0.
        fs_l_wo = o_fs
        fs_r_wo = (1.0 - beta) * o_fs
        return float(0.5 * (fs_l_wo + fs_r_wo))
    if k2 == 0:
        # C^(2) is empty => O^(2) = X, beta = 0, F^*(C_i, empty) = 0 => fs_lw = 0.
        fs_l_wo = (1.0 - alpha) * o_fs
        fs_r_wo = o_fs
        return float(0.5 * (fs_l_wo + fs_r_wo))

    c1_sizes = np.asarray(c1.sum(axis=1), dtype=np.float64).reshape(-1)
    c1_props = c1_sizes / np.sum(c1_sizes)
    c2_sizes = np.asarray(c2.sum(axis=1), dtype=np.float64).reshape(-1)
    c2_props = c2_sizes / np.sum(c2_sizes)

    intersect = c1 @ c2.T
    if intersect.nnz == 0:
        fs_lw = 0.0
        fs_rw = 0.0
    else:
        nz = intersect.copy()
        nz.data[:] = 1.0
        row_sizes = sp.diags(c1_sizes)
        col_sizes = sp.diags(c2_sizes)
        union = row_sizes @ nz + nz @ col_sizes - intersect
        union.data = 1.0 / union.data
        fs = intersect.multiply(union)

        fs_l = fs.max(axis=1).toarray().reshape(-1)
        fs_lw = float(np.sum(fs_l * c1_props))
        fs_r = fs.max(axis=0).toarray().reshape(-1)
        fs_rw = float(np.sum(fs_r * c2_props))

    fs_l_wo = (1.0 - alpha) * o_fs + alpha * fs_lw
    fs_r_wo = (1.0 - beta) * o_fs + beta * fs_rw
    return float(0.5 * (fs_l_wo + fs_r_wo))


def paired_wilcoxon(
    x: np.ndarray | list[float],
    y: np.ndarray | list[float],
) -> dict[str, float | int]:
    """Two-sided paired Wilcoxon signed-rank test with zero-diff handling.

    Computes ``diff = x - y``. Pairs with ``diff == 0`` are excluded from
    signed-rank computation (``zero_method='wilcox'``) and counted as ties.
    If all differences are zero, returns ``statistic=0.0`` and ``p_value=1.0``.
    """
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.shape != ya.shape:
        raise ValueError(f"x and y must have identical shapes, got {xa.shape} vs {ya.shape}")
    if xa.size == 0:
        raise ValueError("x and y must be non-empty")
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
        raise ValueError("x and y must contain only finite values")

    diff = xa - ya
    wins = int(np.sum(diff > 0.0))
    ties = int(np.sum(diff == 0.0))
    losses = int(np.sum(diff < 0.0))
    n_nonzero = wins + losses

    if n_nonzero == 0:
        stat = 0.0
        p_value = 1.0
    else:
        res = stats.wilcoxon(
            diff, zero_method="wilcox", alternative="two-sided", method="auto"
        )
        stat = float(res.statistic)
        p_value = float(res.pvalue)

    return {
        "statistic": stat,
        "p_value": p_value,
        "median_diff": float(np.median(diff)),
        "mean_diff": float(np.mean(diff)),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "n_total": int(xa.size),
        "n_nonzero": n_nonzero,
    }


def sign_test(
    x: np.ndarray | list[float],
    y: np.ndarray | list[float],
) -> dict[str, float | int]:
    """Exact two-sided binomial sign test on non-zero paired differences ``x - y``."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.shape != ya.shape:
        raise ValueError(f"x and y must have identical shapes, got {xa.shape} vs {ya.shape}")
    if xa.size == 0:
        raise ValueError("x and y must be non-empty")
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
        raise ValueError("x and y must contain only finite values")

    diff = xa - ya
    wins = int(np.sum(diff > 0.0))
    ties = int(np.sum(diff == 0.0))
    losses = int(np.sum(diff < 0.0))
    n_nonzero = wins + losses

    if n_nonzero == 0:
        p_value = 1.0
    else:
        p_value = float(
            stats.binomtest(wins, n=n_nonzero, p=0.5, alternative="two-sided").pvalue
        )

    return {
        "p_value": p_value,
        "median_diff": float(np.median(diff)),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "n_total": int(xa.size),
        "n_nonzero": n_nonzero,
    }


def _holm_bonferroni(p_values: np.ndarray) -> np.ndarray:
    """Step-down Holm–Bonferroni p-value adjustment preserving order."""
    m = len(p_values)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p_values)
    sorted_p = p_values[order]
    multipliers = np.arange(m, 0, -1, dtype=np.float64)
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(sorted_p * multipliers))
    adj = np.empty_like(adj_sorted)
    adj[order] = adj_sorted
    return adj


def _prepare_scores_df(
    scores_df: pd.DataFrame,
    higher_is_better: bool,
    nan_policy: Literal["penalize", "drop"],
) -> tuple[pd.DataFrame, int, int]:
    """Validate and apply explicit NaN/timeout handling to a dataset x method matrix."""
    if not isinstance(scores_df, pd.DataFrame):
        raise TypeError("scores_df must be a pandas DataFrame")
    if scores_df.shape[1] < 2:
        raise ValueError("scores_df must have at least 2 method columns")
    n_total = int(scores_df.shape[0])
    if n_total == 0:
        raise ValueError("scores_df must have at least 1 dataset row")

    df = scores_df.astype(np.float64).copy()
    if nan_policy == "drop":
        df = df.dropna(axis=0, how="any")
    elif nan_policy == "penalize":
        # Drop rows where every method failed, penalize partial failures with worst rank.
        df = df.dropna(axis=0, how="all")
        for idx in df.index:
            row = df.loc[idx]
            if row.isna().any():
                valid = row.dropna()
                span = max(float(valid.max() - valid.min()), 1.0)
                penalty = (
                    float(valid.min()) - span
                    if higher_is_better
                    else float(valid.max()) + span
                )
                df.loc[idx] = row.fillna(penalty)
    else:
        raise ValueError(f"Unknown nan_policy={nan_policy!r}; expected 'penalize' or 'drop'")

    n_used = int(df.shape[0])
    if n_used == 0:
        raise ValueError("No usable dataset rows remain after applying nan_policy")
    return df, n_total, n_used


def _maximal_cliques_bron_kerbosch(adj: np.ndarray) -> list[list[int]]:
    """Find all maximal cliques of size >= 2 in an undirected graph."""
    n = adj.shape[0]
    neighbors = [set(np.flatnonzero(adj[i]).tolist()) - {i} for i in range(n)]
    cliques: list[list[int]] = []

    def bk(r: set[int], p: set[int], x: set[int]) -> None:
        if not p and not x:
            if len(r) >= 2:
                cliques.append(sorted(r))
            return
        pivot = max(p | x, key=lambda u: len(neighbors[u] & p))
        for v in list(p - neighbors[pivot]):
            bk(r | {v}, p & neighbors[v], x & neighbors[v])
            p.remove(v)
            x.add(v)

    bk(set(), set(range(n)), set())
    cliques.sort(key=lambda c: (c[0], c[-1], len(c)))
    return cliques


def _cliques_nemenyi(ranks: np.ndarray, cd: float) -> list[list[int]]:
    """Find maximal contiguous cliques for sorted ranks under Nemenyi CD."""
    k = len(ranks)
    intervals: list[tuple[int, int]] = []
    for i in range(k):
        j = i
        while j + 1 < k and (ranks[j + 1] - ranks[i]) < cd:
            j += 1
        if j > i:
            if not any(a <= i and j <= b for a, b in intervals):
                intervals.append((i, j))
    return [list(range(a, b + 1)) for a, b in intervals]


def friedman_wilcoxon_holm(
    scores_df: pd.DataFrame,
    higher_is_better: bool = True,
    alpha: float = 0.05,
    nan_policy: Literal["penalize", "drop"] = "penalize",
) -> dict[str, Any]:
    """Run Friedman test, average ranks, Wilcoxon–Holm post-hoc, and Nemenyi CD.

    Args:
        scores_df: DataFrame with datasets as rows and methods as columns.
        higher_is_better: Whether larger values indicate better performance.
        alpha: Family-wise significance level (default ``0.05``).
        nan_policy: How to handle ``NaN`` entries (e.g. timeouts):
            ``'penalize'`` assigns worst score per dataset row;
            ``'drop'`` removes incomplete rows.

    Returns:
        Dictionary containing:
        - ``friedman_stat``: Friedman chi-square statistic.
        - ``friedman_p``: Friedman p-value.
        - ``avg_ranks``: ``pd.Series`` of average ranks sorted best-to-worst.
        - ``nemenyi_cd``: Nemenyi critical difference ``CD`` at ``alpha``.
        - ``pairwise``: ``pd.DataFrame`` of all pairwise Wilcoxon tests with
          raw and Holm–Bonferroni adjusted p-values.
        - ``cliques_wilcoxon_holm``: Maximal cliques (lists of method names)
          of statistically indistinguishable methods under Wilcoxon–Holm.
        - ``cliques_nemenyi``: Maximal cliques under Nemenyi ``CD``.
        - ``n_datasets_total``, ``n_datasets_used``, ``n_methods``, ``alpha``,
          ``nan_policy``, ``higher_is_better``.
    """
    work_df, n_total, n_used = _prepare_scores_df(
        scores_df, higher_is_better=higher_is_better, nan_policy=nan_policy
    )
    methods = list(work_df.columns)
    k = len(methods)

    ranks_df = work_df.rank(axis=1, ascending=not higher_is_better, method="average")
    avg_ranks = ranks_df.mean(axis=0).sort_values(ascending=True)
    ordered_methods = list(avg_ranks.index)

    if k >= 3:
        arrays = [work_df[col].to_numpy(dtype=np.float64) for col in methods]
        f_res = stats.friedmanchisquare(*arrays)
        friedman_stat = 0.0 if np.isnan(f_res.statistic) else float(f_res.statistic)
        friedman_p = 1.0 if np.isnan(f_res.pvalue) else float(f_res.pvalue)
    else:
        # Friedman with k=2 reduces to a sign test; report Wilcoxon / chisq cleanly.
        w2 = paired_wilcoxon(
            work_df[methods[0]].to_numpy(), work_df[methods[1]].to_numpy()
        )
        friedman_stat = float(w2["statistic"])
        friedman_p = float(w2["p_value"])

    pair_rows: list[dict[str, Any]] = []
    for m_a, m_b in combinations(ordered_methods, 2):
        w = paired_wilcoxon(
            work_df[m_a].to_numpy(dtype=np.float64),
            work_df[m_b].to_numpy(dtype=np.float64),
        )
        pair_rows.append(
            {
                "method_a": m_a,
                "method_b": m_b,
                "rank_a": float(avg_ranks[m_a]),
                "rank_b": float(avg_ranks[m_b]),
                "rank_diff": float(avg_ranks[m_b] - avg_ranks[m_a]),
                "statistic": w["statistic"],
                "p_raw": w["p_value"],
                "median_diff": w["median_diff"],
                "wins": w["wins"],
                "ties": w["ties"],
                "losses": w["losses"],
            }
        )

    pairwise_df = pd.DataFrame(pair_rows)
    if not pairwise_df.empty:
        p_holm = _holm_bonferroni(pairwise_df["p_raw"].to_numpy(dtype=np.float64))
        pairwise_df["p_holm"] = p_holm
        pairwise_df["significant"] = pairwise_df["p_holm"] < alpha
    else:
        pairwise_df["p_holm"] = pd.Series(dtype=np.float64)
        pairwise_df["significant"] = pd.Series(dtype=bool)

    q_alpha = float(stats.studentized_range.ppf(1.0 - alpha, k, np.inf) / np.sqrt(2.0))
    nemenyi_cd = float(q_alpha * np.sqrt((k * (k + 1)) / (6.0 * n_used)))

    idx_map = {m: i for i, m in enumerate(ordered_methods)}
    adj = np.ones((k, k), dtype=bool)
    for row in pairwise_df.itertuples(index=False):
        if row.significant:
            ia, ib = idx_map[row.method_a], idx_map[row.method_b]
            adj[ia, ib] = False
            adj[ib, ia] = False
    cliques_wh_idx = _maximal_cliques_bron_kerbosch(adj)
    cliques_wh = [[ordered_methods[i] for i in grp] for grp in cliques_wh_idx]

    cliques_nem_idx = _cliques_nemenyi(avg_ranks.to_numpy(dtype=np.float64), nemenyi_cd)
    cliques_nem = [[ordered_methods[i] for i in grp] for grp in cliques_nem_idx]

    return {
        "friedman_stat": friedman_stat,
        "friedman_p": friedman_p,
        "avg_ranks": avg_ranks,
        "nemenyi_cd": nemenyi_cd,
        "pairwise": pairwise_df,
        "cliques_wilcoxon_holm": cliques_wh,
        "cliques_nemenyi": cliques_nem,
        "n_datasets_total": n_total,
        "n_datasets_used": n_used,
        "n_methods": k,
        "alpha": float(alpha),
        "nan_policy": nan_policy,
        "higher_is_better": bool(higher_is_better),
    }


def _save_figure_multi(fig: plt.Figure, out_path: str | Path) -> list[Path]:
    """Save matplotlib figure cleanly to ``out_path`` (creating parent dirs)."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, bbox_inches="tight", dpi=300)
    return [target]


def plot_cd_diagram(
    scores_df: pd.DataFrame,
    out_path: str | Path,
    *,
    title: str = "",
    higher_is_better: bool = True,
    alpha: float = 0.05,
    method: Literal["wilcoxon_holm", "nemenyi"] = "wilcoxon_holm",
    nan_policy: Literal["penalize", "drop"] = "penalize",
) -> dict[str, Any]:
    """Render a publication-ready Critical Difference (CD) diagram.

    Supports 3–12+ methods without overlapping text labels. Rank ``1`` (best)
    is placed on the right following Demšar (2006) convention, with elbow
    connectors, crisp rank annotations, colorblind-safe Okabe-Ito accents,
    and horizontal clique bars joining statistically indistinguishable methods.

    Args:
        scores_df: DataFrame with datasets as rows and methods as columns.
        out_path: Output path (e.g. ``.svg``, ``.pdf``, or ``.png``).
        title: Optional plot title.
        higher_is_better: Passed to :func:`friedman_wilcoxon_holm`.
        alpha: Significance level (default ``0.05``).
        method: Clique criterion: ``'wilcoxon_holm'`` or ``'nemenyi'``.
        nan_policy: Missing/timeout handling passed to :func:`friedman_wilcoxon_holm`.

    Returns:
        The summary dict returned by :func:`friedman_wilcoxon_holm`, augmented
        with ``'out_path'`` and ``'method'``.
    """
    if method not in ("wilcoxon_holm", "nemenyi"):
        raise ValueError(f"Unknown method={method!r}; expected 'wilcoxon_holm' or 'nemenyi'")

    res = friedman_wilcoxon_holm(
        scores_df,
        higher_is_better=higher_is_better,
        alpha=alpha,
        nan_policy=nan_policy,
    )
    avg_ranks: pd.Series = res["avg_ranks"]
    ordered_methods = list(avg_ranks.index)
    ranks = avg_ranks.to_numpy(dtype=np.float64)
    k = len(ordered_methods)
    cd = float(res["nemenyi_cd"])

    cliques: list[list[str]] = (
        res["cliques_wilcoxon_holm"]
        if method == "wilcoxon_holm"
        else res["cliques_nemenyi"]
    )
    name_to_rank = {m: float(avg_ranks[m]) for m in ordered_methods}

    # Split sorted methods: best half -> right side (near rank 1), worst half -> left side.
    # Ordered top-to-bottom from outermost rank inward so elbow connectors never cross.
    n_right = (k + 1) // 2
    right_methods = ordered_methods[:n_right]
    left_methods = list(reversed(ordered_methods[n_right:]))

    n_rows_side = max(len(left_methods), len(right_methods), 1)
    n_cliques = len(cliques)

    # Vertical coordinate layout (in arbitrary data units, y increases upward):
    # Top header (title + CD/Friedman info) > axis_y > clique bars > elbow labels.
    row_step = 0.52
    bar_step = 0.24
    bars_height = max(0.35, (n_cliques + 0.6) * bar_step)
    labels_height = n_rows_side * row_step + 0.35
    axis_y = labels_height + bars_height
    top_pad = 1.05 if (method == "nemenyi" or title) else 0.70
    y_max = axis_y + top_pad

    fig_height = max(3.0, 1.3 + 0.44 * n_rows_side + 0.22 * n_cliques)
    max_name_len = max((len(str(m)) for m in ordered_methods), default=8)
    fig_width = max(7.8, 5.2 + 0.14 * max_name_len)

    # Okabe-Ito colorblind-safe accents.
    accent_best = "#0072B2"
    ink = "#1F2937"
    muted = "#4B5563"
    clique_color = "#111827"

    with plt.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    ):
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        ax.set_axis_off()

        # Map rank r in [1, k] -> x coordinate with rank 1 on the RIGHT.
        # Reserve generous horizontal margins for left/right labels.
        x_margin = max(2.2, 0.13 * max_name_len + 1.0)
        x_axis_left = 1.0
        x_axis_right = float(k)

        # Using inverted rank axis coordinates: x_pos = (k + 1) - r,
        # so r = k sits at x = 1 (left) and r = 1 sits at x = k (right).
        def r2x(r: float) -> float:
            return float(k + 1) - float(r)

        ax.set_xlim(1.0 - x_margin, float(k) + x_margin)
        ax.set_ylim(0.0, y_max)

        # Draw main horizontal rank axis.
        ax.plot([1.0, float(k)], [axis_y, axis_y], color=ink, lw=1.4, zorder=3)
        for tick in range(1, k + 1):
            tx = r2x(float(tick))
            ax.plot([tx, tx], [axis_y, axis_y + 0.11], color=ink, lw=1.1, zorder=3)
            ax.text(
                tx,
                axis_y + 0.16,
                f"{tick}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                color=ink,
            )
            if tick < k:
                hx = r2x(tick + 0.5)
                ax.plot([hx, hx], [axis_y, axis_y + 0.06], color=muted, lw=0.8, zorder=3)

        # Axis label & title.
        ax.text(
            0.5 * (1.0 + k),
            axis_y + 0.44,
            "Average Rank (1 = best)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            color=muted,
        )

        # CD scale bar (top-left of axis) or stats subtitle.
        if method == "nemenyi":
            cd_x0 = 1.0
            cd_x1 = min(float(k), 1.0 + cd)
            cd_y = axis_y + 0.55
            ax.plot([cd_x0, cd_x1], [cd_y, cd_y], color=accent_best, lw=2.2)
            ax.plot([cd_x0, cd_x0], [cd_y - 0.06, cd_y + 0.06], color=accent_best, lw=1.6)
            ax.plot([cd_x1, cd_x1], [cd_y - 0.06, cd_y + 0.06], color=accent_best, lw=1.6)
            ax.text(
                0.5 * (cd_x0 + cd_x1),
                cd_y + 0.09,
                f"CD = {cd:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color=accent_best,
            )

        # Draw clique bars between axis_y and labels.
        for c_idx, clique in enumerate(cliques):
            c_ranks = [name_to_rank[m] for m in clique]
            xs = [r2x(r) for r in c_ranks]
            bar_y = axis_y - 0.24 - c_idx * bar_step
            ax.plot(
                [min(xs) - 0.04, max(xs) + 0.04],
                [bar_y, bar_y],
                color=clique_color,
                lw=3.0,
                solid_capstyle="round",
                zorder=4,
            )
            ax.scatter(
                xs,
                [bar_y] * len(xs),
                color=clique_color,
                s=18,
                zorder=5,
            )

        # Draw elbow connectors and method labels on right (best) and left (worst).
        x_label_right = float(k) + 0.35
        x_label_left = 1.0 - 0.35

        for idx, m in enumerate(right_methods):
            r = name_to_rank[m]
            rx = r2x(r)
            ly = labels_height - idx * row_step
            is_best = idx == 0
            col = accent_best if is_best else ink
            fw = "bold" if is_best else "normal"
            ax.plot([rx, rx, x_label_right - 0.08], [axis_y, ly, ly], color=col, lw=1.0, zorder=2)
            ax.scatter([rx], [axis_y], color=col, s=16, zorder=4)
            ax.text(
                x_label_right,
                ly,
                f"{m} ({r:.2f})",
                ha="left",
                va="center",
                fontsize=9.2,
                fontweight=fw,
                color=col,
            )

        for idx, m in enumerate(left_methods):
            r = name_to_rank[m]
            rx = r2x(r)
            ly = labels_height - idx * row_step
            ax.plot([rx, rx, x_label_left + 0.08], [axis_y, ly, ly], color=ink, lw=1.0, zorder=2)
            ax.scatter([rx], [axis_y], color=ink, s=16, zorder=4)
            ax.text(
                x_label_left,
                ly,
                f"{m} ({r:.2f})",
                ha="right",
                va="center",
                fontsize=9.2,
                color=ink,
            )

        footer = (
            f"Friedman χ²={res['friedman_stat']:.2f}, p={res['friedman_p']:.2e} | "
            f"{'Wilcoxon–Holm' if method == 'wilcoxon_holm' else 'Nemenyi'} "
            f"(α={alpha:g}, N={res['n_datasets_used']}/{res['n_datasets_total']})"
        )
        fig.text(0.5, 0.01, footer, ha="center", va="bottom", fontsize=8.0, color=muted)

        if title:
            ax.set_title(title, fontsize=11.0, fontweight="bold", color=ink, pad=10)

        _save_figure_multi(fig, out_path)
        plt.close(fig)

    res_out = dict(res)
    res_out["out_path"] = str(out_path)
    res_out["method"] = method
    return res_out


__all__ = [
    "outlier_f_star",
    "paired_wilcoxon",
    "sign_test",
    "friedman_wilcoxon_holm",
    "plot_cd_diagram",
]
