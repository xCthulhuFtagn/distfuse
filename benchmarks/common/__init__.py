"""Shared benchmark engine for DistFuse standardized evaluations.

This package houses the reusable components defined in ``benchmarks/PROTOCOL.md``
and Phase 1 of ``docs/arxiv-v1-plan.md``:

- ``datasets``: deterministic loaders for UEA, UCR (via ``aeon``), and real
  time-series panels (e.g., S&P 500, BDG2).
- ``background``: background injection (OOD, IAAFT surrogates, singletons)
  and multiplicative scale-stress generators.
- ``baselines_ts``: classical and distance-based time-series clustering
  wrappers (k-means, k-Shape, KASBA, k-medoids).
- ``baselines_density``: feature- and graph-based density/fusion baselines
  (catch22 + HDBSCAN/PLSCAN, Scattering + PLSCAN, SNF, kNN + Leiden).
- ``thresholds``: label-free internal threshold selectors (DBCV, DISCO,
  PLSCAN, A5m).
- ``runner``: cached, resumable benchmark execution with wall-time and peak-RAM
  accounting.
- ``stats``: statistical significance tests, outlier-aware clustering metrics,
  and critical difference (CD) diagram generation.
"""

from __future__ import annotations

from . import (
    background,
    baselines_density,
    baselines_ts,
    datasets,
    runner,
    stats,
    thresholds,
)
from .background import (
    apply_scale_stress,
    build_public_donor_pool,
    inject_background,
    load_ood_donor,
    make_iaaft_surrogates,
    make_ood_background,
    make_singleton_outliers,
)
from .baselines_density import (
    DENSITY_METHODS,
    snf_fuse,
)
from .baselines_density import run_method as run_density_method
from .baselines_ts import (
    TS_BASELINE_METHODS,
    abstain_by_confidence,
)
from .baselines_ts import run_method as run_ts_method
from .datasets import (
    HOLDOUT3_DATASETS,
    INJECTION_SEEDS_HOLDOUT3,
    INJECTION_SEEDS_PUBLIC,
    PUBLIC_DATASETS,
    SCALE_SEED_HOLDOUT3,
    SCALE_SEED_PUBLIC,
    SYNTH_DEV_SEEDS,
    SYNTH_HOLDOUT3_SEEDS,
    UCR_HOLDOUT3,
    UCR_PUBLIC,
    UEA_HOLDOUT3,
    UEA_PUBLIC,
    UEA_PUBLIC_CORE,
    UEA_PUBLIC_EXTREME,
    DatasetBundle,
    assert_not_holdout3,
    check_optional_panel,
    load_bdg2,
    load_sp500,
    load_ucr,
    load_uea,
)
from .runner import (
    METRIC_KEYS,
    SINGLE_THREAD_ENV,
    SUMMARY_CSV_COLUMNS,
    BenchmarkRunner,
    compute_aggregates,
    enforce_single_thread_env,
    evaluate_run,
    make_cache_key,
    resolve_registered_method,
    run_single_isolated,
    write_metrics_json,
    write_summary_csv,
)
from .stats import (
    friedman_wilcoxon_holm,
    outlier_f_star,
    paired_wilcoxon,
    plot_cd_diagram,
    sign_test,
)
from .thresholds import (
    ALL_SELECTORS,
    dbcv_score,
    disco_samples,
    disco_score,
    select_stage1_thresholds,
)

__all__ = [
    "ALL_SELECTORS",
    "BenchmarkRunner",
    "DENSITY_METHODS",
    "DatasetBundle",
    "HOLDOUT3_DATASETS",
    "INJECTION_SEEDS_HOLDOUT3",
    "INJECTION_SEEDS_PUBLIC",
    "METRIC_KEYS",
    "PUBLIC_DATASETS",
    "SCALE_SEED_HOLDOUT3",
    "SCALE_SEED_PUBLIC",
    "SINGLE_THREAD_ENV",
    "SUMMARY_CSV_COLUMNS",
    "SYNTH_DEV_SEEDS",
    "SYNTH_HOLDOUT3_SEEDS",
    "TS_BASELINE_METHODS",
    "UCR_HOLDOUT3",
    "UCR_PUBLIC",
    "UEA_HOLDOUT3",
    "UEA_PUBLIC",
    "UEA_PUBLIC_CORE",
    "UEA_PUBLIC_EXTREME",
    "abstain_by_confidence",
    "apply_scale_stress",
    "assert_not_holdout3",
    "background",
    "baselines_density",
    "baselines_ts",
    "build_public_donor_pool",
    "check_optional_panel",
    "compute_aggregates",
    "datasets",
    "dbcv_score",
    "disco_samples",
    "disco_score",
    "enforce_single_thread_env",
    "evaluate_run",
    "friedman_wilcoxon_holm",
    "inject_background",
    "load_bdg2",
    "load_ood_donor",
    "load_sp500",
    "load_ucr",
    "load_uea",
    "make_cache_key",
    "make_iaaft_surrogates",
    "make_singleton_outliers",
    "outlier_f_star",
    "paired_wilcoxon",
    "plot_cd_diagram",
    "resolve_registered_method",
    "run_density_method",
    "run_single_isolated",
    "run_ts_method",
    "runner",
    "select_stage1_thresholds",
    "sign_test",
    "snf_fuse",
    "stats",
    "thresholds",
    "write_metrics_json",
    "write_summary_csv",
]
