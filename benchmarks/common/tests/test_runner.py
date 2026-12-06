"""Tests for benchmarks.common.stats and benchmarks.common.runner."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
import pytest

from benchmarks.common.runner import (
    METRIC_KEYS,
    SUMMARY_CSV_COLUMNS,
    BenchmarkRunner,
    _resolve_distfuse_kwargs,
    apply_timeout_cap,
    evaluate_run,
    make_cache_key,
    run_single_isolated,
    write_metrics_json,
    write_summary_csv,
)
from benchmarks.common.stats import (
    friedman_wilcoxon_holm,
    outlier_f_star,
    paired_wilcoxon,
    plot_cd_diagram,
    sign_test,
)


def _fast_dummy_method(X: np.ndarray, *, noise_mode: str = "background", **kwargs) -> np.ndarray:
    """Module-level fast clustering callable for isolated subprocess tests."""
    n = X.shape[0]
    labels = np.arange(n, dtype=np.int64) % 2
    if noise_mode == "background" and n >= 4:
        labels[-1] = -1
    return labels


def _slow_dummy_method(X: np.ndarray, **kwargs) -> np.ndarray:
    """Module-level deliberately slow callable for timeout tests."""
    time.sleep(2.0)
    return np.zeros(X.shape[0], dtype=np.int64)


def _failing_dummy_method(X: np.ndarray, **kwargs) -> np.ndarray:
    """Module-level failing callable for error-handling tests."""
    raise RuntimeError("intentional failure")


# ---------------------------------------------------------------------------
# Stage A: stats.py unit tests
# ---------------------------------------------------------------------------


def test_outlier_f_star_exact_properties_and_edge_cases():
    # Perfect match without outliers (invariant to label permutation)
    assert outlier_f_star([0, 0, 1, 1, 2, 2], [2, 2, 0, 0, 1, 1]) == pytest.approx(1.0)

    # Perfect match with outliers (-1 and -2 both treated as unclustered)
    assert outlier_f_star([0, 0, 1, 1, -1, -1], [3, 3, 7, 7, -1, -2]) == pytest.approx(1.0)

    # All outliers in both
    assert outlier_f_star([-1, -1, -1], [-2, -1, -1]) == pytest.approx(1.0)

    # Empty input
    assert outlier_f_star([], []) == pytest.approx(1.0)

    # One clustering has only outliers, other has 1 cluster + 2 outliers
    # y_true = [-1, -1, 0, 0], y_pred = [-1, -1, -1, -1]
    # |O1|=2, |O2|=4, F*(O1, O2)=0.5 => 0.5 * (0.5*0.5 + 1.0*0.5) = 0.375
    assert outlier_f_star([-1, -1, 0, 0], [-1, -1, -1, -1]) == pytest.approx(0.375)

    # Completely disjoint clusters, no outliers
    assert outlier_f_star([0, 0, 1, 1], [0, 1, 0, 1]) == pytest.approx(1.0 / 3.0)

    # Symmetry: F*_wo(A, B) == F*_wo(B, A)
    a = np.array([0, 0, 0, 1, 1, -1, -1, 2])
    b = np.array([0, 0, 1, 1, -1, -1, 2, 2])
    assert outlier_f_star(a, b) == pytest.approx(outlier_f_star(b, a))

    # Mismatched lengths raise
    with pytest.raises(ValueError):
        outlier_f_star([0, 1], [0])


def test_paired_wilcoxon_and_sign_test():
    x = np.array([0.90, 0.85, 0.88, 0.80, 0.92, 0.87, 0.91, 0.84])
    y = np.array([0.70, 0.75, 0.88, 0.72, 0.81, 0.79, 0.80, 0.74])

    w = paired_wilcoxon(x, y)
    assert w["wins"] == 7
    assert w["ties"] == 1
    assert w["losses"] == 0
    assert w["n_total"] == 8
    assert w["n_nonzero"] == 7
    assert w["median_diff"] > 0.0
    assert 0.0 < w["p_value"] < 0.05

    s = sign_test(x, y)
    assert s["wins"] == 7
    assert s["ties"] == 1
    assert s["losses"] == 0
    assert s["p_value"] == pytest.approx(2.0 * (0.5 ** 7))

    # Identical vectors -> p=1.0 cleanly without SciPy zero-diff crash
    w_eq = paired_wilcoxon(x, x)
    assert w_eq["p_value"] == 1.0
    assert w_eq["ties"] == 8
    assert sign_test(x, x)["p_value"] == 1.0


def test_friedman_wilcoxon_holm_and_cd_diagram(tmp_path: Path):
    rng = np.random.default_rng(42)
    n_ds = 15
    df6 = pd.DataFrame(
        {
            "distlagfuse_plscan": 0.90 + rng.normal(0, 0.02, n_ds),
            "distlabellagfuse": 0.86 + rng.normal(0, 0.02, n_ds),
            "catch22_plscan": 0.78 + rng.normal(0, 0.03, n_ds),
            "snf_cluster": 0.70 + rng.normal(0, 0.03, n_ds),
            "kmeans_znorm": 0.55 + rng.normal(0, 0.04, n_ds),
            "knn_leiden": 0.50 + rng.normal(0, 0.04, n_ds),
        }
    )

    res = friedman_wilcoxon_holm(df6, higher_is_better=True, alpha=0.05)
    assert res["friedman_p"] < 1e-4
    assert res["nemenyi_cd"] > 0.0
    assert res["avg_ranks"].index[0] == "distlagfuse_plscan"
    assert len(res["pairwise"]) == 6 * 5 // 2
    assert set(["method_a", "method_b", "p_raw", "p_holm", "significant"]).issubset(
        res["pairwise"].columns
    )

    # Test SVG and PDF export for 3, 6, and 12 methods
    for k, method_mode in [(3, "nemenyi"), (6, "wilcoxon_holm"), (12, "wilcoxon_holm")]:
        cols = {f"method_name_{i:02d}": 1.0 - 0.05 * i + rng.normal(0, 0.015, n_ds) for i in range(k)}
        df_k = pd.DataFrame(cols)
        svg_path = tmp_path / f"cd_{k}.svg"
        pdf_path = tmp_path / f"cd_{k}.pdf"
        plot_cd_diagram(df_k, svg_path, title=f"CD {k}", method=method_mode)
        plot_cd_diagram(df_k, pdf_path, title=f"CD {k}", method=method_mode)
        assert svg_path.exists() and svg_path.stat().st_size > 1000
        assert "<svg" in svg_path.read_text(encoding="utf-8")
        assert pdf_path.exists() and pdf_path.stat().st_size > 1000
        assert pdf_path.read_bytes().startswith(b"%PDF-")


# ---------------------------------------------------------------------------
# Runner core unit tests (isolation, caching, timeout, schema)
# ---------------------------------------------------------------------------


def test_evaluate_run_metrics_and_non_ok_nulls():
    y = np.array([0, 0, 0, 1, 1, 1, -1, -1], dtype=np.int64)
    pred = np.array([0, 0, 0, 1, 1, -2, -1, 1], dtype=np.int64)

    ok_m = evaluate_run(y, pred, runtime_sec=0.42, peak_ram_mb=128.5, status="ok")
    assert set(ok_m.keys()) == set(METRIC_KEYS)
    assert ok_m["n_clusters"] == 2
    assert ok_m["outlier_f_star"] is not None
    assert 0.0 <= ok_m["outlier_f_star"] <= 1.0
    assert ok_m["runtime_sec"] == pytest.approx(0.42)
    assert ok_m["peak_ram_mb"] == pytest.approx(128.5)

    to_m = evaluate_run(y, None, runtime_sec=600.0, peak_ram_mb=99.0, status="timeout")
    assert to_m["runtime_sec"] == pytest.approx(600.0)
    assert to_m["peak_ram_mb"] is None
    for k in METRIC_KEYS:
        if k != "runtime_sec":
            assert to_m[k] is None


def test_isolated_runner_cache_timeout_error_and_artifacts(tmp_path: Path):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(20, 40, 2)).astype(np.float32)
    y = np.array([0] * 8 + [1] * 8 + [-1] * 4, dtype=np.int64)
    cache_dir = tmp_path / "cache"

    # 1. Successful isolated run + cache write
    rec1 = run_single_isolated(
        X=X,
        y_true=y,
        dataset_id="DummyDS",
        split="dev",
        method_id="dummy_fast",
        method_fn=_fast_dummy_method,
        bg_type="ood",
        bg_fraction_target=0.20,
        scale_stress=False,
        seed=101,
        mode="unknown_k",
        noise_mode="background",
        timeout_sec=10.0,
        cache_dir=cache_dir,
    )
    assert rec1["status"] == "ok"
    assert rec1["metrics"]["peak_ram_mb"] > 0.0
    assert rec1["metrics"]["runtime_sec"] >= 0.0

    # 2. Second call must hit disk cache immediately (even with failing fn!)
    t0 = time.perf_counter()
    rec2 = run_single_isolated(
        X=X,
        y_true=y,
        dataset_id="DummyDS",
        split="dev",
        method_id="dummy_fast",
        method_fn=_failing_dummy_method,
        bg_type="ood",
        bg_fraction_target=0.20,
        scale_stress=False,
        seed=101,
        mode="unknown_k",
        noise_mode="background",
        timeout_sec=10.0,
        cache_dir=cache_dir,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.2
    assert rec2 == rec1

    # 3. Hard timeout enforcement
    rec_to = run_single_isolated(
        X=X,
        y_true=y,
        dataset_id="DummyDS",
        split="dev",
        method_id="dummy_slow",
        method_fn=_slow_dummy_method,
        bg_type="ood",
        bg_fraction_target=0.20,
        scale_stress=False,
        seed=101,
        mode="unknown_k",
        noise_mode="background",
        timeout_sec=0.05,
        cache_dir=cache_dir,
    )
    assert rec_to["status"] == "timeout"
    assert rec_to["metrics"]["runtime_sec"] == pytest.approx(0.05)
    assert rec_to["metrics"]["ari_all"] is None
    assert rec_to["metrics"]["peak_ram_mb"] is None
    assert "Timeout" in (rec_to["error_message"] or "")

    # 4. Write & validate metrics.json and summary.csv exact PROTOCOL.md §7.4 schema
    runner = BenchmarkRunner(
        benchmark_id="unit_test_bench",
        split="dev",
        cache_dir=cache_dir,
        timeout_sec=10.0,
    )
    json_path, csv_path = runner.save_artifacts(tmp_path / "results", [rec1, rec_to])

    data = json.loads(json_path.read_text(encoding="utf-8"))
    for key in (
        "schema_version",
        "protocol_version",
        "benchmark_id",
        "split",
        "distfuse_version",
        "git_commit",
        "created_at_utc",
        "env",
        "records",
        "aggregates",
    ):
        assert key in data
    assert data["env"]["blas_threads"] == 1
    assert len(data["records"]) == 2
    assert data["records"][1]["metrics"]["ari_all"] is None

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = list(reader)
    assert tuple(header) == SUMMARY_CSV_COLUMNS
    assert len(rows) == 2


def test_distfuse_adapter_config_resolution():
    import distfuse

    cls1, kw1 = _resolve_distfuse_kwargs("distlagfuse_plscan_dist_lr", noise_mode="background")
    assert cls1 is distfuse.DistLagFuse
    assert kw1["min_cluster_size"] == "auto"
    assert kw1["min_samples"] == "auto"
    assert kw1["persistence_measure"] == "distance"
    assert kw1["background_rule"] == "LR"
    assert kw1["noise"] == "background"

    cls1a, kw1a = _resolve_distfuse_kwargs("distlagfuse_plscan_dist_lr", noise_mode="assign")
    assert cls1a is distfuse.DistLagFuse
    assert kw1a["min_cluster_size"] == "auto"
    assert kw1a["background_rule"] is None
    assert kw1a["noise"] == "assign"

    cls2, kw2 = _resolve_distfuse_kwargs("distlagfuse_plscan_35log_size_nobg", noise_mode="background")
    assert cls2 is distfuse.DistLagFuse
    assert kw2["min_cluster_size"] == "plscan_35log"
    assert kw2["min_samples"] == "plscan_35log"
    assert kw2["persistence_measure"] == "size"
    assert kw2["background_rule"] is None

    cls3, kw3 = _resolve_distfuse_kwargs("distlagfuse_a5m_l", noise_mode="background")
    assert cls3 is distfuse.DistLagFuse
    assert kw3["min_cluster_size"] == "a5m"
    assert kw3["min_samples"] == "a5m"
    assert kw3["background_rule"] == "L"

    cls4, kw4 = _resolve_distfuse_kwargs("distlabellagfuse_auto_autotune", noise_mode="background")
    assert cls4 is distfuse.DistLabelLagFuse
    assert kw4["min_cluster_size"] == "auto"
    assert kw4["min_samples"] == "auto"
    assert isinstance(kw4["stage2"], distfuse.SpearmanDistance)
    assert kw4["stage2"].lag == "auto_tune"
    assert kw4["stage2"].denoise_window == 7
    assert kw4["stage2"].preprocess is None
    assert "background_rule" not in kw4


def test_end_to_end_dry_run_basic_motions_and_gunpoint(tmp_path: Path):
    """End-to-end dry-run on BasicMotions + GunPoint with DistFuse + 2 baselines."""
    from benchmarks.common.datasets import load_ucr, load_uea

    bm = load_uea("BasicMotions")
    gp = load_ucr("GunPoint")
    datasets = [("BasicMotions", bm), ("GunPoint", gp)]
    methods = ["distlagfuse_plscan_dist_lr", "kmeans_znorm", "catch22_plscan"]

    cache_dir = tmp_path / "cache"
    runner = BenchmarkRunner(
        benchmark_id="dry_run_public",
        split="public",
        cache_dir=cache_dir,
        timeout_sec=120.0,
        outer_workers=1,
    )

    records = []
    for ds_name, bundle in datasets:
        for method_id in methods:
            rec = runner.run_one(
                X=bundle.X,
                y_true=bundle.y,
                dataset_id=ds_name,
                method_id=method_id,
                bg_type="none",
                bg_fraction_target=0.0,
                scale_stress=False,
                seed=101,
                mode="unknown_k",
                noise_mode="assign",
            )
            assert rec["status"] == "ok", f"{ds_name}/{method_id} failed: {rec['error_message']}"
            assert set(rec["metrics"].keys()) == set(METRIC_KEYS)
            assert rec["metrics"]["ari_strict"] is not None
            assert rec["metrics"]["outlier_f_star"] is not None
            assert rec["metrics"]["peak_ram_mb"] > 0.0
            if ds_name == "BasicMotions" and method_id == "distlagfuse_plscan_dist_lr":
                assert rec["metrics"]["n_clusters"] >= 3
                assert rec["metrics"]["ari_strict"] > 0.70
            records.append(rec)

    # Also verify distlagfuse_plscan_dist_lr in noise_mode="background" on BasicMotions
    rec_bg = runner.run_one(
        X=bm.X,
        y_true=bm.y,
        dataset_id="BasicMotions",
        method_id="distlagfuse_plscan_dist_lr",
        bg_type="none",
        bg_fraction_target=0.0,
        scale_stress=False,
        seed=101,
        mode="unknown_k",
        noise_mode="background",
    )
    assert rec_bg["status"] == "ok", f"background failed: {rec_bg['error_message']}"
    assert rec_bg["metrics"]["n_clusters"] >= 3
    assert rec_bg["metrics"]["ari_strict"] > 0.70

    # Resume cache hit check: re-running must finish near-instantly with identical records
    t0 = time.perf_counter()
    cached_rec = runner.run_one(
        X=bm.X,
        y_true=bm.y,
        dataset_id="BasicMotions",
        method_id="distlagfuse_plscan_dist_lr",
        bg_type="none",
        bg_fraction_target=0.0,
        scale_stress=False,
        seed=101,
        mode="unknown_k",
        noise_mode="assign",
    )
    cache_elapsed = time.perf_counter() - t0
    assert cache_elapsed < 0.2
    assert cached_rec == records[0]

    # Timeout handling on a deliberately slow dummy callable
    timeout_rec = run_single_isolated(
        X=bm.X,
        y_true=bm.y,
        dataset_id="BasicMotions",
        split="public",
        method_id="slow_dummy",
        method_fn=_slow_dummy_method,
        bg_type="none",
        bg_fraction_target=0.0,
        scale_stress=False,
        seed=101,
        mode="unknown_k",
        noise_mode="assign",
        timeout_sec=0.05,
        cache_dir=cache_dir,
    )
    assert timeout_rec["status"] == "timeout"
    assert timeout_rec["metrics"]["runtime_sec"] == pytest.approx(0.05)
    for k in METRIC_KEYS:
        if k != "runtime_sec":
            assert timeout_rec["metrics"][k] is None

    all_records = records + [timeout_rec]
    json_path, csv_path = runner.save_artifacts(tmp_path / "results", all_records)

    # Validate metrics.json schema verbatim
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0"
    assert payload["protocol_version"] == "1.0-freeze"
    assert payload["benchmark_id"] == "dry_run_public"
    assert payload["split"] == "public"
    assert payload["env"]["blas_threads"] == 1
    assert len(payload["records"]) == 7

    # Validate summary.csv exact column order
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = list(reader)
    assert tuple(header) == SUMMARY_CSV_COLUMNS
    assert len(rows) == 7

    # Build scores matrix from dry-run results + 1 synthetic extra row so N>=3 for CD diagram
    df_csv = pd.read_csv(csv_path)
    ok_df = df_csv[df_csv["status"] == "ok"]
    scores_df = ok_df.pivot(index="dataset_id", columns="method_id", values="ari_strict")
    # Add a third synthetic row to ensure non-degenerate CD diagram across 3 methods
    scores_df.loc["SyntheticExtra"] = scores_df.mean(axis=0)
    cd_svg = tmp_path / "results" / "cd_dry_run.svg"
    cd_res = plot_cd_diagram(
        scores_df,
        cd_svg,
        title="Dry-run CD (BasicMotions + GunPoint)",
        higher_is_better=True,
        method="wilcoxon_holm",
    )
    assert cd_svg.exists() and cd_svg.stat().st_size > 1000
    assert "<svg" in cd_svg.read_text(encoding="utf-8")
    assert set(cd_res["avg_ranks"].index) == set(methods)


def test_apply_timeout_cap():
    rec_fast = {
        "dataset_id": "BasicMotions",
        "method_id": "distlagfuse",
        "status": "ok",
        "error_message": None,
        "metrics": {k: (123.4 if k == "runtime_sec" else 0.5) for k in METRIC_KEYS},
    }
    rec_slow_ok = {
        "dataset_id": "Cricket",
        "method_id": "kasba",
        "status": "ok",
        "error_message": None,
        "metrics": {k: (14742.0 if k == "runtime_sec" else 0.75) for k in METRIC_KEYS},
    }
    rec_old_timeout = {
        "dataset_id": "sp500_daily_raw",
        "method_id": "kasba",
        "status": "timeout",
        "error_message": "Timeout > 20000s",
        "metrics": {
            k: (20000.0 if k == "runtime_sec" else None) for k in METRIC_KEYS
        },
    }
    inputs = [rec_fast, rec_slow_ok, rec_old_timeout]
    out = apply_timeout_cap(inputs, 7200.0)

    # (a) ok <= 7200 untouched
    assert out[0]["status"] == "ok"
    assert out[0]["error_message"] is None
    assert out[0]["metrics"]["runtime_sec"] == 123.4
    assert out[0]["metrics"]["ari_all"] == 0.5

    # (b) ok > 7200 converted to timeout at 7200
    assert out[1]["status"] == "timeout"
    assert out[1]["error_message"] == "Timeout > 7200s"
    assert out[1]["metrics"]["runtime_sec"] == 7200.0
    for k in METRIC_KEYS:
        if k != "runtime_sec":
            assert out[1]["metrics"][k] is None

    # (c) old 20000s timeout clamped to 7200s
    assert out[2]["status"] == "timeout"
    assert out[2]["error_message"] == "Timeout > 7200s"
    assert out[2]["metrics"]["runtime_sec"] == 7200.0
    for k in METRIC_KEYS:
        if k != "runtime_sec":
            assert out[2]["metrics"][k] is None

    # (d) inputs must not be mutated
    assert rec_slow_ok["status"] == "ok"
    assert rec_slow_ok["error_message"] is None
    assert rec_slow_ok["metrics"]["runtime_sec"] == 14742.0
    assert rec_slow_ok["metrics"]["ari_all"] == 0.75
    assert rec_old_timeout["error_message"] == "Timeout > 20000s"
    assert rec_old_timeout["metrics"]["runtime_sec"] == 20000.0
