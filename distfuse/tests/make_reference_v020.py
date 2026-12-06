"""Пересчитать ``reference_v020.json`` кодом distfuse 0.2.0 — не текущим пакетом, иначе тест сравнивал бы пакет сам
с собой:

    git archive 5938e78 distfuse | tar -x -C /tmp/v020
    OPENBLAS_NUM_THREADS=1 python distfuse/tests/make_reference_v020.py /tmp/v020

Входы — ``_v020_cases.py``. Записывает sha256 матриц, меток и панелей; если 0.2.0 падал, записывает тип ошибки.
"""
import hashlib
import importlib.util
import json
import os
import sys
import warnings
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np                                             # noqa: E402
from threadpoolctl import threadpool_limits                    # noqa: E402

import distfuse                                                # noqa: E402

assert Path(distfuse.__file__).resolve().is_relative_to(ROOT) and distfuse.__version__ == "0.2.0", distfuse.__file__
threadpool_limits(1)
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_v020_cases", HERE / "_v020_cases.py")
cases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases)


def digest(a):
    a = np.ascontiguousarray(a)
    return f"{a.dtype}{list(a.shape)}:" + hashlib.sha256(a.view(np.uint8)).hexdigest()


def attempt(fn):
    try:
        return fn()
    except Exception as exc:                                    # 0.2.0 падал — так и записываем
        return {"error": type(exc).__name__}


def matrices(x, cfg):
    d = distfuse.DistanceFuser(per_channel=True, **cfg).transform(x)
    try:
        return {"fused": digest(np.array(d.fused)), "views": [digest(np.array(m)) for m in d.channels]}
    finally:
        d.close()


def cluster(x, cfg):
    cfg = dict(cfg)
    est = getattr(distfuse, cfg.pop("model"))(**cfg).fit(x)
    return {"labels": digest(np.asarray(est.labels_, dtype=np.int64)),
            "partition": digest(np.asarray(est.partition_, dtype=np.int64)), "n_clusters": int(est.n_clusters_),
            "source": digest(np.asarray(est.source_).astype("U2"))}


def panel(frame, cfg):
    pre = distfuse.PanelPreprocessor(**cfg)
    x = pre.fit_transform(frame)
    again = pre.transform(frame)
    return {"panel": digest(x), "transform": digest(again), "entities": [str(e) for e in pre.entities_],
            "periods": [str(p) for p in pre.periods_], "dropped": {k: int(v) for k, v in pre.dropped_.items()}}


panels = cases.panels()
out = {"version": distfuse.__version__, "matrices": {}, "clusters": {}, "panels": {}, "series": {}, "aggregate": {}}
for name, x in panels.items():
    for key, cfg in cases.MATRIX_CONFIGS.items():
        out["matrices"][f"{name}/{key}"] = attempt(lambda: matrices(x, cfg))
        print("matrices", name, key, flush=True)
for name in cases.CLUSTER_PANELS:
    for key, cfg in cases.CLUSTER_CONFIGS.items():
        out["clusters"][f"{name}/{key}"] = attempt(lambda: cluster(panels[name], cfg))
        print("cluster", name, key, out["clusters"][f"{name}/{key}"], flush=True)
frame = cases.events()
for key, cfg in cases.PANEL_CONFIGS.items():
    out["panels"][key] = attempt(lambda: panel(frame, cfg))
    print("panel", key, flush=True)
xs = cases.series_panel()
for key, method in cases.SERIES_METHODS.items():
    out["series"][key] = attempt(lambda: digest(distfuse.SeriesTransformer(method).fit_transform(xs)))
    out["series"][key + "/2d"] = attempt(lambda: digest(distfuse.SeriesTransformer(
        method if not isinstance(method, list) else method[0]).fit_transform(xs[:, :, 0])))
for how in ("sum", "mean"):
    out["aggregate"][how] = digest(distfuse.aggregate_panel(xs, 3, how))
out["aggregate"]["check_panel"] = digest(distfuse.check_panel(xs[:, :, 0].astype(np.float64)))
(HERE / "reference_v020.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
print("written", HERE / "reference_v020.json")
