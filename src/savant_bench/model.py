"""Released SAVANT predictor, with measurement data supplied externally.

This preserves the study implementation rather than silently repairing it.
Latency is an empirical fit, not a causal overhead decomposition. Query
factors are configuration-dependent working approximations. Full correction
uses target outcomes of peer engines across both study pairs. Excluding the
predicted engine does not establish external validation. The released QPS
correction acts in the latency denominator, not QPS output space; the
reanalysis reports a separate metric-consistent sensitivity variant.
B3 exponents are fixed, not fitted to calibration data. Legacy ablation
switches are retained for compatibility, not evidence of isolated effects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import corpus as R

# ---------------------------------------------------------------------------
# Engine taxonomy
# ---------------------------------------------------------------------------
INDEX_FAMILY = {
    "qdrant": "hnsw", "weaviate": "hnsw", "milvus": "hnsw",
    "pgvector": "hnsw", "chroma": "hnsw",
    "faiss": "ivf", "lancedb": "ivf",
}

BUILD_CLASS = {
    # how construction parallelizes / behaves, used for the build model
    "qdrant": "graph-parallel", "weaviate": "graph-parallel",
    "milvus": "graph-segment", "pgvector": "graph-serial",
    "chroma": "graph-serial", "faiss": "ivf-train", "lancedb": "ivf-train",
}

CONCURRENCY_CLASS = {
    "pgvector": "process-per-conn",
    "qdrant": "shared-scheduler", "weaviate": "shared-scheduler",
    "milvus": "shared-scheduler",
    "chroma": "serialized",
    "faiss": "in-process", "lancedb": "in-process",
}

# Study transitions share a metric type, not necessarily a data distribution.
PAIRS = [("sift1m", "bigann10m"), ("glove", "deep10m")]

EF_ANCHOR = 64
EF_IDX = R.EF_SWEEP.index(EF_ANCHOR)


# ---------------------------------------------------------------------------
# S1: overhead decomposition from the calibration-scale ef sweep
# ---------------------------------------------------------------------------
def decompose_latency(dataset: str, engine: str) -> Tuple[float, float]:
    """Fit t(ef)=alpha+beta*ef and independently clip both coefficients.

    Floors are implementation choices: alpha >= 0.05, beta >= 1e-5.
    Neither coefficient is refitted after clipping.
    """
    efs = np.array(R.EF_SWEEP, dtype=float)
    p50 = np.array([row[1] for row in R.SWEEP[(dataset, engine)]])
    A = np.vstack([np.ones_like(efs), efs]).T
    (alpha, beta), *_ = np.linalg.lstsq(A, p50, rcond=None)
    alpha = max(float(alpha), 0.05)
    beta = max(float(beta), 1e-5)
    return alpha, beta


# ---------------------------------------------------------------------------
# S2: asymptotic growth factors
# ---------------------------------------------------------------------------
def growth_query(family: str, n_c: int, n_t: int) -> float:
    if family == "hnsw":
        return math.log(n_t) / math.log(n_c)
    return n_t / n_c                     # ivf, fixed nlist


def growth_build(build_class: str, n_c: int, n_t: int) -> float:
    r = n_t / n_c
    if build_class.startswith("graph"):
        return r * (math.log(n_t) / math.log(n_c))     # n log n
    return r                                            # ivf: add-dominated


def growth_memory(d_c: int, d_t: int, n_c: int, n_t: int) -> float:
    return (n_t * d_t) / (n_c * d_c)                    # raw-vector linear


# ---------------------------------------------------------------------------
# Core predictors (kappa = family correction, 1.0 when uncalibrated)
# ---------------------------------------------------------------------------
def predict_p50(cal_ds: str, tgt_ds: str, engine: str,
                kappa: float = 1.0) -> float:
    alpha, beta = decompose_latency(cal_ds, engine)
    fam = INDEX_FAMILY[engine]
    g = growth_query(fam, R.DATASETS[cal_ds]["n"], R.DATASETS[tgt_ds]["n"])
    return alpha + beta * EF_ANCHOR * g * kappa


def predict_qps(cal_ds: str, tgt_ds: str, engine: str,
                kappa: float = 1.0) -> float:
    return 1000.0 / predict_p50(cal_ds, tgt_ds, engine, kappa)


def predict_build(cal_ds: str, tgt_ds: str, engine: str,
                  kappa: float = 1.0) -> float:
    g = growth_build(BUILD_CLASS[engine],
                     R.DATASETS[cal_ds]["n"], R.DATASETS[tgt_ds]["n"])
    return R.BUILD_S[cal_ds][engine] * g * kappa


def predict_memory(cal_ds: str, tgt_ds: str, engine: str,
                   kappa: float = 1.0) -> Optional[float]:
    if cal_ds not in R.PEAK_RAM_MB or engine not in R.PEAK_RAM_MB[cal_ds]:
        return None
    g = growth_memory(R.DATASETS[cal_ds]["dim"], R.DATASETS[tgt_ds]["dim"],
                      R.DATASETS[cal_ds]["n"], R.DATASETS[tgt_ds]["n"])
    return R.PEAK_RAM_MB[cal_ds][engine] * g * kappa


def predict_conc50(cal_ds: str, tgt_ds: str, engine: str,
                   eta: float = 1.0) -> float:
    """Predict 50-client QPS at the target scale.

    Start from the engine's *predicted single-client* target QPS, then apply
    the architecture-class scaling law with the target machine's vCPU count:
      process-per-conn : scale ~ min(50, vcpus * eta)   (linear until cores)
      shared-scheduler : scale ~ min(50, vcpus) * eta   (saturates at cores)
      serialized       : scale ~ eta                    (flat)
      in-process       : scale ~ min(50, vcpus) * eta   (GIL/contention eta)
    """
    q1 = predict_qps(cal_ds, tgt_ds, engine,
                     kappa=1.0)  # concurrency uses uncorrected q1; eta absorbs
    vc = R.DATASETS[tgt_ds]["vcpus"]
    cls = CONCURRENCY_CLASS[engine]
    if cls == "process-per-conn":
        scale = min(50.0, vc * eta)
    elif cls == "shared-scheduler":
        scale = min(50.0, vc) * eta
    elif cls == "serialized":
        scale = eta
    else:  # in-process
        scale = min(50.0, vc) * eta
    return q1 * scale


# ---------------------------------------------------------------------------
# S3: leave-one-engine-out family calibration
# ---------------------------------------------------------------------------
def _observed(metric: str, tgt_ds: str, engine: str) -> Optional[float]:
    if metric == "p50":
        return R.SWEEP[(tgt_ds, engine)][EF_IDX][1]
    if metric == "qps":
        return R.SWEEP[(tgt_ds, engine)][EF_IDX][3]
    if metric == "build":
        return R.BUILD_S[tgt_ds][engine]
    if metric == "memory":
        return R.PEAK_RAM_MB.get(tgt_ds, {}).get(engine)
    if metric == "conc50":
        return R.CONCURRENCY.get((tgt_ds, engine), (None, None, None))[2]
    raise ValueError(metric)


def _raw_predict(metric: str, cal_ds: str, tgt_ds: str,
                 engine: str) -> Optional[float]:
    if metric == "p50":
        return predict_p50(cal_ds, tgt_ds, engine)
    if metric == "qps":
        return predict_qps(cal_ds, tgt_ds, engine)
    if metric == "build":
        return predict_build(cal_ds, tgt_ds, engine)
    if metric == "memory":
        return predict_memory(cal_ds, tgt_ds, engine)
    if metric == "conc50":
        return predict_conc50(cal_ds, tgt_ds, engine)
    raise ValueError(metric)


def _group_of(metric: str, engine: str) -> str:
    if metric == "conc50":
        return CONCURRENCY_CLASS[engine]
    if metric == "build":
        return BUILD_CLASS[engine]
    return INDEX_FAMILY[engine]


def loo_kappa(metric: str, cal_ds: str, tgt_ds: str, engine: str) -> float:
    """Leave-one-engine-out correction for `engine`: geometric mean of
    observed/raw-predicted ratios over the other engines of its group,
    pooled across BOTH matched dataset pairs (never using `engine` itself).
    """
    group = _group_of(metric, engine)
    ratios: List[float] = []
    for c_ds, t_ds in PAIRS:
        for other in R.ENGINES:
            if other == engine or _group_of(metric, other) != group:
                continue
            raw = _raw_predict(metric, c_ds, t_ds, other)
            obs = _observed(metric, t_ds, other)
            if raw and obs and raw > 0 and obs > 0:
                ratios.append(obs / raw)
    if not ratios:
        return 1.0
    return float(np.exp(np.mean(np.log(ratios))))


def savant_predict(metric: str, cal_ds: str, tgt_ds: str,
                   engine: str, use_loo: bool = True,
                   use_decomp: bool = True,
                   use_asymptotics: bool = True) -> Optional[float]:
    """Full SAVANT prediction with ablation switches.

    use_decomp=False    -> scale the WHOLE calibration latency (no alpha split)
    use_asymptotics=False -> replace family growth with a generic power law
                             (fixed global exponent)
    """
    kappa = loo_kappa(metric, cal_ds, tgt_ds, engine) if use_loo else 1.0

    if metric in ("p50", "qps"):
        n_c, n_t = R.DATASETS[cal_ds]["n"], R.DATASETS[tgt_ds]["n"]
        fam = INDEX_FAMILY[engine]
        if use_asymptotics:
            g = growth_query(fam, n_c, n_t)
        else:
            g = (n_t / n_c) ** GLOBAL_GAMMA
        if use_decomp:
            alpha, beta = decompose_latency(cal_ds, engine)
            p50 = alpha + beta * EF_ANCHOR * g * kappa
        else:
            base = R.SWEEP[(cal_ds, engine)][EF_IDX][1]
            p50 = base * g * kappa
        return p50 if metric == "p50" else 1000.0 / p50

    if metric == "build":
        n_c, n_t = R.DATASETS[cal_ds]["n"], R.DATASETS[tgt_ds]["n"]
        if use_asymptotics:
            g = growth_build(BUILD_CLASS[engine], n_c, n_t)
        else:
            g = (n_t / n_c) ** GLOBAL_GAMMA_BUILD
        return R.BUILD_S[cal_ds][engine] * g * kappa

    if metric == "memory":
        return predict_memory(cal_ds, tgt_ds, engine, kappa)

    if metric == "conc50":
        return predict_conc50(cal_ds, tgt_ds, engine, eta=kappa)

    raise ValueError(metric)


# Generic power-law exponents for the no-asymptotics ablation and B3
# baseline; fit once from the pooled calibration->target latency ratios is
# NOT allowed (would leak target data), so they are set from the standard
# ann-benchmarks folk assumption that query cost ~ sqrt(n) and build ~ n.
GLOBAL_GAMMA = 0.5
GLOBAL_GAMMA_BUILD = 1.0


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
def baseline_predict(name: str, metric: str, cal_ds: str, tgt_ds: str,
                     engine: str) -> Optional[float]:
    n_c, n_t = R.DATASETS[cal_ds]["n"], R.DATASETS[tgt_ds]["n"]
    r = n_t / n_c
    if metric == "p50":
        base = R.SWEEP[(cal_ds, engine)][EF_IDX][1]
    elif metric == "qps":
        base = R.SWEEP[(cal_ds, engine)][EF_IDX][3]
    elif metric == "build":
        base = R.BUILD_S[cal_ds][engine]
    elif metric == "memory":
        base = R.PEAK_RAM_MB.get(cal_ds, {}).get(engine)
        if base is None:
            return None
    elif metric == "conc50":
        base = R.CONCURRENCY.get((cal_ds, engine), (None,))[-1]
        if base is None:
            return None
    else:
        raise ValueError(metric)

    if name == "B1_rank_persist":
        return float(base)
    if name == "B2_linear":
        if metric == "qps" or metric == "conc50":
            return base / r
        if metric in ("p50", "build", "memory"):
            return base * r
    if name == "B3_power_law":
        g = r ** (GLOBAL_GAMMA_BUILD if metric == "build" else GLOBAL_GAMMA)
        if metric in ("qps", "conc50"):
            return base / g
        return base * g
    raise ValueError(name)


# ---------------------------------------------------------------------------
# Recall-floor feasibility (classification target)
# ---------------------------------------------------------------------------
def reaches_floor_observed(ds: str, engine: str, floor: float = 0.90) -> bool:
    return any(row[0] >= floor for row in R.SWEEP[(ds, engine)])


def savant_predicts_floor(cal_ds: str, tgt_ds: str, engine: str,
                          floor: float = 0.90) -> bool:
    """Unchanged calibration-floor classifier; cross-dataset validity is limited."""
    return reaches_floor_observed(cal_ds, engine, floor)
