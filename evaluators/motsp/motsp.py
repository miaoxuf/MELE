
from __future__ import annotations
import numpy as np

__all__ = [
    "evaluate_population",
    "nondominated_mask",
    "pareto_ranks",
    "normalize_costs",
    "hypervolume",
    "compute_ref_from_costs",
    "tchebycheff_decomposition",
    "update_ideal_points",
]

try:
    from pymoo.indicators.hv import HV as _PymooHV
except Exception:
    _PymooHV = None



def evaluate_population(pop: list[np.ndarray], dist_mats: np.ndarray) -> np.ndarray:
    dist_mats = np.asarray(dist_mats, dtype=float)
    K, N, _ = dist_mats.shape
    P = len(pop)
    costs = np.zeros((P, K), dtype=float)
    for i, tour in enumerate(pop):
        tour = np.asarray(tour, dtype=int)
        prev = np.roll(tour, 1)
        costs[i] = dist_mats[:, tour, prev].sum(axis=1)
    return costs



def nondominated_mask(costs: np.ndarray) -> np.ndarray:
    C = np.asarray(costs, dtype=float)
    P = C.shape[0]
    keep = np.ones(P, dtype=bool)
    for i in range(P):
        if not keep[i]:
            continue
        le = (C <= C[i]).all(axis=1)
        lt = (C <  C[i]).any(axis=1)
        dominated = le & lt
        dominated[i] = False
        keep[dominated] = False
    return keep


def pareto_ranks(costs: np.ndarray) -> np.ndarray:
    C = np.asarray(costs, dtype=float)
    P = C.shape[0]
    ranks = np.empty(P, dtype=int)
    remaining = np.ones(P, dtype=bool)
    r = 0
    while remaining.any():
        idx = np.where(remaining)[0]
        mask = nondominated_mask(C[idx])
        front = idx[mask]
        ranks[front] = r
        remaining[front] = False
        r += 1
    return ranks



def normalize_costs(costs: np.ndarray, ref_min: np.ndarray, ref_max: np.ndarray) -> np.ndarray:
    C = np.asarray(costs, dtype=float)
    rmin = np.asarray(ref_min, dtype=float).reshape(-1)
    rmax = np.asarray(ref_max, dtype=float).reshape(-1)
    if C.shape[1] != rmin.shape[0] or C.shape[1] != rmax.shape[0]:
        raise ValueError("Dimension mismatch between costs and reference bounds.")
    denom = rmax - rmin
    denom = np.where(np.abs(denom) < 1e-12, 1.0, denom)
    Z = (C - rmin) / denom
    return np.clip(Z, 0.0, None)


def hypervolume(costs: np.ndarray,
               ref_min: np.ndarray,
               ref_max: np.ndarray,
               ref_scale: float = 1.1,
               mc_samples: int = 200_000) -> float:
    if costs.size == 0:
        return 0.0
    Z = normalize_costs(costs, ref_min, ref_max)
    K = Z.shape[1]
    ref_point = np.ones(K, dtype=float) * float(ref_scale)

    if (_PymooHV is not None) and (K <= 5):
        try:
            return float(_PymooHV(ref_point=ref_point).do(Z))
        except Exception:
            pass

    rng = np.random.default_rng(12345)
    S = rng.random((mc_samples, K)) * ref_scale
    dominated = np.zeros(mc_samples, dtype=bool)
    for z in Z:
        dominated |= (S >= z).all(axis=1)
    return float(np.mean(dominated) * (ref_scale ** K))


def compute_ref_from_costs(costs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if costs.size == 0:
        raise ValueError("Empty costs: cannot compute reference bounds.")
    C = np.asarray(costs, dtype=float)
    rmin = np.min(C, axis=0)
    rmax = np.max(C, axis=0)
    eq = (np.abs(rmax - rmin) < 1e-12)
    if np.any(eq):
        rmax = rmax.copy()
        rmax[eq] = rmin[eq] + 1.0
    return rmin, rmax



def tchebycheff_decomposition(costs: np.ndarray, weights: np.ndarray, ideal_points: np.ndarray) -> np.ndarray:
    costs = np.asarray(costs, dtype=float)
    weights = np.asarray(weights, dtype=float)
    ideal_points = np.asarray(ideal_points, dtype=float)
    
    if costs.ndim != 2 or weights.ndim != 2:
        raise ValueError("costs and weights must be 2D arrays")
    
    P, K = costs.shape
    N, K_w = weights.shape
    
    if K != K_w or K != len(ideal_points):
        raise ValueError("Dimension mismatch between costs, weights, and ideal_points")

    deviations = costs[:, np.newaxis, :] - ideal_points
    deviations = np.abs(deviations)

    weighted_deviations = deviations * weights[np.newaxis, :, :]

    decomposed_values = np.max(weighted_deviations, axis=2)
    
    return decomposed_values


def update_ideal_points(costs: np.ndarray, current_ideal: np.ndarray = None) -> np.ndarray:
    costs = np.asarray(costs, dtype=float)
    if costs.size == 0:
        raise ValueError("Empty costs array")
    
    new_min = np.min(costs, axis=0)
    
    if current_ideal is None:
        return new_min
    else:
        current_ideal = np.asarray(current_ideal, dtype=float)
        return np.minimum(current_ideal, new_min)
