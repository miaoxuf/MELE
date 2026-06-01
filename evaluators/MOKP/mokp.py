
from __future__ import annotations
import numpy as np
from typing import Tuple, Callable, List
from pymoo.indicators.hv import HV as PymooHV



def pareto_mask(costs: np.ndarray) -> np.ndarray:
    C = np.asarray(costs, dtype=float)
    if C.ndim == 1:
        C = C.reshape(1, -1)
    n = C.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        le = (C <= C[i]).all(axis=1)
        lt = (C <  C[i]).any(axis=1)
        dominated = le & lt
        dominated[i] = False
        keep[dominated] = False
    return keep


def hv_llmmop(costs: np.ndarray, ref_point: np.ndarray) -> float:
    costs = np.asarray(costs, dtype=float)
    if costs.size == 0:
        return 0.0
    if costs.ndim == 1:
        costs = costs[None, :]
    
    ref_point = np.asarray(ref_point, dtype=float).reshape(-1)
    K = costs.shape[1]
    assert ref_point.size == K, "ref_point dimension does not match front"

    pof = -costs / ref_point[None, :]

    front = _nondominated(pof)
    if front.size == 0:
        return 0.0

    hv_ref = np.ones(K)
    hv_value = float(PymooHV(ref_point=hv_ref).do(front))
    
    return float(np.clip(hv_value, 0.0, 1.0))

def _nondominated(points: np.ndarray) -> np.ndarray:
    P = np.asarray(points, float)
    M = P.shape[0]
    keep = np.ones(M, dtype=bool)
    for i in range(M):
        if not keep[i]:
            continue
        le = (P[keep] <= P[i]).all(axis=1)
        lt = (P[keep] <  P[i]).any(axis=1)
        dominated = le & lt
        idx_keep = np.where(keep)[0]
        keep[idx_keep[dominated]] = False
        keep[i] = True
    return P[keep]
