
from __future__ import annotations
import os
import sys
import time
import pickle
import importlib.util
from datetime import datetime
from typing import List, Tuple
import inspect as _inspect

import numpy as np

try:
    from .mokp import hv_llmmop, pareto_mask
except Exception:
    _CUR_DIR = os.path.dirname(os.path.abspath(__file__))
    _PKG_ROOT = os.path.dirname(os.path.dirname(_CUR_DIR))
    if _PKG_ROOT not in sys.path:
        sys.path.insert(0, _PKG_ROOT)
    from evaluators.MOKP.mokp import hv_llmmop, pareto_mask


def _load_next_generation_from_gptpath() -> callable:

    gpt_path = os.environ.get("GPT_PATH", "").strip()
    if not (gpt_path and os.path.isfile(gpt_path)):
        raise FileNotFoundError("GPT_PATH not set or path does not exist. Please provide candidate evolution code file.")

    spec = importlib.util.spec_from_file_location("gpt_job", gpt_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    fn = getattr(mod, "next_generation", None)
    if not callable(fn):
        raise RuntimeError(
            "next_generation function not found in file pointed to by GPT_PATH"
        )

    def _make_adapter(user_fn):
        def wrapped(pop, problem_data, rng):
            if isinstance(problem_data, dict):
                W = problem_data['W']
                C = problem_data['C']
                V = problem_data['V']
                rankings = problem_data.get('rankings', np.zeros(len(pop)))

                pops = {
                    'individuals': np.array(pop, dtype=np.int32),
                    'rankings': rankings
                }

                POP_SIZE = len(pop)
                N_P = len(pop[0]) if len(pop) > 0 else W.shape[0]

                if V.shape[0] != N_P:
                    raise ValueError(f"V matrix format error: shape={V.shape}, expected first dim N_P={N_P}")

                return user_fn(pops, W, C, V, POP_SIZE, N_P)
            else:
                raise ValueError("problem_data must be a dictionary containing W, C, V keys")
        return wrapped

    wrapped = _make_adapter(fn)
    return wrapped


def _pickle_load_with_main_mapping(file_obj):
    class _MainMappingUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            try:
                return super().find_class(module, name)
            except Exception:
                return super().find_class("__main__", name)
    return _MainMappingUnpickler(file_obj).load()


def _maybe_get(o, *names):
    for n in names:
        if isinstance(o, dict) and n in o:
            return o[n]
        if hasattr(o, n):
            return getattr(o, n)
    return None

def _normalize_V(W: np.ndarray, V_raw) -> np.ndarray:
    V = np.asarray(V_raw, dtype=float)
    N = W.size
    if V.ndim == 1:
        if V.size != N:
            raise ValueError(f"values vector length mismatch with W: len(V)={V.size} vs len(W)={N}")
        V = V.reshape(-1, 1)
    elif V.ndim == 2:
        if V.shape[0] == N:
            pass
        elif V.shape[1] == N and V.shape[0] != N:
            V = V.T
        else:
            raise ValueError(f"values shape cannot be aligned to (N_P, N_O): got {V.shape}, expected N_P={N}")
    else:
        raise ValueError(f"values has invalid ndim: V.ndim={V.ndim}")
    V = np.nan_to_num(V, nan=0.0, posinf=0.0, neginf=0.0)
    return V

def load_mokp_dataset(path: str):
    with open(path, "rb") as f:
        obj = _pickle_load_with_main_mapping(f)
    if isinstance(obj, dict) and "dataset" in obj:
        obj = obj["dataset"]

    W_list: List[np.ndarray] = []
    C_list: List[float] = []
    V_list: List[np.ndarray] = []
    RefPoint_list: List[np.ndarray] = []

    items = obj if isinstance(obj, (list, tuple)) else [obj]
    for idx, it in enumerate(items):
        W = _maybe_get(it, "W", "weights", "w");   W = np.asarray(W, float).reshape(-1)
        C = _maybe_get(it, "C", "capacity", "c");  C = float(C)
        V_raw = _maybe_get(it, "V", "values", "profits", "v")
        if V_raw is None:
            raise KeyError("values/profit matrix not found (expected one of fields V/values/profits/v).")
        V = _normalize_V(W, V_raw)

        W_list.append(W); C_list.append(C); V_list.append(V)

        ref_point = _maybe_get(it, "ref", "ref_point")
        if ref_point is not None:
            ref_point = np.asarray(ref_point, float).reshape(-1)
        else:
            ref_min = _maybe_get(it, "ref_point_min", "ref_min", "ref_point_min_mokp")
            if ref_min is not None:
                ref_point = -np.asarray(ref_min, float).reshape(-1)
            else:
                ref_point = None

        RefPoint_list.append(ref_point)

        if idx < 2:
            print(f"[debug] inst{idx}: W.shape={W.shape}, V.shape={V.shape}, K={V.shape[1]}, N={W.shape[0]}")
            print(f"[debug] inst{idx}: ref_point={ref_point}")

    return W_list, C_list, V_list, RefPoint_list


def _knapsack_optimized_int(weights: np.ndarray, values: np.ndarray, C: float | int) -> int:
    W = np.asarray(weights).astype(int).tolist()
    V = np.asarray(values).astype(int).tolist()
    C = int(C)
    K = [0] * (C + 1)
    for i in range(len(W)):
        wi, vi = W[i], V[i]
        for w in range(C, wi - 1, -1):
            if K[w - wi] + vi > K[w]:
                K[w] = K[w - wi] + vi
    return K[C]

def _ref_from_data_generate_style(W: np.ndarray, V: np.ndarray, C: float) -> np.ndarray:
    K = V.shape[1]
    ref_point = np.zeros((K,), dtype=float)
    for k in range(K):
        ref_point[k] = _knapsack_optimized_int(W, V[:, k], C)
    return ref_point


def _compute_moead_rankings(costs: np.ndarray, pop_size: int, n_objectives: int) -> np.ndarray:
    if costs.shape[0] == 0:
        return np.array([])

    if n_objectives == 2:
        weights = []
        n_weights = min(pop_size, 20)
        for i in range(n_weights):
            w1 = i / (n_weights - 1)
            w2 = 1.0 - w1
            weights.append([w1, w2])
        weights = np.array(weights)
    else:
        rng = np.random.default_rng(42)
        weights = rng.random((min(pop_size, 20), n_objectives))
        weights = weights / weights.sum(axis=1, keepdims=True)

    rankings = np.zeros(len(costs), dtype=int)

    costs_min = costs.min(axis=0)
    costs_max = costs.max(axis=0)
    costs_range = costs_max - costs_min
    costs_range[costs_range < 1e-10] = 1.0
    costs_normalized = (costs - costs_min) / costs_range

    for weight in weights:
        weighted_costs = np.max(costs_normalized * weight, axis=1)

        order = np.argsort(weighted_costs)
        for rank, idx in enumerate(order):
            rankings[idx] = min(rankings[idx], rank) if rankings[idx] > 0 else rank

    return rankings


def _compute_llmmop_rankings(costs: np.ndarray) -> np.ndarray:
    if costs.shape[0] == 0:
        return np.array([])

    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
    nds = NonDominatedSorting()
    fronts = nds.do(costs)

    length = len(costs)
    rankings = np.empty(length, dtype=np.int32)

    for rank, ids in enumerate(fronts):
        rankings[ids] = rank + 1

    return rankings


def _compute_crowding_distance(costs: np.ndarray) -> np.ndarray:
    n_individuals, n_objectives = costs.shape
    distances = np.zeros(n_individuals)

    for obj in range(n_objectives):
        sorted_indices = np.argsort(costs[:, obj])

        distances[sorted_indices[0]] = float('inf')
        distances[sorted_indices[-1]] = float('inf')

        obj_range = costs[sorted_indices[-1], obj] - costs[sorted_indices[0], obj]
        if obj_range > 0:
            for i in range(1, n_individuals - 1):
                curr_idx = sorted_indices[i]
                prev_idx = sorted_indices[i - 1]
                next_idx = sorted_indices[i + 1]

                distance = (costs[next_idx, obj] - costs[prev_idx, obj]) / obj_range
                distances[curr_idx] += distance

    return distances


def repair_individual(x: np.ndarray, W: np.ndarray, C: float, V: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = x.astype(np.int8, copy=True)
    wsum = float(np.dot(W, x))

    if wsum > C + 1e-9:
        idx = np.where(x == 1)[0]
        if idx.size > 0:
            profit = V[idx, :].sum(axis=1)
            density = profit / (W[idx] + 1e-12)
            order = np.argsort(density)
            for j in order:
                x[idx[j]] = 0
                wsum -= W[idx[j]]
                if wsum <= C + 1e-9:
                    break

    if wsum <= C + 1e-9:
        cand = np.where(x == 0)[0]
        if cand.size > 0:
            profit = V[cand, :].sum(axis=1)
            density = profit / (W[cand] + 1e-12)
            noise = rng.uniform(0.95, 1.05, size=cand.size)
            order = np.argsort(-(density * noise))
            for j in order:
                u = cand[j]
                if wsum + W[u] <= C + 1e-9:
                    x[u] = 1
                    wsum += W[u]

    return x


def validate_individual(x: np.ndarray, W: np.ndarray, C: float) -> Tuple[bool, str]:
    try:
        x = np.asarray(x, dtype=int)

        if not np.all(np.isin(x, [0, 1])):
            invalid_values = np.unique(x[~np.isin(x, [0, 1])])
            return False, f"Invalid binary values: {invalid_values}, expected only 0 and 1"

        weight_sum = np.dot(W, x)
        if weight_sum > C + 1e-9:
            return False, f"Capacity constraint violated: weight_sum={weight_sum:.2f} > capacity={C}"

        return True, "Valid MOKP solution"

    except Exception as e:
        return False, f"Validation error: {str(e)}"


def solve_instance_via_evolution(W: np.ndarray, C: float, V: np.ndarray,
                                 pop_size: int = 100,
                                 n_generations: int = 200,
                                 rng_seed: int = 42,
                                 timeout: float = None) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(rng_seed)
    N = W.shape[0]
    K = V.shape[1]

    start_time = time.time()
    timeout_seconds = timeout
    if timeout_seconds is None:
        env_timeout = os.environ.get("EVAL_TIMEOUT")
        if env_timeout:
            timeout_seconds = float(env_timeout) - 10

    print(f"DEBUG: Starting MOKP evolution with timeout={timeout_seconds}s")
    print(f"DEBUG: Problem size: N={N}, K={K}, C={C}")

    pop = []
    for _ in range(pop_size):
        x = rng.integers(0, 2, size=N, dtype=np.int8)
        x = repair_individual(x, W, C, V, rng)
        pop.append(x)

    print(f"DEBUG: Initialized population with {len(pop)} individuals")

    next_gen_fn = _load_next_generation_from_gptpath()

    completed_generations = 0
    timeout_reached = False

    for gen in range(n_generations):
        if timeout_seconds is not None:
            elapsed_time = time.time() - start_time
            if elapsed_time > timeout_seconds:
                print(f"DEBUG: Timeout reached at generation {gen} (elapsed: {elapsed_time:.2f}s)")
                timeout_reached = True
                break

        try:
            costs = []
            for x in pop:
                profits = x @ V
                cost = -profits
                costs.append(cost)
            costs = np.array(costs)

            use_moead = os.environ.get("USE_MOEAD", "false").lower() == "true"
            if use_moead:
                rankings = _compute_moead_rankings(costs, pop_size, K)
            else:
                rankings = _compute_llmmop_rankings(costs)

            problem_data = {
                'W': W,
                'C': C,
                'V': V,
                'rankings': rankings
            }

            new_pop = next_gen_fn(pop, problem_data, rng)

            if not isinstance(new_pop, (list, np.ndarray)):
                raise ValueError(f"next_generation returned invalid type: {type(new_pop)}")

            if isinstance(new_pop, np.ndarray):
                new_pop = [new_pop[i] for i in range(len(new_pop))]

            for i, x in enumerate(new_pop):
                is_valid, error_msg = validate_individual(x, W, C)
                if not is_valid:
                    raise ValueError(
                        f"Invalid MOKP solution at generation {gen}, individual {i}: {error_msg}. "
                        f"Solution: {x}"
                    )

            validated_pop = [np.asarray(x) for x in new_pop]

            pop = validated_pop
            completed_generations = gen + 1

            if gen % 100 == 0:
                elapsed_time = time.time() - start_time
                print(f"DEBUG: Generation {gen} completed, elapsed: {elapsed_time:.2f}s")

        except Exception as e:
            raise RuntimeError(f"LLM next_generation failed at generation {gen}: {e}")

    total_time = time.time() - start_time
    if timeout_reached:
        print(f"DEBUG: Evolution terminated early due to timeout after {completed_generations}/{n_generations} generations ({total_time:.2f}s)")
    else:
        print(f"DEBUG: Evolution completed all {completed_generations}/{n_generations} generations ({total_time:.2f}s)")

    costs = []
    for x in pop:
        profits = x @ V
        cost = -profits
        costs.append(cost)
    costs = np.array(costs)

    print(f"DEBUG: Final costs shape: {costs.shape}")
    print(f"DEBUG: Costs range: [{costs.min():.2f}, {costs.max():.2f}]")

    mask = pareto_mask(costs)
    print(f"DEBUG: Pareto mask sum: {mask.sum()}/{len(mask)}")

    pareto_costs = costs[mask]
    pareto_X = np.array([pop[i] for i, m in enumerate(mask) if m], dtype=int)

    if len(pareto_costs) > 1:
        unique_indices = []
        seen = set()
        for i, cost in enumerate(pareto_costs):
            cost_tuple = tuple(cost.round(10))
            if cost_tuple not in seen:
                seen.add(cost_tuple)
                unique_indices.append(i)

        if len(unique_indices) < len(pareto_costs):
            print(f"DEBUG: Found {len(pareto_costs) - len(unique_indices)} duplicate solutions, removing them")
            pareto_costs = pareto_costs[unique_indices]
            pareto_X = pareto_X[unique_indices]

    print(f"DEBUG: Final Pareto front size: {len(pareto_costs)}")

    return pareto_costs, pareto_X


def run_eval(root_dir: str, mode: str = "train") -> float:
    dataset_path = os.environ.get("MELA_DATASET", "").strip()
    if not dataset_path:
        raise FileNotFoundError("Specify the .pkl dataset path via the MELA_DATASET environment variable.")

    pop_size = int(os.environ.get("MOKP_POP", "100"))
    n_gen = int(os.environ.get("MOKP_GEN", "200"))
    seed = int(os.environ.get("MOKP_SEED", "2025"))
    ref_scale = float(os.environ.get("REF_SCALE", "1.0"))
    mc_samples = int(os.environ.get("MC_SAMPLES", "200000"))
    n_runs = int(os.environ.get("EVAL_REPEATS", "10"))

    W_list, C_list, V_list, RefPoint_list = load_mokp_dataset(dataset_path)
    n_instances = len(W_list)

    out_root = os.environ.get("OUT_ROOT", os.path.join(root_dir, "outputs", "mokp"))
    iter_id = os.environ.get("METHOD_ITER")
    method_id = os.environ.get("METHOD_IDX")
    if isinstance(iter_id, str) and isinstance(method_id, str):
        base_dir = os.path.join(out_root, f"iter_{iter_id}", f"method_{method_id}")
        file_prefix = f"pareto_front_iter{iter_id}"
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_dir = os.path.join(out_root, "unspecified", stamp)
        file_prefix = f"pareto_front_{stamp}"
    os.makedirs(base_dir, exist_ok=True)

    hv_scores: List[float] = []
    T_curves: List[List[np.ndarray]] = []
    t0 = time.time()

    for idx in range(n_instances):
        W, C, V = W_list[idx], C_list[idx], V_list[idx]

        hv_runs = []
        for r in range(n_runs):
            run_seed = seed + idx * 1000 + r

            try:
                per_instance_timeout = None
                env_timeout = os.environ.get("EVAL_TIMEOUT")
                if env_timeout:
                    total_timeout = float(env_timeout)
                    total_instances = len(W_list)
                    total_repeats = n_runs

                    if total_instances * total_repeats > 0:
                        per_run_timeout = (total_timeout * 0.85) / (total_instances * total_repeats)
                        per_instance_timeout = per_run_timeout
                    else:
                        per_instance_timeout = total_timeout * 0.8

                pareto_costs, pareto_X = solve_instance_via_evolution(
                    W, C, V, pop_size=pop_size, n_generations=n_gen,
                    rng_seed=run_seed, timeout=per_instance_timeout
                )
            except Exception as e:
                if os.environ.get("MELA_FINAL_ATTEMPT", "0") == "1":
                    print(f"[MELA] Final attempt failed: {e}")
                    print(float("inf"))
                    return float("inf")
                raise

            front_file = os.path.join(base_dir, f"{file_prefix}_inst{idx}_run{r}.npz")
            np.savez_compressed(
                front_file,
                front_costs=pareto_costs,
                front_X=pareto_X,
                inst_idx=np.int32(idx),
                run_idx=np.int32(r),
                dataset=np.array(os.path.basename(dataset_path)),
                N=np.int32(W.shape[0]),
                K=np.int32(V.shape[0])
            )

            with np.load(front_file) as _npz:
                front_costs_saved = np.asarray(_npz["front_costs"], dtype=float)

            ref_point = RefPoint_list[idx] if RefPoint_list else None
            if ref_point is None or len(ref_point) != front_costs_saved.shape[1]:
                ref_point = _ref_from_data_generate_style(W, V, C)

            hv_one = hv_llmmop(front_costs_saved, ref_point)
            hv_runs.append(float(hv_one))

        hv_inst_mean = float(np.mean(hv_runs)) if hv_runs else 0.0
        hv_scores.append(hv_inst_mean)

        if os.environ.get("MOKP_SIMPLE_OUTPUT", "0") == "1":
            print(f"Instance {idx + 1}: HV = {hv_inst_mean:.6f}")

        T = 10
        val = 1.0 - hv_inst_mean
        T_curves.append([np.full((T,), val, dtype=float)])

    summary_pkl = os.path.join(base_dir, f"{file_prefix}_summary.pkl")
    with open(summary_pkl, "wb") as f:
        pickle.dump({
            "record": T_curves,
            "time": float(time.time() - t0),
            "alg": "MELA-MOKP",
        }, f)

    avg_hv = float(np.mean(hv_scores)) if hv_scores else 0.0

    print(f"[MOKP] Average HV: {avg_hv:.6f}")
    print(f"{avg_hv:.6f}")
    return avg_hv


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python -m evaluators.MOKP.main <root_dir> train", file=sys.stderr)
        sys.exit(2)
    ROOT = sys.argv[1]
    MODE = sys.argv[2]
    run_eval(ROOT, MODE)
