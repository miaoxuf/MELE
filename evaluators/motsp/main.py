from __future__ import annotations
import os, re, sys, time, pickle, argparse, logging
import importlib.util
from datetime import datetime
from typing import List, Tuple, Optional
import numpy as np

try:
    from evaluators.motsp.motsp import evaluate_population, nondominated_mask
except ImportError:
    from motsp import evaluate_population, nondominated_mask


def import_gpt():
    gpt_path = os.environ.get("GPT_PATH", "").strip()
    if gpt_path and os.path.isfile(gpt_path):
        spec = importlib.util.spec_from_file_location("gpt", gpt_path)
        mod = importlib.util.module_from_spec(spec)
        
        try:
            from evaluators.motsp.motsp import evaluate_population, pareto_ranks
        except ImportError:
            from motsp import evaluate_population, pareto_ranks
        import numpy as np
        
        if not hasattr(mod, 'evaluate_population'):
            mod.evaluate_population = evaluate_population
        if not hasattr(mod, 'pareto_ranks'):
            mod.pareto_ranks = pareto_ranks
        if not hasattr(mod, 'nondominated_mask'):
            mod.nondominated_mask = _nondominated_mask
        mod.np = np
        
        def validate_select_op(original_select_op):
            def wrapper(pop, costs, rng):
                result = original_select_op(pop, costs, rng)
                if isinstance(result, tuple) and len(result) == 2:
                    p1, p2 = result
                    if isinstance(p1, (int, np.integer)) or isinstance(p2, (int, np.integer)):
                        logging.warning("Contract violation detected: select_op returning indices, converting to permutations")
                        if isinstance(p1, (int, np.integer)):
                            p1 = pop[p1].copy()
                        if isinstance(p2, (int, np.integer)):
                            p2 = pop[p2].copy()
                        return p1, p2
                return result
            return wrapper
        
        spec.loader.exec_module(mod)
        
        required_functions = ['next_generation']
        forbidden_functions = ['heuristics', 'heuristics_v2', 'reproduction']
        
        missing_functions = [f for f in required_functions if not hasattr(mod, f)]
        wrong_functions = [f for f in forbidden_functions if hasattr(mod, f)]
        
        if missing_functions:
            logging.error(f"MOTSP contract violation: Missing required functions: {missing_functions}")
            raise RuntimeError(f"Generated code is missing required MOTSP functions: {missing_functions}")
            
        if wrong_functions:
            logging.error(f"MOTSP contract violation: Found forbidden functions for other problems: {wrong_functions}")
            raise RuntimeError(f"Generated code contains functions from other problems: {wrong_functions}")
            
        return mod
    import gpt as mod
    return mod

def _get_repro_fn(gpt_mod):
    if hasattr(gpt_mod, "next_generation"):
        return getattr(gpt_mod, "next_generation")
    return None

def _nondominated_mask(costs: np.ndarray) -> np.ndarray:
    C = np.asarray(costs, dtype=float)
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

try:
    from pymoo.indicators.hv import HV as _PymooHV
except Exception:
    _PymooHV = None


def hv_llmmop(costs: np.ndarray,
              ref_min: np.ndarray,
              ref_max: np.ndarray,
              ref_scale: float = 1,
              mc_samples: int = 200_000) -> float:
    costs = np.asarray(costs, dtype=float)
    if costs.size == 0:
        print("DEBUG HV: Empty costs, returning 0.0")
        return 0.0

    if np.isinf(costs).any() or np.isnan(costs).any():
        print("DEBUG HV: Detected inf/nan in costs, filtering out")
        valid_mask = np.isfinite(costs).all(axis=1)
        if not valid_mask.any():
            print("DEBUG HV: No valid costs after filtering, returning 0.0")
            return 0.0
        costs = costs[valid_mask]
        print(f"DEBUG HV: Filtered costs shape: {costs.shape}")

    print(f"DEBUG HV: Input costs shape: {costs.shape}")
    print(f"DEBUG HV: Input costs: \n{costs}")

    K = costs.shape[1]

    if len(costs) == 1:
        print("DEBUG HV: Single point detected, returning very small HV")
        return 1e-6
    rmin = np.asarray(ref_min, dtype=float).reshape(-1)
    rmax = np.asarray(ref_max, dtype=float).reshape(-1)

    print(f"DEBUG HV: ref_min: {rmin}")
    print(f"DEBUG HV: ref_max: {rmax}")

    denom = rmax - rmin
    zero = (np.abs(denom) < 1e-12)
    if np.any(zero):
        denom = denom.copy()
        denom[zero] = 1.0
        print(f"DEBUG HV: Fixed zero denominators (division): {zero}")

    Z = (costs - rmin) / denom
    Z = np.clip(Z, 0.0, None)

    print(f"DEBUG HV: Normalized Z: \n{Z}")
    print(f"DEBUG HV: Z range: [{Z.min():.4f}, {Z.max():.4f}]")

    ref_point = np.ones(K, dtype=float) * float(ref_scale)
    print(f"DEBUG HV: ref_point: {ref_point}")

    dominated_by_ref = (Z <= ref_point).all(axis=1)
    print(f"DEBUG HV: Points dominated by ref_point: {dominated_by_ref.sum()}/{len(Z)}")

    if (_PymooHV is not None) and (K <= 5):
        try:
            hv_result = float(_PymooHV(ref_point=ref_point).do(Z))
            print(f"DEBUG HV: Pymoo result: {hv_result}")
            return hv_result
        except Exception as e:
            print(f"DEBUG HV: Pymoo failed: {e}")

    rng = np.random.default_rng(12345)
    samples = rng.random((mc_samples, K)) * ref_scale
    dominated = np.zeros(mc_samples, dtype=bool)
    for z in Z:
        dominated |= (samples >= z).all(axis=1)

    hv_result = float(np.mean(dominated) * (ref_scale ** K))
    print(f"DEBUG HV: MC result: {hv_result}")
    return hv_result

class _ShimTSP:   pass
class _ShimMOTSP: pass

class _MainMappingUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "TSP":   return _ShimTSP
        if name == "MOTSP": return _ShimMOTSP
        return super().find_class(module, name)

def _pickle_load_with_main_mapping(fp):
    return _MainMappingUnpickler(fp).load()

def load_dataset_any(path: str) -> Tuple[object, Optional[List[np.ndarray]], Optional[List[np.ndarray]]]:
    if path.lower().endswith(".npy"):
        arr = np.load(path, allow_pickle=True)
        return arr, None, None

    with open(path, "rb") as f:
        obj = _pickle_load_with_main_mapping(f)

    def _to_knn(a):
        a = np.asarray(a, dtype=float)
        if a.ndim == 3:
            return a
        if a.ndim == 4 and a.shape[0] == 1:
            return a[0]
        raise ValueError("Unsupported array shape in pkl")

    if isinstance(obj, list):
        mats = []
        rmin_list = []
        rmax_list = []

        for it in obj:
            if hasattr(it, "distances"):
                mats.append(_to_knn(getattr(it, "distances")))
            elif hasattr(it, "tsps"):
                tsps = getattr(it, "tsps")
                if isinstance(tsps, list) and len(tsps) > 0:
                    dist_stack = np.array([tsp.D if hasattr(tsp, 'D') else tsp for tsp in tsps])
                    mats.append(dist_stack)
            elif isinstance(it, np.ndarray):
                mats.append(_to_knn(it))
            elif isinstance(it, dict) and "distances" in it:
                mats.append(_to_knn(it["distances"]))

            rmin_i = None
            rmax_i = None
            if hasattr(it, "ref_point_min"):
                try:
                    rmin_i = np.asarray(getattr(it, "ref_point_min"), dtype=float)
                except (ValueError, TypeError):
                    rmin_i = None
            if hasattr(it, "ref_point_max"):
                try:
                    rmax_i = np.asarray(getattr(it, "ref_point_max"), dtype=float)
                except (ValueError, TypeError):
                    rmax_i = None
                    
            rmin_list.append(rmin_i)
            rmax_list.append(rmax_i)

        if any(r is not None for r in rmin_list) and any(r is not None for r in rmax_list):
            return mats, rmin_list, rmax_list
        else:
            return mats, None, None

    if isinstance(obj, dict):
        if "distances" in obj:
            return [_to_knn(obj["distances"])], None, None
        if "instances" in obj:
            mats = []
            rmin, rmax = [], []
            for it in obj["instances"]:
                mats.append(_to_knn(it["distances"]))
                rmin.append(np.asarray(it.get("ref_min")) if "ref_min" in it else None)
                rmax.append(np.asarray(it.get("ref_max")) if "ref_max" in it else None)
            if any(v is not None for v in rmin) and any(v is not None for v in rmax):
                return mats, rmin, rmax
            return mats, None, None

    arr = np.asarray(obj, dtype=object)
    return arr, None, None


def validate_tsp_solution(solution: np.ndarray, N: int) -> Tuple[bool, str]:
    try:
        solution = np.asarray(solution, dtype=int)

        if len(solution) != N:
            return False, f"Length mismatch: expected {N}, got {len(solution)}"

        solution_set = set(solution)
        expected_set = set(range(N))
        if solution_set != expected_set:
            missing = expected_set - solution_set
            extra = solution_set - expected_set
            return False, f"Invalid cities - Missing: {missing}, Extra: {extra}"

        if len(solution) != len(solution_set):
            duplicates = [x for x in solution if list(solution).count(x) > 1]
            return False, f"Duplicate cities found: {set(duplicates)}"

        if min(solution) != 0 or max(solution) != N-1:
            return False, f"Invalid range: min={min(solution)}, max={max(solution)}, expected [0, {N-1}]"

        return True, "Valid TSP solution"

    except Exception as e:
        return False, f"Validation error: {str(e)}"


def solve_instance_via_reproduction(dist_mats: np.ndarray,
                                    pop_size: int = 100,
                                    n_generations: int = 200,
                                    rng_seed: int = 42,
                                    timeout: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(rng_seed)
    K, N, _ = dist_mats.shape

    start_time = time.time()
    timeout_seconds = None
    if timeout is not None:
        timeout_seconds = timeout
    else:
        env_timeout = os.environ.get("EVAL_TIMEOUT")
        if env_timeout:
            timeout_seconds = float(env_timeout) - 10
    
    print(f"DEBUG: Starting evolution with timeout={timeout_seconds}s")

    dist_mats = np.asarray(dist_mats, dtype=float)
    if np.isinf(dist_mats).any():
        print("DEBUG: Detected inf values in distance matrices, replacing with large finite values")
        max_finite = np.nanmax(dist_mats[~np.isinf(dist_mats)])
        if np.isnan(max_finite) or max_finite <= 0:
            max_finite = 1000.0
        replacement_value = max_finite * 100
        dist_mats = np.where(np.isinf(dist_mats), replacement_value, dist_mats)
        print(f"DEBUG: Replaced inf values with {replacement_value}")

    print(f"DEBUG: dist_mats shape: {dist_mats.shape}")
    print(f"DEBUG: dist_mats[0] sample (first 3x3): \n{dist_mats[0, :3, :3]}")
    print(f"DEBUG: dist_mats min/max: [{dist_mats.min():.2f}, {dist_mats.max():.2f}]")

    pop = [rng.permutation(N).astype(int) for _ in range(pop_size)]
    print(f"DEBUG: Initial pop[0]: {pop[0]}")
    print(f"DEBUG: Initial pop[1]: {pop[1] if len(pop) > 1 else 'N/A'}")
    print(f"DEBUG: Initial unique count: {len(set(map(tuple, pop)))}")

    repro_fn = _get_repro_fn(import_gpt())
    if repro_fn is None:
        raise RuntimeError("gpt.py does not provide next_generation(pop, dist_mats, rng) function.")

    unique_initial = len(set(map(tuple, pop)))
    print(f"DEBUG: Initial population diversity: {unique_initial}/{pop_size} unique")

    completed_generations = 0
    timeout_reached = False

    for gen in range(n_generations):
        if timeout_seconds is not None:
            elapsed_time = time.time() - start_time
            if elapsed_time > timeout_seconds:
                print(f"DEBUG: Timeout reached at generation {gen} (elapsed: {elapsed_time:.2f}s), stopping evolution")
                timeout_reached = True
                break
        
        try:
            new_pop = repro_fn(pop, dist_mats, rng)

            for i, solution in enumerate(new_pop):
                is_valid, error_msg = validate_tsp_solution(solution, N)
                if not is_valid:
                    raise ValueError(
                        f"Invalid TSP solution at generation {gen}, individual {i}: {error_msg}. "
                        f"Solution: {solution}"
                    )

            pop = new_pop
            completed_generations = gen + 1

            if gen % 100 == 0:
                elapsed_time = time.time() - start_time
                print(f"DEBUG: After gen {gen}, pop[0]: {pop[0]}")
                print(f"DEBUG: Pop size after evolution: {len(pop)}, elapsed: {elapsed_time:.2f}s")
        except Exception as e:
            raise RuntimeError(f"LLM next_generation failed at generation {gen}: {e}")

    total_time = time.time() - start_time
    if timeout_reached:
        print(f"DEBUG: Evolution terminated early due to timeout after {completed_generations}/{n_generations} generations ({total_time:.2f}s)")
    else:
        print(f"DEBUG: Evolution completed all {completed_generations}/{n_generations} generations ({total_time:.2f}s)")

    costs = evaluate_population(pop, dist_mats)
    print(f"DEBUG: Costs shape: {costs.shape}")
    print(f"DEBUG: Costs sample (first 3): \n{costs[:3]}")
    print(f"DEBUG: Costs range: [{costs.min():.2f}, {costs.max():.2f}]")

    mask = nondominated_mask(costs)
    print(f"DEBUG: Nondominated mask sum: {mask.sum()}/{len(mask)}")

    pareto_costs = costs[mask]
    pareto_paths = np.array([np.asarray(pop[i], dtype=int) for i, m in enumerate(mask) if m], dtype=int)

    print(f"DEBUG: Pareto costs shape before dedup: {pareto_costs.shape}")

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
            pareto_paths = pareto_paths[unique_indices]

    print(f"DEBUG: Final Pareto costs shape: {pareto_costs.shape}")
    print(f"DEBUG: Final Pareto costs: \n{pareto_costs}")

    return pareto_costs, pareto_paths



def run_mele_mode(root_dir: str) -> float:
    dataset_path = os.environ.get("MELA_DATASET", os.path.join(root_dir, "evaluators", "motsp", "dataset", "motsp_train.pkl"))
    eval_repeats = int(os.environ.get("EVAL_REPEATS", "10"))
    ref_scale = float(os.environ.get("MELA_HV_REF_SCALE", "1"))
    mc_samples = int(os.environ.get("MELA_HV_MC", "200000"))
    n_iter = int(os.environ.get("MOTSP_N_ITER", "200"))
    n_pop  = int(os.environ.get("MOTSP_POP",  "100"))

    out_root = os.environ.get("OUT_ROOT", os.path.join(root_dir, "outputs", "motsp"))
    iter_id  = os.environ.get("METHOD_ITER")
    raw_mid  = os.environ.get("METHOD_IDX")

    dist_dataset, ref_points_min, ref_points_max = load_dataset_any(dataset_path)

    method_id, cand_id = None, None
    if isinstance(raw_mid, str):
        m = re.match(r"^(\d+)(?:_cand(\d+))?$", raw_mid)
        if m:
            method_id, cand_id = m.group(1), m.group(2)
    if isinstance(iter_id, str) and isinstance(method_id, str):
        base_dir    = os.path.join(out_root, f"iter_{iter_id}", f"method_{method_id}")
        file_prefix = f"pareto_front_iter{iter_id}"
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_dir    = os.path.join(out_root, "unspecified", stamp)
        file_prefix = f"pareto_front_{stamp}"
    os.makedirs(base_dir, exist_ok=True)

    iter_items = []
    if isinstance(dist_dataset, np.ndarray):
        for i in range(dist_dataset.shape[0]):
            rmin_i = None if ref_points_min is None else ref_points_min[i]
            rmax_i = None if ref_points_max is None else ref_points_max[i]
            iter_items.append((i, dist_dataset[i], rmin_i, rmax_i))
    else:
        for i, mats_i in enumerate(dist_dataset):
            rmin_i = None if ref_points_min is None else ref_points_min[i]
            rmax_i = None if ref_points_max is None else ref_points_max[i]
            iter_items.append((i, mats_i, rmin_i, rmax_i))

    per_inst_curves: List[List[np.ndarray]] = []
    scores: List[float] = []
    t0 = time.time()

    for idx, dist_mats, rmin_i, rmax_i in iter_items:
        K_i, N_i = dist_mats.shape[0], dist_mats.shape[1]
        ref_min = None if rmin_i is None else np.asarray(rmin_i, dtype=float).reshape(-1)
        ref_max = None if rmax_i is None else np.asarray(rmax_i, dtype=float).reshape(-1)

        hv_runs = []
        for r in range(eval_repeats):
            seed = 42 + idx * 997 + r
            try:
                per_instance_timeout = None
                env_timeout = os.environ.get("EVAL_TIMEOUT")
                if env_timeout:
                    total_timeout = float(env_timeout)
                    total_instances = len(iter_items)
                    total_repeats = eval_repeats

                    if total_instances * total_repeats > 0:
                        per_run_timeout = (total_timeout * 0.85) / (total_instances * total_repeats)
                        per_instance_timeout = per_run_timeout
                    else:
                        per_instance_timeout = total_timeout * 0.8

                    logging.info(f"Timeout allocation: Total={total_timeout}s, Per run={per_instance_timeout:.1f}s "
                               f"(instances={total_instances}, repeats={total_repeats})")
                
                pareto_costs, pareto_paths = solve_instance_via_reproduction(
                    dist_mats, pop_size=n_pop, n_generations=n_iter, 
                    rng_seed=seed, timeout=per_instance_timeout
                )
            except Exception as e:
                if os.environ.get("MELA_FINAL_ATTEMPT", "0") == "1":
                    print(f"[MELA] Final attempt failed: {e}")
                    print(float("inf"))
                    return float("inf")
                raise

            if (ref_min is None) or (ref_max is None):
                if pareto_costs.size == 0:
                    print("WARNING: Empty pareto front, using default reference points")
                    ref_min = np.zeros(K_i, dtype=float)
                    ref_max = np.ones(K_i, dtype=float)
                else:
                    ref_min = np.min(pareto_costs, axis=0)
                    ref_max = np.max(pareto_costs, axis=0)
                    eq = (np.abs(ref_max - ref_min) < 1e-12)
                    if np.any(eq):
                        ref_max = ref_max.copy()
                        ref_max[eq] = ref_min[eq] + 1.0
                        print(f"WARNING: Fixed degenerate reference bounds: {eq}")
                print(f"DEBUG: Using ref_min={ref_min}, ref_max={ref_max}")

            np.savez_compressed(
                os.path.join(base_dir, f"{file_prefix}_inst{idx}_run{r}.npz"),
                front_costs=pareto_costs,
                front_paths=pareto_paths,
                inst_idx=np.int32(idx),
                run_idx=np.int32(r),
                dataset=np.array(os.path.basename(dataset_path)),
                N=np.int32(N_i),
                K=np.int32(K_i)
            )

            hv_one = hv_llmmop(pareto_costs, ref_min, ref_max, ref_scale=ref_scale, mc_samples=mc_samples)
            hv_runs.append(float(hv_one))

        score = float(np.mean(hv_runs)) if hv_runs else 0.0
        scores.append(score)

        T = 10
        curve = np.full((T,), 1.0 - score, dtype=float)
        per_inst_curves.append([curve])

    summary_pkl = os.path.join(base_dir, f"{file_prefix}_summary.pkl")
    with open(summary_pkl, "wb") as f:
        pickle.dump({"record": per_inst_curves, "time": float(time.time() - t0), "alg": "MELA"}, f)

    avg_hv = float(np.mean(scores)) if scores else 0.0
    print(f"[MELA] Average HV: {avg_hv:.6f}")
    print(f"[MELA] Average (1 - HV) saved to record: {1.0 - avg_hv:.6f}")

    try:
        gpt_path = os.environ.get("GPT_PATH", "")
        if gpt_path and os.path.isfile(gpt_path) and avg_hv > 0:
            with open(gpt_path, 'r', encoding='utf-8') as f:
                algorithm_code = f.read()

            encoded_result = f"{algorithm_code}|||{avg_hv}"
            os.environ["MOTSP_HV_RESULT"] = encoded_result
            print(f"[MELA] Saved algorithm with HV={avg_hv:.6f} for experience learning")
    except Exception as e:
        print(f"[MELA] Warning: Failed to save algorithm for experience learning: {e}")

    return 1.0 - avg_hv


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[2] in ("train", "test"):
        score = run_mele_mode(sys.argv[1])
        print(f"{float(score):.10f}", flush=True)
        sys.exit(0)

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, help=".npy or pkl file of shape (n_instances,K,N,N)")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--pop", type=int, default=20)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    os.environ.setdefault("MELA_DATASET", args.dataset)
    os.environ.setdefault("EVAL_REPEATS", str(args.repeats))
    os.environ.setdefault("MOTSP_POP", str(args.pop))
    os.environ.setdefault("MOTSP_N_ITER", str(args.iters))
    score = run_mele_mode(os.path.dirname(os.path.abspath(__file__)))
    print(f"{float(score):.10f}", flush=True)
