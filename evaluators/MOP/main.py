
from __future__ import annotations
import os
import sys
import time
import pickle
import importlib.util
from datetime import datetime
from typing import List, Tuple
import inspect as _inspect
import warnings

import numpy as np
from pymoo.algorithms.base.genetic import GeneticAlgorithm
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.survival.rank_and_crowding import RankAndCrowding
from pymoo.util.display.multi import MultiObjectiveOutput
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.optimize import minimize
from pymoo.indicators.igd import IGD
from pymoo.core.problem import Problem

try:
    from .mop import get_mop_problems, evaluate_population, igd_calculation, pareto_front_extraction
except Exception:
    _CUR_DIR = os.path.dirname(os.path.abspath(__file__))
    _PKG_ROOT = os.path.dirname(os.path.dirname(_CUR_DIR))
    if _PKG_ROOT not in sys.path:
        sys.path.insert(0, _PKG_ROOT)
    from evaluators.MOP.mop import get_mop_problems, evaluate_population, igd_calculation, pareto_front_extraction


def _load_next_generation_from_gptpath() -> callable:
    gpt_path = os.environ.get("GPT_PATH", "").strip()
    if not gpt_path or not os.path.isfile(gpt_path):
        raise FileNotFoundError(f"GPT_PATH not found or invalid: {gpt_path}")

    spec = importlib.util.spec_from_file_location("gpt", gpt_path)
    mod = importlib.util.module_from_spec(spec)
    mod.np = np
    try:
        from evaluators.MOP.mop import evaluate_population, pareto_front_extraction, igd_calculation
    except ImportError:
        from mop import evaluate_population, pareto_front_extraction, igd_calculation
    
    mod.evaluate_population = evaluate_population
    mod.pareto_front_extraction = pareto_front_extraction
    mod.igd_calculation = igd_calculation
    
    spec.loader.exec_module(mod)
    
    if not hasattr(mod, "next_generation"):
        raise AttributeError(f"No 'next_generation' function found in {gpt_path}")
    
    next_gen_func = mod.next_generation
    
    sig = _inspect.signature(next_gen_func)
    param_names = list(sig.parameters.keys())
    expected_params = ["pops", "search_trajectory", "xlb", "xub", "POP_SIZE", "N_P", "current_gen", "max_gen"]
    
    if param_names != expected_params:
        raise ValueError(f"Invalid next_generation signature. Expected: {expected_params}, Got: {param_names}")
    
    return next_gen_func


class MOPProblemWrapper(Problem):
    def __init__(self, prob_data):
        self.prob_data = prob_data
        super().__init__(
            n_var=prob_data['n_var'],
            n_obj=prob_data['n_obj'],
            xl=prob_data['xlb'],
            xu=prob_data['xub']
        )
        self._pareto_front = prob_data['true_front']
    
    def _evaluate(self, X, out, *args, **kwargs):
        costs = evaluate_population(X, self.prob_data)
        out['F'] = costs
    
    def pareto_front(self):
        return self._pareto_front


class LLM_MOEA(GeneticAlgorithm):
    def __init__(self, algorithm_code_path, pop_size=100, max_gen=200, traj_cap=None, **kwargs):
        if traj_cap is None:
            traj_cap = 2 * pop_size
        super().__init__(
            pop_size=pop_size,
            sampling=FloatRandomSampling(),
            survival=RankAndCrowding(),
            output=MultiObjectiveOutput(),
            advance_after_initial_infill=True,
            **kwargs
        )
        self.nds = NonDominatedSorting()

        self.algorithm_code_path = algorithm_code_path
        if not os.path.isfile(algorithm_code_path):
            raise FileNotFoundError(f"Algorithm code file not found: {algorithm_code_path}")

        self._validate_algorithm_code()

        self.search_trajectory = {
            'individuals': None,
            'objectives': None,
            'rankings': None,
        }
        self.traj_cap = traj_cap
        self.max_gen = max_gen
    
    def _validate_algorithm_code(self):
        try:
            with open(self.algorithm_code_path, 'r', encoding='utf-8') as f:
                code = f.read()

            ns = {'__builtins__': __builtins__, 'np': np}
            exec(code, ns)

            if 'next_generation' not in ns:
                raise ValueError("Algorithm code must contain 'next_generation' function")

        except Exception as e:
            raise RuntimeError(f"Failed to validate algorithm code: {e}")

    def _load_next_generation(self):
        try:
            with open(self.algorithm_code_path, 'r', encoding='utf-8') as f:
                code = f.read()

            ns = {
                '__builtins__': __builtins__,
                'np': np,
                'evaluate_population': evaluate_population,
                'pareto_front_extraction': pareto_front_extraction,
                'igd_calculation': igd_calculation,
            }
            exec(code, ns)
            return ns['next_generation']

        except Exception as e:
            raise RuntimeError(f"Failed to load next_generation function: {e}")
    

    def obtain_ranking(self, objectives):
        fronts = self.nds.do(objectives)
        rankings = np.zeros(len(objectives), dtype=int)
        for rank, indices in enumerate(fronts):
            rankings[indices] = rank + 1
        return rankings

    def _infill(self):
        pop_X = self.pop.get('X')
        pop_F = self.pop.get('F')

        if np.any(np.isnan(pop_X)) or np.any(np.isinf(pop_X)):
            print("Warning: Invalid population values detected, using fallback sampling")
            fallback_sampling = FloatRandomSampling()
            return fallback_sampling(self.problem, self.pop_size)

        rankings = self.obtain_ranking(pop_F)

        survival = RankAndCrowding()
        survival.do(self.problem, self.pop, n_survive=len(pop_F))
        crowding_distances = self.pop.get('crowding')

        if crowding_distances is None:
            print("Warning: Crowding distance calculation returned None, using uniform values", file=sys.stderr)
            crowding_distances = np.ones(len(pop_F))

        pops = {
            'individuals': pop_X.copy(),
            'objectives': pop_F.copy(),
            'rankings': rankings.copy(),
            'crowding_distances': crowding_distances.copy()
        }

        cap = self.traj_cap
        if self.search_trajectory['individuals'] is None:
            self.search_trajectory['individuals'] = np.copy(pops['individuals'])
            self.search_trajectory['objectives'] = np.copy(pops['objectives'])
        else:
            self.search_trajectory['individuals'] = np.append(
                self.search_trajectory['individuals'], pops['individuals'], axis=0
            )
            self.search_trajectory['objectives'] = np.append(
                self.search_trajectory['objectives'], pops['objectives'], axis=0
            )
        if cap is not None:
            self.search_trajectory['individuals'] = self.search_trajectory['individuals'][-cap:]
            self.search_trajectory['objectives'] = self.search_trajectory['objectives'][-cap:]
        self.search_trajectory['rankings'] = self.obtain_ranking(
            self.search_trajectory['objectives']
        )

        try:
            next_generation = self._load_next_generation()

            new_X = next_generation(
                pops=pops,
                search_trajectory=self.search_trajectory,
                xlb=self.problem.xl,
                xub=self.problem.xu,
                POP_SIZE=self.pop_size,
                N_P=self.problem.n_var,
                current_gen=self.n_gen,
                max_gen=self.max_gen
            )
            
            new_X = np.asarray(new_X)
            if np.any(np.isnan(new_X)) or np.any(np.isinf(new_X)):
                print(f"Warning: LLM generated invalid values at generation {self.n_gen}, using fallback")
                fallback_sampling = FloatRandomSampling()
                return fallback_sampling(self.problem, self.pop_size)

            new_X = np.clip(new_X, self.problem.xl, self.problem.xu)

            expected_shape = (self.pop_size, self.problem.n_var)
            if new_X.shape != expected_shape:
                print(f"Warning: Invalid shape {new_X.shape}, expected {expected_shape}")
                fallback_sampling = FloatRandomSampling()
                return fallback_sampling(self.problem, self.pop_size)
            
            from pymoo.core.population import Population
            return Population.new('X', new_X)
            
        except Exception as e:
            import traceback
            print(f"Error in generation {self.n_gen}: {str(e)}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            raise RuntimeError(f"LLM next_generation failed at generation {self.n_gen}: {e}")


def run_mop_evolution(problem_data: dict, next_generation: callable, 
                      pop_size: int = 100, n_iter: int = 200, seed: int = None) -> dict:
    if seed is not None:
        np.random.seed(seed)
    
    problem = MOPProblemWrapper(problem_data)

    gpt_path = os.environ.get("GPT_PATH", "").strip()
    if not gpt_path or not os.path.isfile(gpt_path):
        raise FileNotFoundError(f"GPT_PATH not found: {gpt_path}")

    algorithm = LLM_MOEA(
        algorithm_code_path=gpt_path,
        pop_size=pop_size,
        max_gen=n_iter,
    )

    try:
        res = minimize(
            problem,
            algorithm,
            ('n_gen', n_iter),
            seed=seed,
            verbose=False,
            save_history=False
        )
        
        final_X = res.X
        final_F = res.F

        igd_value = float('inf')
        if problem_data['true_front'] is not None and final_F is not None:
            igd_value = igd_calculation(final_F, problem_data['true_front'])
        
        return {
            'final_population': final_X,
            'final_costs': final_F,
            'front_population': final_X,
            'front_costs': final_F,
            'igd': igd_value,
            'generations': n_iter
        }
        
    except Exception as e:
        import traceback
        print(f"Error in LLMMOP evolution: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return {
            'final_population': None,
            'final_costs': None,
            'front_population': None,
            'front_costs': None,
            'igd': float('inf'),
            'generations': 0
        }


def main():
    if len(sys.argv) < 3:
        print("Usage: python main.py <root_dir> <mode>")
        sys.exit(1)
    
    root_dir = sys.argv[1]
    mode = sys.argv[2]
    
    dataset_path = os.environ.get("MELA_DATASET", "")
    if not dataset_path:
        raise ValueError("MELA_DATASET environment variable not set")
    
    pop_size = int(os.environ.get("MOP_POP", 100))
    n_iter = int(os.environ.get("MOP_N_ITER", 200))
    eval_repeats = int(os.environ.get("EVAL_REPEATS", 10))
    seed_base = int(os.environ.get("MOP_SEED", 42))
    
    try:
        problems = get_mop_problems(dataset_path)
        print(f"Loaded {len(problems)} MOP problems from {dataset_path}")
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        print(float('inf'))
        sys.exit(1)

    try:
        next_generation = _load_next_generation_from_gptpath()
        print(f"Loaded next_generation from {os.environ.get('GPT_PATH')}")
    except Exception as e:
        print(f"Failed to load algorithm: {e}", file=sys.stderr)
        print(float('inf'))
        sys.exit(1)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = os.environ.get("OUT_ROOT", "outputs")
    method_iter = os.environ.get("METHOD_ITER", "iter_0")
    method_idx = os.environ.get("METHOD_IDX", "method_0")
    
    output_dir = os.path.join(out_root, f"mop-{method_iter}", timestamp)
    os.makedirs(output_dir, exist_ok=True)
    
    all_results = []
    total_igd = 0.0
    valid_runs = 0

    test_problems = problems
    
    for prob_idx, problem_data in enumerate(test_problems):
        prob_name = problem_data['name']
        print(f"Evaluating on problem {prob_idx+1}/{len(test_problems)}: {prob_name}")
        
        prob_igd_sum = 0.0
        prob_valid_runs = 0
        
        for run in range(eval_repeats):
            seed = run
            
            try:
                result = run_mop_evolution(
                    problem_data=problem_data,
                    next_generation=next_generation,
                    pop_size=pop_size,
                    n_iter=n_iter,
                    seed=seed
                )
                
                igd = result['igd']
                if not np.isinf(igd) and not np.isnan(igd):
                    prob_igd_sum += igd
                    prob_valid_runs += 1

                    output_file = os.path.join(output_dir, f"inst_{prob_idx}_run_{run}.npz")
                    np.savez(output_file,
                             front_costs=result['front_costs'],
                             front_solutions=result['front_population'])
                else:
                    print(f"  Run {run+1}: IGD={igd:.6f}, Gens={result['generations']}")
                    print(float('inf'))
                    return float('inf')

                print(f"  Run {run+1}: IGD={igd:.6f}, Gens={result['generations']}")
                
            except Exception as e:
                import traceback
                print(f"  Run {run+1}: Failed - {e}")
                traceback.print_exc(file=sys.stderr)

                print(float('inf'))
                return float('inf')
        
        if prob_valid_runs > 0:
            avg_igd = prob_igd_sum / prob_valid_runs
            total_igd += avg_igd
            valid_runs += 1
            print(f"Problem {prob_name} average IGD: {avg_igd:.6f} ({prob_valid_runs}/{eval_repeats} valid runs)")
        else:
            print(f"Problem {prob_name}: No valid runs")
    
    if valid_runs > 0:
        final_igd = total_igd / valid_runs
    else:
        final_igd = float('inf')
    
    summary = {
        'record': [final_igd] * 10,
        'scores': [final_igd],
        'meta': {
            'problems': len(test_problems),
            'valid_runs': valid_runs,
            'total_runs': len(test_problems) * eval_repeats,
            'pop_size': pop_size,
            'n_iter': n_iter,
            'timestamp': timestamp
        }
    }
    
    summary_file = os.path.join(output_dir, "_summary.pkl")
    with open(summary_file, 'wb') as f:
        pickle.dump(summary, f)
    
    print(final_igd)


if __name__ == "__main__":
    main()
