
import numpy as np
import pickle
import os
from pymoo.indicators.igd import IGD
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.algorithms.base.genetic import GeneticAlgorithm
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.survival.rank_and_crowding import RankAndCrowding
from pymoo.util.display.multi import MultiObjectiveOutput
from pymoo.optimize import minimize
from pymoo.core.problem import Problem


def get_mop_problems(dataset_path=None):
    if dataset_path is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        dataset_path = os.path.join(current_dir, "dataset", "MOP_train.pkl")
    
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"MOP dataset not found at {dataset_path}")
    
    try:
        with open(dataset_path, 'rb') as f:
            problems = pickle.load(f)
        return problems
    except Exception as e:
        raise RuntimeError(f"Failed to load MOP dataset: {e}")


def evaluate_population(pop, problem_data):
    pop = np.asarray(pop)
    if pop.ndim == 1:
        pop = pop.reshape(1, -1)
        
    problem = problem_data['problem']
    
    xlb, xub = problem_data['xlb'], problem_data['xub']
    pop = np.clip(pop, xlb, xub)
    
    costs = problem.evaluate(pop)
    
    return costs


def igd_calculation(front, true_front):
    if true_front is None:
        return float('inf')
        
    try:
        indicator = IGD(true_front)
        igd_value = indicator(front)
        return igd_value
    except Exception as e:
        print(f"Warning: IGD calculation failed: {e}")
        return float('inf')


def pareto_front_extraction(pop, costs):
    nds = NonDominatedSorting()
    fronts = nds.do(costs)
    
    if len(fronts) == 0 or len(fronts[0]) == 0:
        best_idx = np.argmin(np.sum(costs, axis=1))
        return pop[[best_idx]], costs[[best_idx]]
    
    front_indices = fronts[0]
    front_pop = pop[front_indices]
    front_costs = costs[front_indices]
    
    return front_pop, front_costs


def nondominated_mask(costs):
    nds = NonDominatedSorting()
    fronts = nds.do(costs)
    
    mask = np.zeros(len(costs), dtype=bool)
    if len(fronts) > 0 and len(fronts[0]) > 0:
        mask[fronts[0]] = True
        
    return mask


if __name__ == "__main__":
    print("Testing MOP utilities...")
    
    try:
        problems = get_mop_problems()
        print(f"Loaded {len(problems)} MOP problems from dataset")
        
        if problems:
            prob_data = problems[0]
            print(f"Testing problem: {prob_data['name']}")
            
            n_var = prob_data['n_var']
            pop_size = 10
            xlb, xub = prob_data['xlb'], prob_data['xub']
            
            pop = np.random.uniform(xlb, xub, (pop_size, n_var))
            
            costs = evaluate_population(pop, prob_data)
            print(f"Population shape: {pop.shape}, Costs shape: {costs.shape}")
            
            front_pop, front_costs = pareto_front_extraction(pop, costs)
            print(f"Pareto front size: {len(front_pop)}")
            
            if prob_data['true_front'] is not None:
                igd = igd_calculation(front_costs, prob_data['true_front'])
                print(f"IGD value: {igd}")
        
        print("MOP utilities test completed successfully.")
        
    except Exception as e:
        print(f"Test failed: {e}")
        print("Please run generate_mop_data.py first to create the dataset.")
