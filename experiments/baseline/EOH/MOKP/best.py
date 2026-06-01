import numpy as np

def next_generation(pops: dict, W: np.ndarray, C: np.ndarray, V: np.ndarray, POP_SIZE: int, N_P: int) -> np.ndarray:
    """Return the current population unchanged (identity operator).

    Args:
        pops: dict with 'individuals' (POP_SIZE x N_P binary int array) and
              'rankings' (POP_SIZE,).
        W: item weights, shape (N_P,).
        C: knapsack capacities (scalar or array).
        V: item values per objective, shape (N_P, N_obj).
        POP_SIZE: number of individuals.
        N_P: number of items.
    Returns:
        np.ndarray of shape (POP_SIZE, N_P) — binary (0/1) solutions.
        The framework applies a weight-repair step after this operator.
    """
    individuals = pops['individuals']
    rankings = pops['rankings']
    
    rank_weights = 1.0 / (rankings + 1)
    norm_weights = rank_weights / rank_weights.sum()
    
    hv_contrib = np.sum(V, axis=1) / (W + 1e-12)
    norm_values = V / (V.sum(axis=0, keepdims=True) + 1e-12)
    weighted_sum = np.sum(norm_values * np.arange(1, V.shape[1] + 1), axis=1)
    benefit_ratio = weighted_sum / (W + 1e-12)
    
    offspring = []
    for _ in range(POP_SIZE):
        candidates = np.random.choice(POP_SIZE, size=4, replace=False, p=norm_weights)
        tournament = individuals[candidates]
        tour_ranks = rankings[candidates]
        best_idx = candidates[np.argmin(tour_ranks)]
        second_idx = candidates[np.argsort(tour_ranks)[1]]
        parent1 = individuals[best_idx]
        parent2 = individuals[second_idx]
        
        cross_probs = 0.4 + 0.4 * (hv_contrib > np.percentile(hv_contrib, 75))
        mask = np.random.rand(N_P) < cross_probs
        child = np.where(mask, parent1, parent2)
        
        crowding = np.random.rand(POP_SIZE)
        if 'crowding' in pops:
            crowding = pops['crowding']
        parent_crowd = np.mean(crowding[candidates[:2]])
        base_rate = 0.02
        mut_rate = base_rate * (1.5 - parent_crowd)
        
        flip_mask = np.random.rand(N_P) < mut_rate
        child[flip_mask] = 1 - child[flip_mask]
        
        total_weight = np.sum(W * child)
        if total_weight > C:
            included = np.where(child == 1)[0]
            sorted_idx = included[np.argsort(benefit_ratio[included])]
            for idx in sorted_idx:
                child[idx] = 0
                total_weight -= W[idx]
                if total_weight <= C:
                    break
        
        if total_weight < C:
            excluded = np.where(child == 0)[0]
            sorted_idx = excluded[np.argsort(-benefit_ratio[excluded])]
            for idx in sorted_idx:
                if total_weight + W[idx] <= C:
                    child[idx] = 1
                    total_weight += W[idx]
        
        improved = True
        while improved:
            improved = False
            inc = np.where(child == 1)[0]
            exc = np.where(child == 0)[0]
            for i in inc:
                for j in exc:
                    if total_weight - W[i] + W[j] <= C and benefit_ratio[j] > benefit_ratio[i]:
                        child[i] = 0
                        child[j] = 1
                        total_weight = total_weight - W[i] + W[j]
                        improved = True
                        break
                if improved:
                    break
        
        offspring.append(child)
    
    return np.array(offspring)

