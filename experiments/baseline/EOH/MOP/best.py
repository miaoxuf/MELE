import numpy
import numpy as np

def next_generation(pops, search_trajectory, xlb: np.ndarray, xub: np.ndarray, POP_SIZE: int, N_P: int, current_gen: int, max_gen: int) -> np.ndarray:
    """Return the current population clipped to bounds (identity-like operator).

    Args:
        pops: dict with 'individuals' (POP_SIZE x N_P float array) and
              'rankings' (POP_SIZE,).
        search_trajectory: dict with historical individuals and fitness values.
        xlb: lower bounds, shape (N_P,).
        xub: upper bounds, shape (N_P,).
        POP_SIZE: number of individuals.
        N_P: number of decision variables.
        current_gen: current generation index.
        max_gen: total number of generations.
    Returns:
        np.ndarray of shape (POP_SIZE, N_P) — floats within [xlb, xub].
    """
    individuals = pops['individuals'].copy()
    rankings = pops['rankings']
    progress = current_gen / max_gen
    
    F = 0.5 - 0.3 * progress
    CR = 0.9 - 0.5 * progress
    gaussian_scale = 0.1 + 0.1 * progress
    
    new_population = np.zeros_like(individuals)
    
    for i in range(POP_SIZE):
        if np.random.rand() < 0.7:
            candidates = np.where(rankings <= rankings[i] + 1)[0]
            if len(candidates) >= 3:
                idxs = np.random.choice(candidates, 3, replace=False)
            else:
                idxs = np.random.choice(POP_SIZE, 3, replace=False)
            mutant = individuals[idxs[0]] + F * (individuals[idxs[1]] - individuals[idxs[2]])
        else:
            best_idx = np.argmin(rankings)
            idxs = np.random.choice(POP_SIZE, 2, replace=False)
            mutant = individuals[best_idx] + F * (individuals[idxs[0]] - individuals[idxs[1]])
        
        trial = individuals[i].copy()
        j_rand = np.random.randint(N_P)
        cross_start = np.random.randint(N_P)
        for j in range(N_P):
            if (j - cross_start) % N_P < int(CR * N_P) or j == j_rand:
                if np.random.rand() < 0.8:
                    trial[j] = mutant[j]
                else:
                    trial[j] = mutant[j] + np.random.normal(0, gaussian_scale * (xub[j] - xlb[j]))
        
        if np.random.rand() < 0.2 * (1 - progress):
            opposite = xlb + xub - trial
            rank_ratio = rankings[i] / (np.max(rankings) + 1e-8)
            trial = (1 - 0.5 * rank_ratio) * trial + 0.5 * rank_ratio * opposite
        
        new_population[i] = trial
    
    for d in range(N_P):
        col = new_population[:, d]
        col[:] = np.clip(col, xlb[d], xub[d])
    
    return new_population

