import numpy as np

def next_generation(pops, W, C, V, POP_SIZE, N_P):
    rng = np.random.default_rng()
    individuals = pops['individuals']
    rankings = pops['rankings']
    N_O = V.shape[1]
    
    # Vectorized profit computation
    weighted_profit = V @ (np.logspace(-2, 0, N_O)/np.logspace(-2, 0, N_O).sum())
    profit_ratios = weighted_profit / (W + 1e-10)
    
    # Adaptive elite preservation with dynamic sizing
    elite_size = min(max(4, POP_SIZE//10), 20)
    elite_mask = rankings <= np.percentile(rankings, 100*elite_size/POP_SIZE)
    elites = individuals[elite_mask].copy()
    
    def tournament_selection(k=4):
        candidates = rng.integers(0, POP_SIZE, (POP_SIZE, k))
        return individuals[candidates[np.arange(POP_SIZE), np.argmin(rankings[candidates], axis=1)]]
    
    def repair_individual(ind):
        selected = ind.astype(bool)
        total_weight = W[selected].sum()
        
        # Vectorized repair operations
        if total_weight > C:
            candidates = np.where(selected)[0]
            remove_seq = np.argsort(profit_ratios[candidates])
            cum_weight = np.cumsum(W[candidates[remove_seq]])
            ind[candidates[remove_seq[cum_weight > (total_weight - C)]]] = 0
            
        remaining_cap = C - W[ind.astype(bool)].sum()
        if remaining_cap > 0:
            candidates = np.where(~ind & (W <= remaining_cap))[0]
            if candidates.size:
                add_seq = np.argsort(-profit_ratios[candidates])
                ind[candidates[add_seq[:np.searchsorted(np.cumsum(W[candidates[add_seq]]), remaining_cap)]]] = 1
        return ind

    def adaptive_mutation(parent, rank):
        rate = np.clip(0.5/N_P * np.exp(-rank/POP_SIZE), 1e-3, 0.15)
        mutations = rng.random(N_P) < rate
        return repair_individual(parent ^ mutations)

    def dynamic_sbx(p1, p2):
        active_genes = np.mean(p1 != p2)
        eta = 5 + 15 * (1 - active_genes)
        beta = np.where(rng.random(N_P) <= 0.5, 
                       (2*rng.random(N_P))**(1/(eta+1)), 
                       (1/(2*(1-rng.random(N_P))))**(1/(eta+1)))
        mask = rng.random(N_P) < 0.5
        c1 = np.where(mask, p1, p2) * (beta > 0)
        c2 = np.where(mask, p2, p1) * (beta > 0)
        return repair_individual(c1), repair_individual(c2)

    # Generate offspring
    parents = tournament_selection()
    offspring = np.empty_like(individuals)
    
    # Crossover phase (vectorized)
    for i in range(0, POP_SIZE - POP_SIZE%2, 2):
        offspring[i], offspring[i+1] = dynamic_sbx(parents[i], parents[i+1])
    
    # Mutation phase
    for i in range(POP_SIZE - POP_SIZE%2, POP_SIZE):
        offspring[i] = adaptive_mutation(parents[i], rankings[i])
    
    # Elite preservation
    replace_count = min(elite_size, POP_SIZE)
    worst_indices = np.argpartition(rankings, -replace_count)[-replace_count:]
    offspring[worst_indices] = elites[rng.integers(0, elite_size, replace_count)]
    
    return offspring.astype(np.int32)