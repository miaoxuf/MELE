import numpy as np

def next_generation(pops, W, C, V, POP_SIZE, N_P):
    rng = np.random.default_rng()
    
    # Load individuals, ensure shape/dtype
    if isinstance(pops, dict):
        individuals = pops.get('individuals', np.zeros((POP_SIZE, N_P), dtype=np.int32))
    else:
        individuals = pops
    individuals = np.asarray(individuals, dtype=np.int32)
    if individuals.shape[0] < POP_SIZE:
        pad = rng.integers(0, 2, size=(POP_SIZE - individuals.shape[0], N_P), dtype=np.int32)
        individuals = np.vstack([individuals, pad])
    individuals = individuals[:POP_SIZE]

    # Compute objectives and weights
    def evaluate(pop):
        weights = pop @ W
        objs = pop @ V
        return objs, weights

    # Fast non‑dominated sort with O(M N log N) via sorting
    def non_dominated_sort(pop):
        objs, _ = evaluate(pop)
        N = pop.shape[0]
        ranks = np.zeros(N, dtype=int)
        # Sort descending by first objective, then compare cumulatively
        order = np.argsort(-objs[:, 0])
        for m in range(1, V.shape[1]):
            # Update ranks for objective m
            sort_m = np.argsort(-objs[:, m])
            # Pareto rank as the count of objectives where a solution is not the best
            ranks[sort_m] += np.arange(N)
        # Final rank: lower is better (non‑dominated)
        ranks = ranks // V.shape[1] + 1
        return ranks

    # Greedy repair: ensure capacity constraint
    def repair(ind):
        total = ind @ W
        if total > C:
            selected = np.where(ind == 1)[0]
            ratios = np.mean(V[selected], axis=1) / (W[selected] + 1e-10)
            order = np.argsort(ratios)  # worst first
            for idx in order:
                item = selected[idx]
                ind[item] = 0
                total -= W[item]
                if total <= C:
                    break
        # Greedy improvement
        unselected = np.where(ind == 0)[0]
        if len(unselected) > 0:
            cap_left = C - total
            ratios = np.mean(V[unselected], axis=1) / (W[unselected] + 1e-10)
            add_order = np.argsort(-ratios)  # best first
            for idx in add_order:
                item = unselected[idx]
                if W[item] <= cap_left:
                    ind[item] = 1
                    cap_left -= W[item]
        return ind

    # Binary tournament selection using ranks
    ranks = non_dominated_sort(individuals)
    def select_parent():
        i, j = rng.integers(0, POP_SIZE, size=2)
        return individuals[i] if ranks[i] < ranks[j] else individuals[j]
    
    # Crossover: uniform on differing bits
    def crossover(p1, p2, pc=0.85):
        if rng.random() >= pc:
            return p1.copy(), p2.copy()
        diff = p1 != p2
        if not diff.any():
            return p1.copy(), p2.copy()
        c1, c2 = p1.copy(), p2.copy()
        cross = rng.random(N_P) < 0.5
        swap = diff & cross
        if swap.any():
            c1[swap], c2[swap] = p2[swap], p1[swap]
        return c1, c2
    
    # Mutation with adaptive rate based on rank
    def mutate(ind, rk):
        pm = 0.005 + (rk - 1) / (POP_SIZE - 1) * 0.045
        flip = rng.random(N_P) < pm
        if flip.any():
            child = ind.copy()
            child[flip] = 1 - child[flip]
            return child
        return ind.copy()
    
    # Create offspring
    offspring = []
    for i in range(0, POP_SIZE, 2):
        p1 = select_parent()
        p2 = select_parent()
        c1, c2 = crossover(p1, p2)
        r1, r2 = ranks[i % POP_SIZE], ranks[(i+1) % POP_SIZE]
        c1 = mutate(c1, r1)
        c2 = mutate(c2, r2)
        c1 = repair(c1)
        c2 = repair(c2)
        offspring.extend([c1, c2])
    offspring = np.array(offspring[:POP_SIZE], dtype=np.int32)
    
    # Environmental selection: combine and take best by dominance
    combined = np.vstack([individuals, offspring])
    combined_objs, combined_weights = evaluate(combined)
    feasible = combined_weights <= C
    feasible_pop = combined[feasible]
    if len(feasible_pop) >= POP_SIZE:
        # Non‑dominated sort on feasible ones only
        feasible_ranks = non_dominated_sort(feasible_pop)
        best = np.argsort(feasible_ranks)[:POP_SIZE]
        return feasible_pop[best]
    else:
        # Fill with feasible solutions plus best infeasible ones
        infeasible = combined[~feasible]
        needed = POP_SIZE - len(feasible_pop)
        if len(infeasible) > needed:
            penalties = combined_weights[~feasible] - C
            best_inf = np.argsort(penalties)[:needed]
            infeasible = infeasible[best_inf]
        new_pop = np.vstack([feasible_pop, infeasible[:needed]])
        # If still short, pad with random feasible/individuals
        if len(new_pop) < POP_SIZE:
            extra = POP_SIZE - len(new_pop)
            fill = rng.integers(0, 2, size=(extra, N_P), dtype=np.int32)
            for i in range(extra):
                fill[i] = repair(fill[i])
            new_pop = np.vstack([new_pop, fill])
        return new_pop[:POP_SIZE].astype(np.int32)