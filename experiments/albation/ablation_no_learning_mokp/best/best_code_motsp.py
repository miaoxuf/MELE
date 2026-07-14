import numpy as np
from collections import defaultdict
from functools import lru_cache

def next_generation(pop, dist_mats, rng):
    """Optimized MOTSP with vectorized operations and adaptive mechanisms."""
    from motsp import evaluate_population
    
    # Precompute and cache normalized matrices
    norm_mats = np.array([(d - d.min()) / (d.max() - d.min() + 1e-6) for d in dist_mats])
    combined_dist = np.mean(norm_mats, axis=0)
    
    @lru_cache(maxsize=None)
    def fast_pareto_rank(costs):
        costs_arr = np.array(costs)
        mask = np.all(costs_arr <= costs_arr[:, None], axis=2)
        dominated = mask & (costs_arr < costs_arr[:, None]).any(axis=2)
        return np.sum(dominated, axis=1)
    
    def crowding_distance(costs, front):
        if len(front) <= 2: return np.ones(len(front))
        costs = costs[front]
        norm_costs = (costs - costs.min(0)) / (costs.max(0) - costs.min(0) + 1e-6)
        dists = np.zeros(len(front))
        for m in range(costs.shape[1]):
            order = np.argsort(norm_costs[:, m])
            dists[order] += np.concatenate(([np.inf], 
                                           norm_costs[order[2:], m] - norm_costs[order[:-2], m],
                                           [np.inf]))
        return dists
    
    def tournament_selection(population, costs, ranks, size=4):
        candidates = rng.integers(0, len(population), size)
        best = candidates[np.argmin(ranks[candidates])]
        candidates = np.delete(candidates, np.argmin(ranks[candidates]))
        second = candidates[np.argmin(ranks[candidates])]
        return population[best], population[second]
    
    def erx_crossover(p1, p2):
        edges = defaultdict(set)
        for tour in [p1, p2]:
            for i, city in enumerate(tour):
                edges[city].update({tour[i-1], tour[(i+1)%len(tour)]})
        
        child = [rng.choice(p1)]
        remaining = set(p1) - {child[0]}
        while remaining:
            last = child[-1]
            candidates = edges[last] & remaining or remaining
            next_city = min(candidates, key=lambda x: combined_dist[last, x])
            child.append(next_city)
            remaining.remove(next_city)
        return np.array(child)
    
    def adaptive_mutation(ind, rank_percentile):
        prob = 0.05 + 0.15 * rank_percentile
        if rng.random() < prob:
            i, j = sorted(rng.integers(0, len(ind), 2))
            return np.concatenate([ind[:i], ind[i:j][::-1], ind[j:]])
        return ind
    
    def path_relinking(elite1, elite2):
        diff = np.where(elite1 != elite2)[0]
        steps = min(5, len(diff))
        if not steps: return [elite1]
        idx = rng.choice(diff, steps, replace=False)
        path = [elite1.copy()]
        current = elite1.copy()
        for i in idx:
            current[i], current[(i+1)%len(current)] = current[(i+1)%len(current)], current[i]
            path.append(current.copy())
        return path
    
    # Main execution
    pop_array = np.array(pop)
    costs = tuple(map(tuple, evaluate_population(pop, dist_mats)))
    ranks = fast_pareto_rank(costs)
    max_rank = np.max(ranks) if len(pop) > 0 else 0
    rank_percentiles = ranks / (max_rank + 1e-6)
    
    # Adaptive elite archive
    elite_mask = ranks == 0
    elites = pop_array[elite_mask]
    elite_target = min(len(pop)//4, 20)
    if len(elites) > elite_target:
        crowd = crowding_distance(np.array(costs)[elite_mask], np.arange(np.sum(elite_mask)))
        elites = elites[np.argsort(-crowd)[:elite_target]]
    
    new_pop = list(elites)
    
    # Enhanced path relinking
    if len(elites) >= 2:
        for _ in range(min(len(elites)//2, 5)):
            e1, e2 = elites[rng.choice(len(elites), 2, replace=False)]
            new_pop.extend(path_relinking(e1, e2)[:2])
    
    # Optimized reproduction
    while len(new_pop) < len(pop):
        p1, p2 = tournament_selection(pop_array, costs, ranks)
        child = erx_crossover(p1, p2)
        p_rank = max(rank_percentiles[np.where((pop_array == p1).all(1))[0][0]],
                    rank_percentiles[np.where((pop_array == p2).all(1))[0][0]])
        new_pop.append(adaptive_mutation(child, p_rank))
    
    return new_pop[:len(pop)]