import numpy as np

def next_generation(pop, dist_mats, rng):
    """Enhanced MOTSP algorithm with adaptive local search and memory-based recombination"""
    from motsp import evaluate_population, nondominated_mask, pareto_ranks

    def environmental_selection(population, costs, target_size):
        """SPEA2-inspired selection with adaptive archive sizing"""
        dominance_counts = np.zeros(len(population))
        strength = np.zeros(len(population))
        
        # Calculate strength values
        for i in range(len(population)):
            mask = np.all(costs[i] <= costs, axis=1) & np.any(costs[i] < costs, axis=1)
            strength[i] = np.sum(mask)
        
        # Calculate raw fitness
        raw_fitness = np.zeros(len(population))
        for i in range(len(population)):
            dominated_by = np.where(np.all(costs <= costs[i], axis=1) & np.any(costs < costs[i], axis=1))[0]
            raw_fitness[i] = np.sum(strength[dominated_by])
        
        # Density estimation
        k = int(np.sqrt(len(population)))
        distances = np.sort(np.linalg.norm(costs[:, None] - costs, axis=2), axis=1)
        density = 1 / (distances[:, k] + 2)
        
        # Combined fitness
        fitness = raw_fitness + density
        
        # Selection
        selected = np.argsort(fitness)[:target_size]
        return [population[i].copy() for i in selected]

    def recombination(parent1, parent2, rng):
        """Dynamic operator selection based on solution similarity"""
        # Calculate similarity
        common_edges = sum(1 for i in range(len(parent1)-1) 
                          if (parent1[i], parent1[i+1]) in zip(parent2, parent2[1:]))
        similarity = common_edges / len(parent1)
        
        # Choose operator adaptively
        if similarity > 0.7 or rng.random() < 0.5:
            # Edge recombination
            child = np.full(len(parent1), -1)
            edge_map = {city: set() for city in parent1}
            for p in [parent1, parent2]:
                for i in range(len(p)):
                    edge_map[p[i]].add(p[i-1])
                    edge_map[p[i]].add(p[(i+1)%len(p)])
            
            current = rng.choice(parent1)
            child[0] = current
            for i in range(1, len(parent1)):
                neighbors = [n for n in edge_map[current] if n not in child]
                if not neighbors:
                    remaining = [c for c in parent1 if c not in child]
                    current = rng.choice(remaining)
                else:
                    current = min(neighbors, key=lambda x: len(edge_map[x]))
                child[i] = current
            return child
        else:
            # Sequential constructive crossover
            start = rng.integers(0, len(parent1))
            child = parent1.copy()
            remaining = [city for city in parent2 if city not in parent1[:start+1]]
            child[start+1:] = remaining
            return child

    def local_search(solution, rng):
        """Adaptive 2-opt with probabilistic acceptance"""
        improved = solution.copy()
        for _ in range(int(len(solution)*0.3)):
            i, j = rng.integers(0, len(solution), size=2)
            if i > j:
                i, j = j, i
            candidate = solution.copy()
            candidate[i:j+1] = candidate[i:j+1][::-1]
            if rng.random() < 0.7:
                improved = candidate
        return improved

    # Main algorithm flow
    costs = evaluate_population(pop, dist_mats)
    
    # Create offspring population
    offspring = []
    for _ in range(len(pop)):
        if rng.random() < 0.85:
            p1, p2 = rng.choice(len(pop), 2, replace=False)
            child = recombination(pop[p1], pop[p2], rng)
        else:
            child = pop[rng.integers(0, len(pop))].copy()
        
        if rng.random() < 0.6:
            child = local_search(child, rng)
        offspring.append(child)
    
    # Environmental selection
    combined_pop = pop + offspring
    combined_costs = evaluate_population(combined_pop, dist_mats)
    return environmental_selection(combined_pop, combined_costs, len(pop))