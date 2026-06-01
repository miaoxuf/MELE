import numpy
import numpy as np

def next_generation(pops: {}, search_trajectory: {}, xlb: numpy.ndarray, xub: numpy.ndarray, POP_SIZE: int, N_P: int, current_gen: int, max_gen: int):
    """
    Advanced evolutionary operator integrating adaptive differential evolution,
    simulated binary crossover, polynomial mutation, and trajectory exploitation.
    """
    import numpy as np
    
    def adaptive_parent_selection(pops, search_trajectory):
        """Select parents adaptively from current population and search trajectory."""
        # Identify elite individuals (rank 0)
        elite_mask = pops['rankings'] == 0
        elites = pops['individuals'][elite_mask]
        if len(elites) == 0:
            # If no rank 0 individuals, take top 10% as elites
            n_top = min(10, POP_SIZE // 3)
            elites = pops['individuals'][:n_top]
        
        # Combine current population and search trajectory if available
        if search_trajectory['individuals'] is not None:
            combined_individuals = np.vstack((pops['individuals'], search_trajectory['individuals']))
            combined_rankings = np.concatenate((pops['rankings'], search_trajectory['rankings']))
        else:
            combined_individuals = pops['individuals']
            combined_rankings = pops['rankings']
        
        selected_parents = np.zeros((POP_SIZE, N_P))
        for i in range(POP_SIZE):
            # Adaptive elite selection probability increases over generations
            elite_prob = 0.6 + 0.3 * (current_gen / max_gen)
            if np.random.rand() < elite_prob and len(elites) > 0:
                # Select from elites
                idx = np.random.randint(0, len(elites))
                selected_parents[i] = elites[idx]
            else:
                # Tournament selection from combined pool
                tournament_size = min(5, len(combined_individuals))
                candidates = np.random.choice(len(combined_individuals), tournament_size, replace=False)
                best_idx = candidates[np.argmin(combined_rankings[candidates])]
                selected_parents[i] = combined_individuals[best_idx]
        return selected_parents
    
    def differential_evolution_crossover(parents, elites):
        """Perform DE/current-to-pbest/1 crossover with adaptive parameters."""
        new_pop = np.zeros((POP_SIZE, N_P))
        # Adaptive scaling factor and crossover rate
        F = 0.4 + 0.3 * (current_gen / max_gen)  # Increases exploration early, exploitation later
        CR = 0.1 + 0.7 * (current_gen / max_gen)  # Increases crossover probability
        
        # Select p-best individuals (top 20%)
        p_best_size = max(2, int(POP_SIZE * 0.2))
        sorted_indices = np.argsort(pops['rankings'])
        p_best_indices = sorted_indices[:p_best_size]
        
        for i in range(POP_SIZE // 2):
            p1 = parents[2 * i]
            p2 = parents[2 * i + 1]
            
            # Choose random indices for differential evolution
            r1 = np.random.choice(p_best_indices)  # p-best individual
            r2, r3 = np.random.choice(POP_SIZE, 2, replace=False)  # random individuals
            
            # DE/current-to-pbest/1 mutation
            mutant1 = p1 + F * (parents[r1] - p1) + F * (parents[r2] - parents[r3])
            mutant2 = p2 + F * (parents[r1] - p2) + F * (parents[r2] - parents[r3])
            
            # Binomial crossover
            cross_mask1 = np.random.rand(N_P) < CR
            cross_mask2 = np.random.rand(N_P) < CR
            # Ensure at least one variable is crossed
            if not np.any(cross_mask1):
                cross_mask1[np.random.randint(0, N_P)] = True
            if not np.any(cross_mask2):
                cross_mask2[np.random.randint(0, N_P)] = True
            
            new_pop[2 * i] = np.where(cross_mask1, mutant1, p1)
            new_pop[2 * i + 1] = np.where(cross_mask2, mutant2, p2)
        return new_pop
    
    def simulated_binary_crossover(parents):
        """Perform SBX crossover with adaptive distribution index."""
        new_pop = np.zeros((POP_SIZE, N_P))
        # Adaptive distribution index
        eta_c = 15 + 15 * (current_gen / max_gen)  # Increases over generations
        crossover_prob = 0.9
        
        for i in range(POP_SIZE // 2):
            p1 = parents[2 * i]
            p2 = parents[2 * i + 1]
            
            if np.random.rand() < crossover_prob:
                # Generate random numbers for all dimensions
                rand_vals = np.random.rand(N_P)
                beta_q = np.zeros(N_P)
                
                # Calculate beta_q for SBX
                mask = rand_vals <= 0.5
                beta_q[mask] = (2 * rand_vals[mask]) ** (1 / (eta_c + 1))
                beta_q[~mask] = (1 / (2 * (1 - rand_vals[~mask]))) ** (1 / (eta_c + 1))
                
                # Compute offspring
                c1 = 0.5 * ((p1 + p2) - beta_q * np.abs(p2 - p1))
                c2 = 0.5 * ((p1 + p2) + beta_q * np.abs(p2 - p1))
                
                # Random dimension selection
                dim_mask = np.random.rand(N_P) < 0.5
                offspring1 = np.where(dim_mask, c1, p1)
                offspring2 = np.where(dim_mask, c2, p2)
            else:
                offspring1 = p1.copy()
                offspring2 = p2.copy()
            
            new_pop[2 * i] = offspring1
            new_pop[2 * i + 1] = offspring2
        return new_pop
    
    def polynomial_mutation(population):
        """Perform polynomial mutation with adaptive probability."""
        mutated_pop = population.copy()
        # Adaptive mutation probability decreases over generations
        mutation_prob = 1.0 / N_P * (1.5 - current_gen / max_gen)
        eta_m = 20
        
        # Generate mutation mask efficiently
        mutation_mask = np.random.rand(POP_SIZE, N_P) < mutation_prob
        
        if np.any(mutation_mask):
            rows, cols = np.where(mutation_mask)
            y = population[rows, cols]
            yl = xlb[cols]
            yu = xub[cols]
            
            delta1 = (y - yl) / (yu - yl)
            delta2 = (yu - y) / (yu - yl)
            
            r = np.random.rand(len(rows))
            delta_q = np.zeros(len(rows))
            
            mask = r < 0.5
            delta_q[mask] = (2 * r[mask] + (1 - 2 * r[mask]) * (1 - delta1[mask]) ** (eta_m + 1)) ** (1 / (eta_m + 1)) - 1
            delta_q[~mask] = 1 - (2 * (1 - r[~mask]) + 2 * (r[~mask] - 0.5) * (1 - delta2[~mask]) ** (eta_m + 1)) ** (1 / (eta_m + 1))
            
            mutated_pop[rows, cols] = y + delta_q * (yu - yl)
        return mutated_pop
    
    def boundary_repair(population):
        """Repair individuals to stay within bounds."""
        repaired_pop = np.clip(population, xlb, xub)
        return repaired_pop
    
    # Main process
    # Step 1: Parent selection
    parents = adaptive_parent_selection(pops, search_trajectory)
    
    # Step 2: Crossover - adaptive strategy selection
    # Early generations: more DE for exploration
    if current_gen < max_gen * 0.4:
        if np.random.rand() < 0.7:
            new_pop = differential_evolution_crossover(parents, [])
        else:
            new_pop = simulated_binary_crossover(parents)
    # Middle generations: balanced mix
    elif current_gen < max_gen * 0.8:
        if np.random.rand() < 0.5:
            new_pop = differential_evolution_crossover(parents, [])
        else:
            new_pop = simulated_binary_crossover(parents)
    # Late generations: more SBX for exploitation
    else:
        if np.random.rand() < 0.3:
            new_pop = differential_evolution_crossover(parents, [])
        else:
            new_pop = simulated_binary_crossover(parents)
    
    # Step 3: Mutation
    new_pop = polynomial_mutation(new_pop)
    
    # Step 4: Boundary repair
    new_pop = boundary_repair(new_pop)
    
    return new_pop