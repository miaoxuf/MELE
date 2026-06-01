import numpy as np

def next_generation(pops: dict, W: np.ndarray, C: int, V: np.ndarray, POP_SIZE: int, N_P: int) -> np.ndarray:
    """
    Advanced evolutionary operator with multi-objective guided selection, 
    adaptive crossover and mutation, and intelligent repair/enhancement strategies.
    """
    individuals = pops['individuals']
    rankings = pops['rankings']
    
    # Helper: Calculate weight and profit
    def weight_of(ind):
        return np.dot(ind, W)
    
    def profits_of(ind):
        return np.dot(ind, V)
    
    # Multi-objective item utility score
    def compute_item_utility():
        # Normalize objectives
        norm_profits = V / (np.max(V, axis=0) + 1e-10)
        # Weighted sum across objectives
        weighted_sum = np.sum(norm_profits, axis=1)
        # Combine with weight efficiency
        return weighted_sum / (W + 1e-10)
    
    # Fast repair with multi-objective awareness
    def repair_multi_objective(ind):
        total_weight = weight_of(ind)
        if total_weight <= C:
            return ind
        
        utility = compute_item_utility()
        selected = np.where(ind == 1)[0]
        if len(selected) == 0:
            return ind
        
        # Remove items with lowest utility-to-weight ratio
        removal_priority = W[selected] / (utility[selected] + 1e-10)
        sorted_selected = selected[np.argsort(removal_priority)]
        
        repaired = ind.copy()
        for idx in sorted_selected:
            repaired[idx] = 0
            total_weight -= W[idx]
            if total_weight <= C:
                break
        return repaired
    
    # Smart enhancement using utility-guided addition
    def enhance_multi_objective(ind):
        total_weight = weight_of(ind)
        remaining = C - total_weight
        if remaining <= 0:
            return ind
        
        utility = compute_item_utility()
        unselected = np.where(ind == 0)[0]
        if len(unselected) == 0:
            return ind
        
        # Sort by utility descending
        sorted_unselected = unselected[np.argsort(-utility[unselected])]
        enhanced = ind.copy()
        
        for idx in sorted_unselected:
            if W[idx] <= remaining:
                enhanced[idx] = 1
                remaining -= W[idx]
        return enhanced
    
    # Local search with swap operations
    def local_search(ind):
        improved = ind.copy()
        current_weight = weight_of(improved)
        utility = compute_item_utility()
        
        selected = np.where(improved == 1)[0]
        unselected = np.where(improved == 0)[0]
        
        if len(selected) == 0 or len(unselected) == 0:
            return improved
        
        # Sort selected by utility ascending (worst)
        sorted_selected = selected[np.argsort(utility[selected])]
        # Sort unselected by utility descending (best)
        sorted_unselected = unselected[np.argsort(-utility[unselected])]
        
        # Try swaps
        for worst_idx in sorted_selected[:min(5, len(sorted_selected))]:
            worst_util = utility[worst_idx]
            worst_weight = W[worst_idx]
            
            for best_idx in sorted_unselected[:min(5, len(sorted_unselected))]:
                best_util = utility[best_idx]
                best_weight = W[best_idx]
                
                if best_util > worst_util and current_weight - worst_weight + best_weight <= C:
                    improved[worst_idx] = 0
                    improved[best_idx] = 1
                    current_weight = current_weight - worst_weight + best_weight
                    break
        return improved
    
    # **Subsection Selection**: Advanced tournament with diversity preservation
    parent_pairs = []
    utility_scores = compute_item_utility()
    
    for _ in range(POP_SIZE // 2):
        # First parent: tournament based on ranking and crowding
        tournament_size = min(7, POP_SIZE)
        candidates1 = np.random.choice(POP_SIZE, size=tournament_size, replace=False)
        
        # Find best ranking candidates
        best_rank = np.min(rankings[candidates1])
        best_cands = candidates1[rankings[candidates1] == best_rank]
        
        if len(best_cands) > 1:
            # Among best ranked, select based on diversity (utility distance)
            cand_utilities = [np.sum(individuals[c] * utility_scores) for c in best_cands]
            # Choose one with median utility to maintain diversity
            median_idx = np.argsort(cand_utilities)[len(cand_utilities)//2]
            winner1_idx = best_cands[median_idx]
        else:
            winner1_idx = best_cands[0]
        
        # Second parent: ensure diversity from first parent
        remaining = np.setdiff1d(np.arange(POP_SIZE), [winner1_idx])
        if len(remaining) < tournament_size:
            candidates2 = remaining
        else:
            candidates2 = np.random.choice(remaining, size=tournament_size, replace=False)
        
        # Select second parent with different characteristics
        parent1_util = np.sum(individuals[winner1_idx] * utility_scores)
        cand_utils = [np.sum(individuals[c] * utility_scores) for c in candidates2]
        # Choose candidate with most different utility
        diff_utils = np.abs(np.array(cand_utils) - parent1_util)
        winner2_idx = candidates2[np.argmax(diff_utils)]
        
        parent_pairs.append((individuals[winner1_idx], individuals[winner2_idx]))
    
    # **Subsection Crossover**: Adaptive multi-objective guided crossover
    new_pop = np.zeros((POP_SIZE, N_P), dtype=np.int32)
    item_utility = compute_item_utility()
    norm_utility = (item_utility - np.min(item_utility)) / (np.max(item_utility) - np.min(item_utility) + 1e-10)
    
    for i, (p1, p2) in enumerate(parent_pairs):
        p1_weight = weight_of(p1)
        p2_weight = weight_of(p2)
        p1_profit = profits_of(p1)
        p2_profit = profits_of(p2)
        
        # Determine which parent is better (Pareto comparison)
        p1_dominates = np.all(p1_profit >= p2_profit) and np.any(p1_profit > p2_profit)
        p2_dominates = np.all(p2_profit >= p1_profit) and np.any(p2_profit > p1_profit)
        
        o1 = np.zeros(N_P, dtype=np.int32)
        o2 = np.zeros(N_P, dtype=np.int32)
        
        for j in range(N_P):
            # Adaptive crossover probability based on item importance
            if norm_utility[j] > 0.8:  # High importance
                cross_prob = 0.9
            elif norm_utility[j] < 0.2:  # Low importance
                cross_prob = 0.5
            else:
                cross_prob = 0.7
            
            if np.random.rand() < cross_prob:
                # Smart inheritance
                if p1[j] == p2[j]:
                    o1[j] = p1[j]
                    o2[j] = p2[j]
                else:
                    if norm_utility[j] > 0.7:
                        # High utility items: prefer inclusion
                        o1[j] = 1
                        o2[j] = 1
                    elif norm_utility[j] < 0.3:
                        # Low utility items: prefer exclusion
                        o1[j] = 0
                        o2[j] = 0
                    else:
                        # Moderate: inherit from better parent if one dominates
                        if p1_dominates:
                            o1[j] = p1[j]
                            o2[j] = p1[j]
                        elif p2_dominates:
                            o1[j] = p2[j]
                            o2[j] = p2[j]
                        else:
                            o1[j] = p1[j] if np.random.rand() < 0.5 else p2[j]
                            o2[j] = p2[j] if np.random.rand() < 0.5 else p1[j]
            else:
                # Random inheritance with bias
                if p1_dominates:
                    o1[j] = p1[j]
                    o2[j] = p1[j]
                elif p2_dominates:
                    o1[j] = p2[j]
                    o2[j] = p2[j]
                else:
                    o1[j] = p1[j] if np.random.rand() < 0.5 else p2[j]
                    o2[j] = p2[j] if np.random.rand() < 0.5 else p1[j]
        
        # Apply repair and enhancement
        o1 = repair_multi_objective(o1)
        o1 = enhance_multi_objective(o1)
        o1 = local_search(o1)
        
        o2 = repair_multi_objective(o2)
        o2 = enhance_multi_objective(o2)
        o2 = local_search(o2)
        
        new_pop[2*i] = o1
        if 2*i + 1 < POP_SIZE:
            new_pop[2*i + 1] = o2
    
    # **Subsection Mutation**: Adaptive mutation with capacity awareness
    for i in range(POP_SIZE):
        ind = new_pop[i].copy()
        current_weight = weight_of(ind)
        capacity_ratio = current_weight / C
        
        # Adaptive mutation rate
        if capacity_ratio > 0.95:
            mutation_rate = 0.25
        elif capacity_ratio < 0.3:
            mutation_rate = 0.35
        else:
            mutation_rate = 0.15
        
        # Apply mutation based on utility
        for j in range(N_P):
            if np.random.rand() < mutation_rate:
                if ind[j] == 1:
                    # Consider removing if utility is low or capacity is tight
                    if norm_utility[j] < 0.4 or capacity_ratio > 0.85:
                        ind[j] = 0
                else:
                    # Consider adding if utility is high and fits
                    if norm_utility[j] > 0.6 and W[j] <= C - current_weight + (ind[j] * W[j]):
                        ind[j] = 1
        
        # Post-mutation improvement
        ind = repair_multi_objective(ind)
        ind = enhance_multi_objective(ind)
        ind = local_search(ind)
        
        new_pop[i] = ind
    
    # **Subsection Checking**: Final validation and refinement
    for i in range(POP_SIZE):
        # Ensure binary values
        new_pop[i] = np.clip(new_pop[i], 0, 1).astype(np.int32)
        
        # Ensure weight constraint
        if weight_of(new_pop[i]) > C:
            new_pop[i] = repair_multi_objective(new_pop[i])
        
        # Final enhancement with high probability
        if np.random.rand() < 0.85:
            new_pop[i] = enhance_multi_objective(new_pop[i])
            new_pop[i] = local_search(new_pop[i])
    
    return new_pop