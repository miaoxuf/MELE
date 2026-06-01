import logging
from typing import List, Dict
from .base import BaseClient

logger = logging.getLogger(__name__)

class MockClient(BaseClient):
    def __init__(self, model: str, temperature: float = 1.0) -> None:
        super().__init__(model, temperature)
        
    def _chat_completion_api(self, messages: List[Dict], temperature: float, n: int = 1):
        import random
        
        variations = [
            """
import numpy as np

def next_generation(pop, dist_mats, rng):
    pop_size = len(pop)
    n_objectives = dist_mats.shape[0]
    
    # Evaluate population
    costs = np.zeros((pop_size, n_objectives))
    for idx, tour in enumerate(pop):
        for obj in range(n_objectives):
            prev_cities = np.roll(tour, 1)
            costs[idx, obj] = dist_mats[obj, tour, prev_cities].sum()
    
    # Elite preservation (25%)
    new_pop = []
    elite_count = max(1, pop_size // 4)
    
    # Fast non-dominated sorting
    remaining = list(range(pop_size))
    while remaining and len(new_pop) < elite_count:
        current_front = []
        for i in remaining:
            is_dominated = False
            for j in remaining:
                if i != j and np.all(costs[j] <= costs[i]) and np.any(costs[j] < costs[i]):
                    is_dominated = True
                    break
            if not is_dominated:
                current_front.append(i)
        
        new_pop.extend([pop[i].copy() for i in current_front[:elite_count - len(new_pop)]])
        remaining = [i for i in remaining if i not in current_front]
    
    # Generate offspring with OX crossover and 2-opt mutation
    while len(new_pop) < pop_size:
        # Tournament selection
        tournament_size = 2
        candidates1 = rng.choice(pop_size, min(tournament_size, pop_size), replace=False)
        candidates2 = rng.choice(pop_size, min(tournament_size, pop_size), replace=False)
        p1_idx = candidates1[np.argmin([costs[i].sum() for i in candidates1])]
        p2_idx = candidates2[np.argmin([costs[i].sum() for i in candidates2])]
        
        # Order crossover
        p1, p2 = pop[p1_idx], pop[p2_idx]
        n = len(p1)
        start, end = sorted(rng.choice(n, 2, replace=False))
        child = np.full(n, -1, dtype=int)
        child[start:end] = p1[start:end]
        
        remaining = [x for x in p2 if x not in child[start:end]]
        idx = 0
        for i in range(n):
            if child[i] == -1:
                child[i] = remaining[idx]
                idx += 1
        
        # 2-opt mutation
        if rng.random() < 0.3:
            i, j = sorted(rng.choice(n, 2, replace=False))
            child[i:j+1] = child[i:j+1][::-1]
        
        new_pop.append(child)
    
    return new_pop[:pop_size]
""",
            
            """
import numpy as np

def next_generation(pop, dist_mats, rng):
    pop_size = len(pop)
    n_objectives = dist_mats.shape[0]
    
    # Evaluate population
    costs = np.zeros((pop_size, n_objectives))
    for idx, tour in enumerate(pop):
        for obj in range(n_objectives):
            prev_cities = np.roll(tour, 1)
            costs[idx, obj] = dist_mats[obj, tour, prev_cities].sum()
    
    # Elite preservation (30%)
    new_pop = []
    elite_count = max(1, int(pop_size * 0.3))
    
    # Simple non-dominated sorting
    all_indices = list(range(pop_size))
    non_dominated = []
    for i in all_indices:
        is_dominated = False
        for j in all_indices:
            if i != j and np.all(costs[j] <= costs[i]) and np.any(costs[j] < costs[i]):
                is_dominated = True
                break
        if not is_dominated:
            non_dominated.append(i)
    
    # Add non-dominated solutions first
    new_pop.extend([pop[i].copy() for i in non_dominated[:elite_count]])
    
    # Fill remaining with random selection from best half
    if len(new_pop) < elite_count:
        sorted_indices = sorted(range(pop_size), key=lambda x: costs[x].sum())
        best_half = sorted_indices[:pop_size//2]
        while len(new_pop) < elite_count:
            idx = rng.choice(best_half)
            new_pop.append(pop[idx].copy())
    
    # Generate offspring with PMX crossover and swap mutation
    while len(new_pop) < pop_size:
        # Roulette wheel selection (inverse fitness)
        fitness = 1.0 / (1.0 + costs.sum(axis=1))
        probs = fitness / fitness.sum()
        parents = rng.choice(pop_size, size=2, p=probs, replace=False)
        p1, p2 = pop[parents[0]], pop[parents[1]]
        
        # Partial-mapped crossover (PMX)
        n = len(p1)
        start, end = sorted(rng.choice(n, 2, replace=False))
        child = p1.copy()
        
        # Create mapping
        mapping = {}
        for i in range(start, end):
            if p2[i] != p1[i]:
                mapping[p1[i]] = p2[i]
                mapping[p2[i]] = p1[i]
        
        # Apply mapping outside crossover segment
        for i in range(n):
            if i < start or i >= end:
                while child[i] in mapping:
                    child[i] = mapping[child[i]]
        
        # Swap mutation with higher probability
        if rng.random() < 0.4:
            i, j = rng.choice(n, 2, replace=False)
            child[i], child[j] = child[j], child[i]
        
        new_pop.append(child)
    
    return new_pop[:pop_size]
""",

            """
import numpy as np

def next_generation(pop, dist_mats, rng):
    pop_size = len(pop)
    n_objectives = dist_mats.shape[0]
    
    # Evaluate population
    costs = np.zeros((pop_size, n_objectives))
    for idx, tour in enumerate(pop):
        for obj in range(n_objectives):
            prev_cities = np.roll(tour, 1)
            costs[idx, obj] = dist_mats[obj, tour, prev_cities].sum()
    
    # Smaller elite preservation (20%) for more exploration
    new_pop = []
    elite_count = max(1, pop_size // 5)
    
    # Select elites based on different objectives
    for obj in range(min(n_objectives, elite_count)):
        best_idx = np.argmin(costs[:, obj])
        if pop[best_idx].tolist() not in [ind.tolist() for ind in new_pop]:
            new_pop.append(pop[best_idx].copy())
    
    # Fill remaining elites with non-dominated solutions
    while len(new_pop) < elite_count:
        remaining = [i for i in range(pop_size) if pop[i].tolist() not in [ind.tolist() for ind in new_pop]]
        if not remaining:
            break
        
        # Find non-dominated among remaining
        best_remaining = []
        for i in remaining:
            is_dominated = False
            for j in remaining:
                if i != j and np.all(costs[j] <= costs[i]) and np.any(costs[j] < costs[i]):
                    is_dominated = True
                    break
            if not is_dominated:
                best_remaining.append(i)
        
        if best_remaining:
            new_pop.append(pop[rng.choice(best_remaining)].copy())
        else:
            new_pop.append(pop[rng.choice(remaining)].copy())
    
    # Generate offspring with diverse crossover and aggressive mutation
    while len(new_pop) < pop_size:
        # Tournament selection with size 3
        candidates1 = rng.choice(pop_size, min(3, pop_size), replace=False)
        candidates2 = rng.choice(pop_size, min(3, pop_size), replace=False)
        p1_idx = candidates1[rng.choice(len(candidates1))]  # Random from tournament
        p2_idx = candidates2[rng.choice(len(candidates2))]
        
        p1, p2 = pop[p1_idx], pop[p2_idx]
        n = len(p1)
        
        # Cycle crossover
        child = np.full(n, -1, dtype=int)
        visited = np.zeros(n, dtype=bool)
        
        start = 0
        use_p1 = True
        while not visited[start]:
            cycle_start = start
            current = start
            
            while True:
                if use_p1:
                    child[current] = p1[current]
                else:
                    child[current] = p2[current]
                visited[current] = True
                
                # Find next position
                next_val = p2[current] if use_p1 else p1[current]
                next_pos = np.where(p1 == next_val)[0][0] if use_p1 else np.where(p2 == next_val)[0][0]
                
                if next_pos == cycle_start:
                    break
                current = next_pos
            
            # Switch parent for next cycle
            use_p1 = not use_p1
            
            # Find next unvisited position
            unvisited = np.where(~visited)[0]
            if len(unvisited) > 0:
                start = unvisited[0]
            else:
                break
        
        # Scramble mutation (more aggressive)
        if rng.random() < 0.5:
            segment_len = max(2, n // 4)
            start_pos = rng.choice(n - segment_len + 1)
            segment = child[start_pos:start_pos + segment_len].copy()
            rng.shuffle(segment)
            child[start_pos:start_pos + segment_len] = segment
        
        new_pop.append(child)
    
    return new_pop[:pop_size]
"""
        ]
        
        selected_code = random.choice(variations)
        
        is_mokp = any('MOKP' in str(msg) or 'knapsack' in str(msg).lower() or 'binary' in str(msg).lower() for msg in messages)
        
        if is_mokp:
            mokp_code = """
import numpy as np

def next_generation(individuals, rankings, W, C, V, rng):
    individuals = np.asarray(individuals, dtype=int)
    rankings = np.asarray(rankings, dtype=int)
    W = np.asarray(W, dtype=float)
    V = np.asarray(V, dtype=float)
    
    P, n = individuals.shape
    
    # value density used by the repair strategy
    dens = V.sum(axis=0) / (W + 1e-12)

    def repair(x):
        x = x.copy().astype(np.int8)
        cur = float(np.dot(W, x))
        
        if cur > C + 1e-9:
            selected = np.where(x == 1)[0]
            if len(selected) > 0:
                selected_dens = dens[selected]
                removal_order = selected[np.argsort(selected_dens)]
                
                for j in removal_order:
                    x[j] = 0
                    cur -= W[j]
                    if cur <= C + 1e-9:
                        break
        
        return x

    def tournament():
        i = int(rng.integers(0, P))
        j = int(rng.integers(0, P))
        return individuals[i] if rankings[i] <= rankings[j] else individuals[j]

    offspring = []

    for _ in range(P):
        child = tournament().copy()
        
        # light mutation
        flip_mask = rng.random(n) < 0.05
        child = np.logical_xor(child, flip_mask).astype(np.int8)
        
        child = repair(child)
        offspring.append(child)

    return np.array(offspring, dtype=np.int8)
"""
            
            mock_response = f"""
{{
"Analysis: This is a multi-objective knapsack problem requiring binary vector optimization with capacity constraints."
}}

<next_generation>
{mokp_code.strip()}
</next_generation>
"""
        else:
            mock_response = f"""
{{
"Analysis: Implementing diverse multi-objective TSP optimization with various crossover and mutation strategies."
}}

<next_generation>
{selected_code.strip()}
</next_generation>
"""
        
        class MockChoice:
            def __init__(self, content):
                self.message = MockMessage(content)
                
        class MockMessage:
            def __init__(self, content):
                self.content = content
        
        return [MockChoice(mock_response) for _ in range(n)]
