import numpy as np

def next_generation(pops, search_trajectory, xlb, xub, POP_SIZE, N_P, current_gen, max_gen):
    rng = np.random.default_rng(42 + current_gen)
    individuals = pops['individuals']
    rankings = pops['rankings']
    
    # Build diverse archive from history
    hist_inds = search_trajectory.get('individuals', [])
    hist_ranks = search_trajectory.get('rankings', [])
    hist_inds_arr = np.array(hist_inds) if len(hist_inds) > 0 else np.empty((0, N_P))
    hist_ranks_arr = np.array(hist_ranks) if len(hist_ranks) > 0 else np.empty((0,))
    
    arch_candidates = []
    if hist_inds_arr.shape[0] > 0:
        # Non-dominated sorting for historical best
        if hist_inds_arr.shape[0] >= POP_SIZE // 2:
            best_idx = np.argsort(hist_ranks_arr)[:POP_SIZE//2]
            arch_candidates.append(hist_inds_arr[best_idx])
        # Random diverse sampling
        if hist_inds_arr.shape[0] >= POP_SIZE // 4:
            rand_idx = rng.choice(hist_inds_arr.shape[0], size=min(POP_SIZE//4, hist_inds_arr.shape[0]), replace=False)
            arch_candidates.append(hist_inds_arr[rand_idx])
    arch_candidates.append(individuals)
    archive = np.vstack(arch_candidates) if len(arch_candidates) > 1 else individuals
    archive_size = archive.shape[0]
    
    # Adaptive success tracking with exponential smoothing
    if 'success_hist' not in search_trajectory:
        search_trajectory['success_hist'] = []
        search_trajectory['success_rate'] = 0.5
    
    # Improvement ratio from recent generations
    if len(hist_ranks) >= 2 * POP_SIZE:
        prev_rank = hist_ranks[-2*POP_SIZE:-POP_SIZE]
        curr_rank = hist_ranks[-POP_SIZE:]
        improved = np.sum(curr_rank < prev_rank) / POP_SIZE if len(curr_rank) == POP_SIZE else 0.0
    else:
        improved = 0.5
    
    succ_rate = search_trajectory['success_rate'] * 0.85 + improved * 0.15
    search_trajectory['success_rate'] = succ_rate
    search_trajectory['success_hist'].append(succ_rate)
    if len(search_trajectory['success_hist']) > 10:
        search_trajectory['success_hist'] = search_trajectory['success_hist'][-10:]
    success_momentum = np.mean(search_trajectory['success_hist'][-5:]) if len(search_trajectory['success_hist']) >= 5 else succ_rate
    
    progress = current_gen / max(max_gen, 1)
    
    # Adaptive operator weights
    if success_momentum < 0.3:
        weights = np.array([0.75, 0.15, 0.1])   # DE dominant
    elif success_momentum > 0.7:
        weights = np.array([0.15, 0.75, 0.1])   # SBX dominant
    else:
        weights = np.array([0.45, 0.45, 0.1])
    
    if progress > 0.8:
        weights[1] += 0.1   # Increase SBX for refinement
        weights[0] -= 0.05
        weights[2] -= 0.05
        weights = np.maximum(weights, 0.0)
        weights = weights / np.sum(weights)
    cum_weights = np.cumsum(weights)
    
    # Parameter adaptation with momentum
    alpha = 0.7
    if 'prev_F_base' in search_trajectory:
        F_base_target = 0.5 + 0.3 * (1 - progress)
        F_base = search_trajectory['prev_F_base'] * alpha + F_base_target * (1 - alpha)
    else:
        F_base = 0.5 + 0.3 * (1 - progress)
    
    if 'prev_CR_base' in search_trajectory:
        CR_base_target = 0.9 - 0.3 * progress
        CR_base = search_trajectory['prev_CR_base'] * alpha + CR_base_target * (1 - alpha)
    else:
        CR_base = 0.9 - 0.3 * progress
    
    # Refine based on success rate
    if succ_rate < 0.3:
        F_base = np.clip(F_base * 1.25, 0.2, 1.0)
        CR_base = np.clip(CR_base * 0.85, 0.1, 1.0)
    elif succ_rate > 0.7:
        F_base = np.clip(F_base * 0.75, 0.2, 1.0)
        CR_base = np.clip(CR_base * 1.15, 0.1, 1.0)
    
    search_trajectory['prev_F_base'] = F_base
    search_trajectory['prev_CR_base'] = CR_base
    
    # Mutation probability adaptation
    pm_base = (1.5 / N_P) * np.sqrt(1 - progress)
    if succ_rate < 0.2:
        pm_base = np.clip(pm_base * 1.3, 0.01, 0.5)
    
    # Tournament selection
    def tournament_select(size, tournament_size=4):
        selected = []
        for _ in range(size):
            candidates = rng.integers(0, POP_SIZE, size=tournament_size)
            winner = candidates[np.argmin(rankings[candidates])]
            selected.append(winner)
        return np.array(selected, dtype=int)
    
    parent_idx = tournament_select(POP_SIZE, 4)
    
    # DE mutation with archive diversity
    def de_mut(base_idx, pop_arr):
        F_var = np.clip(F_base, 0.2, 1.0)
        F = rng.uniform(np.clip(F_var * 0.7, 0.1, 0.9), np.clip(F_var * 1.3, 0.2, 1.0))
        
        a = rng.integers(0, archive_size)
        pop_candidates = np.setdiff1d(np.arange(POP_SIZE), base_idx, assume_unique=True)
        if len(pop_candidates) >= 2:
            chosen = rng.choice(pop_candidates, size=2, replace=False)
            b, c = chosen[0], chosen[1]
        else:
            b, c = rng.integers(0, POP_SIZE, size=2)
            while b == base_idx:
                b = rng.integers(0, POP_SIZE)
            while c == base_idx or c == b:
                c = rng.integers(0, POP_SIZE)
        
        mutant = pop_arr[b] + F * (pop_arr[c] - archive[a])
        return mutant
    
    # SBX crossover with adaptive eta
    def sbx(p1, p2, eta_base=15):
        adaptive_eta = eta_base + int(15 * (1 - progress) * (1 - success_momentum))
        eta = max(2, min(adaptive_eta, 30))
        u = rng.random(N_P)
        beta = np.where(u <= 0.5, (2*u)**(1/(eta+1)), (1/(2*(1-u)))**(1/(eta+1)))
        swap_mask = rng.random(N_P) < 0.5
        p1_masked = np.where(swap_mask, p1, p2)
        p2_masked = np.where(swap_mask, p2, p1)
        child1 = 0.5 * ((1+beta)*p1_masked + (1-beta)*p2_masked)
        child2 = 0.5 * ((1-beta)*p1_masked + (1+beta)*p2_masked)
        return child1 if rng.random() < 0.5 else child2
    
    # Polynomial mutation with adaptive probability
    def poly_mut(ind, prob, eta_m=20):
        mutant = ind.copy()
        mut_mask = rng.random(N_P) < prob
        mut_cnt = np.sum(mut_mask)
        if mut_cnt > 0:
            u = rng.random(mut_cnt)
            delta = np.where(u < 0.5, (2*u)**(1/(eta_m+1)) - 1, 1 - (2*(1-u))**(1/(eta_m+1)))
            delta = np.clip(delta, -1.0, 1.0)
            step = delta * (xub[mut_mask] - xlb[mut_mask])
            mutant[mut_mask] = np.clip(ind[mut_mask] + step, xlb[mut_mask], xub[mut_mask])
        return mutant
    
    # Binomial crossover with forced crossover point
    def bin_cross(tgt, mutant, CR):
        trial = tgt.copy()
        cross_pts = rng.random(N_P) < CR
        if not np.any(cross_pts):
            cross_pts[rng.integers(0, N_P)] = True
        trial[cross_pts] = mutant[cross_pts]
        return trial
    
    # New population generation
    new_pop = np.zeros((POP_SIZE, N_P), dtype=np.float64)
    for i in range(POP_SIZE):
        r = rng.random()
        CR = np.clip(CR_base * rng.uniform(0.9, 1.1), 0.1, 1.0)
        pm = np.clip(pm_base * rng.uniform(0.9, 1.1), 0.01, 0.5)
        
        if r < cum_weights[0]:  # DE strategy
            base_idx = parent_idx[i]
            target = individuals[base_idx]
            mutant = de_mut(base_idx, individuals)
            trial = bin_cross(target, mutant, CR)
            trial = poly_mut(trial, pm * 0.8, eta_m=15)
            new_pop[i] = trial
        elif r < cum_weights[1]:  # SBX strategy
            p1_idx = parent_idx[i]
            avail_parents = np.setdiff1d(parent_idx, p1_idx, assume_unique=True)
            if len(avail_parents) > 0:
                p2_idx = rng.choice(avail_parents)
            else:
                p2_idx = rng.integers(0, POP_SIZE)
                while p2_idx == p1_idx:
                    p2_idx = rng.integers(0, POP_SIZE)
            child = sbx(individuals[p1_idx], individuals[p2_idx])
            child = poly_mut(child, pm * 0.7, eta_m=15)
            new_pop[i] = child
        else:  # Elite-based mutation
            elite_size = max(2, int(POP_SIZE * (0.05 + 0.1 * success_momentum)))
            sorted_idx = np.argsort(rankings)[:elite_size]
            elite_idx = sorted_idx[i % elite_size]
            elite_ind = individuals[elite_idx].copy()
            mut_prob = pm * (1.5 - success_momentum)
            new_pop[i] = poly_mut(elite_ind, mut_prob, eta_m=15)
    
    # Strict boundary handling
    for d in range(N_P):
        new_pop[:, d] = np.clip(new_pop[:, d], xlb[d], xub[d])
    
    return new_pop.astype(np.float64)