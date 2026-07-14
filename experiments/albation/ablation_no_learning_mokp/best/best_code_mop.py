import numpy as np
from scipy.spatial import distance
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import StackingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_regression

def next_generation(pops, search_trajectory, xlb, xub, POP_SIZE, N_P, current_gen, max_gen):
    rng = np.random.default_rng()
    current_pop = pops['individuals']
    rankings = pops['rankings']
    
    # Enhanced convergence-aware parameter adaptation
    progress = min(current_gen / max_gen, 0.99)
    conv_ratio = np.mean(np.std(current_pop, axis=0) / (xub - xlb + 1e-10))
    
    # Smooth parameter adaptation curves
    adaptive_params = {
        'pc': 0.1 + 0.7/(1 + np.exp(-12*(progress-0.5))),
        'pm': np.clip(1.2/N_P + (0.2-1.2/N_P)*np.exp(-8*(1-progress)**2)*(1-conv_ratio), 1.2/N_P, 0.2),
        'F': 0.4 + 0.3*np.sin(2*np.pi*progress),
        'eta_c': 10 + 30*(1 - progress**3),
        'levy_scale': (xub-xlb)*(0.01 + 0.18*(1-min(conv_ratio,0.99)))*(1 - progress/1.3)
    }
    
    # Quantum-inspired elite preservation
    elite_size = max(2, int(POP_SIZE*(0.15 + 0.1*progress)))
    elite_idx = np.argpartition(rankings, elite_size)[:elite_size]
    theta = rng.uniform(np.pi/4, 3*np.pi/4, elite_size) * (1 + 0.2*(1-conv_ratio)*rng.standard_normal(elite_size))
    elite = np.clip(current_pop[elite_idx] * np.sin(theta[:,None]) + 
                   (xlb + xub - current_pop[elite_idx]) * np.cos(theta[:,None]), xlb, xub)
    
    # Neural ensemble with adaptive batch sizing
    if len(search_trajectory) > 2*POP_SIZE:
        batch_size = min(512, max(128, int(len(search_trajectory)/5)))
        X = np.vstack([p['individuals'] for p in search_trajectory[-batch_size:]])
        y = np.hstack([p['rankings'] for p in search_trajectory[-batch_size:]])
        
        mi = mutual_info_regression(X, y)
        mi = np.maximum(mi, mi.mean()*0.1)
        weights = np.power(mi, 2) / (np.power(mi, 2).sum() + 1e-10)
        scaler = StandardScaler().fit(X * weights[:,None])
        
        models = [
            ('mlp1', MLPRegressor(hidden_layer_sizes=(128,64), early_stopping=True, batch_size=256)),
            ('mlp2', MLPRegressor(hidden_layer_sizes=(64,32), activation='tanh', solver='adam'))
        ]
        ensemble = StackingRegressor(estimators=models, final_estimator=MLPRegressor((32,)))
        ensemble.fit(scaler.transform(X * weights[:,None]), y)
        
        exploit_factor = np.clip(1 - progress, 0.3, 1)
        selected = current_pop[np.argsort((1-exploit_factor)*ensemble.predict(scaler.transform(current_pop * weights[:,None])) + 
                                         exploit_factor*rankings)[:POP_SIZE]]
    else:
        # Adaptive niching with dimension-wise distance weighting
        fronts = [current_pop[rankings == rank] for rank in np.unique(rankings)]
        selected = np.zeros((POP_SIZE, N_P))
        ptr = 0
        
        for front in fronts:
            remaining = POP_SIZE - ptr
            if remaining <= 0: break
            
            if len(front) > remaining:
                dim_weights = 1 + np.abs(rng.normal(0, 0.3*(1-conv_ratio), N_P))
                dists = distance.cdist(front, front, 'mahalanobis', VI=np.diag(dim_weights))
                crowding = np.sum(dists/(np.percentile(dists[dists>0], 75) + 1e-10), axis=1)
                selected[ptr:] = front[np.argsort(-crowding)[:remaining]]
                ptr = POP_SIZE
            else:
                selected[ptr:ptr+len(front)] = front
                ptr += len(front)
    
    # Opposition-based mixing with adaptive ratio
    mixing_ratio = 0.4 + 0.3*conv_ratio
    mixed_pop = np.where(rng.random((POP_SIZE,1)) < mixing_ratio, xlb + xub - selected, selected)
    shuffled = mixed_pop[rng.permutation(POP_SIZE)]
    
    # Consolidated recombination
    rc_mask = rng.random((POP_SIZE//2, 1)) < adaptive_params['pc']
    de_probs = 0.7 - 0.4*progress
    
    # Enhanced DE with best-guide and opposition
    best_idx = np.argmin(rankings)
    de_diff = (selected[POP_SIZE//2:] - (xlb + xub - selected[POP_SIZE//2:])) + \
              0.5*(current_pop[best_idx] - selected[POP_SIZE//2:])
    de_offspring = selected[:POP_SIZE//2] + adaptive_params['F']*de_diff
    
    # SBX with dimension-wise adaptation
    beta_q = rng.random((POP_SIZE//2, N_P))
    beta = np.where(beta_q <= 0.5,
                   (2*beta_q)**(1/(adaptive_params['eta_c'] + 1)),
                   (1/(2*(1-beta_q)))**(1/(adaptive_params['eta_c'] + 1)))
    sbx_offspring = shuffled[:POP_SIZE//2] + 0.5*beta*(shuffled[POP_SIZE//2:] - shuffled[:POP_SIZE//2])
    
    # Generate offspring with smooth blending
    offspring = np.empty_like(selected)
    de_mask = rng.random((POP_SIZE//2, 1)) < de_probs
    offspring[:POP_SIZE//2] = np.where(rc_mask, np.where(de_mask, de_offspring, sbx_offspring), shuffled[:POP_SIZE//2])
    offspring[POP_SIZE//2:] = np.where(rc_mask, np.where(~de_mask, sbx_offspring, de_offspring), shuffled[POP_SIZE//2:])
    offspring = np.clip(offspring, xlb, xub)
    
    # Dimension-aware mutation
    mutation_mask = rng.random(offspring.shape) < adaptive_params['pm']
    dimension_scale = 0.1 + 0.9*np.linspace(1, 0.8, N_P)**(1 + progress)
    offspring = np.clip(
        offspring + mutation_mask * adaptive_params['levy_scale'] * dimension_scale * rng.standard_cauchy(offspring.shape),
        xlb, xub
    )
    
    # Conditional restart mechanism
    if conv_ratio < 0.08 and current_gen > 0.35*max_gen:
        restart_size = int(POP_SIZE*(0.2 + 0.15*(1-conv_ratio)))
        restart_pop = rng.uniform(xlb, xub, (restart_size, N_P))
        new_pop = np.vstack([elite, offspring, restart_pop])[:POP_SIZE]
    else:
        new_pop = np.vstack([elite, offspring])[:POP_SIZE]
    
    return np.clip(new_pop, xlb, xub).astype(np.float64)