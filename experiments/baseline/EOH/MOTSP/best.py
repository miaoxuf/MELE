# Reproduction operator for Multi-Objective TSP (MOTSP) obtained by EOH
# Performance: HV = 0.83978 (higher is better)
# Source: eoh_data/EOH_RES_MOTSP_R3/results/pops_best/population_generation_x.json

import numpy as np


def next_generation(pops, D_lst, POP_SIZE, N_P):
    """
    Evolves the population using a novel reproduction function that combines edge recombination
    for crossover and inversion mutation, followed by a fitness-based selection mechanism.

    :param pops: Dictionary with current population data, containing:
                 - 'individuals': numpy.ndarray of shape (POP_SIZE, N_P) with integer sequences.
                 - 'rankings': numpy.ndarray of shape (POP_SIZE,) with ranking scores.
    :param D_lst: 3D numpy.ndarray of shape (N_O, N_P, N_P) representing multiple cost matrices.
    :param POP_SIZE: Integer, total number of individuals in the population.
    :param N_P: Integer, number of cities to be visited.

    :return: numpy.ndarray of shape (POP_SIZE, N_P) with new population of individual sequences.
    """

    def edge_recombination(parent1, parent2):
        # Create the adjacency list for each node
        adjacency_list = {i: set() for i in range(N_P)}
        for i in range(N_P):
            adjacency_list[parent1[i]].update({parent1[(i-1) % N_P], parent1[(i+1) % N_P]})
            adjacency_list[parent2[i]].update({parent2[(i-1) % N_P], parent2[(i+1) % N_P]})

        # Start with a random city
        current_city = np.random.choice(N_P)
        child = [current_city]

        # Construct the child path
        while len(child) < N_P:
            for city in adjacency_list[current_city]:
                adjacency_list[city].discard(current_city)
            if adjacency_list[current_city]:
                next_city = min(adjacency_list[current_city], key=lambda x: len(adjacency_list[x]))
            else:
                next_city = np.random.choice(list(set(range(N_P)) - set(child)))
            child.append(next_city)
            current_city = next_city

        return np.array(child, dtype=np.int32)

    def inversion_mutation(individual):
        # Select two indices and invert the subsequence
        idx1, idx2 = sorted(np.random.choice(range(N_P), 2, replace=False))
        individual[idx1:idx2+1] = individual[idx1:idx2+1][::-1]
        return individual

    def select_individual_by_fitness(ranking):
        # Fitness proportionate selection
        max_rank = np.max(ranking)
        adjusted_fitness = max_rank + 1 - ranking
        probabilities = adjusted_fitness / np.sum(adjusted_fitness)
        selected_index = np.random.choice(range(POP_SIZE), p=probabilities)
        return pops['individuals'][selected_index]

    # Generate the new population
    new_pops = np.empty((POP_SIZE, N_P), dtype=np.int32)
    for i in range(POP_SIZE):
        parent1 = select_individual_by_fitness(pops['rankings'])
        parent2 = select_individual_by_fitness(pops['rankings'])
        child = edge_recombination(parent1, parent2)
        if np.random.rand() < 0.2:  # Mutation probability
            child = inversion_mutation(child)
        new_pops[i] = child

    return new_pops
