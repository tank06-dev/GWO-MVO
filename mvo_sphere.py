import numpy as np


def objective_sphere(x):
    return np.sum(x ** 2)


def mvo_sphere(dim=30, n_universes=30, max_iter=500):
    lb, ub = -100.0, 100.0
    wep_min, wep_max, p = 0.2, 1.0, 6.0

    universes = lb + np.random.rand(n_universes, dim) * (ub - lb)
    fitness = np.array([objective_sphere(u) for u in universes])

    for l in range(1, max_iter + 1):
        WEP = wep_min + l * ((wep_max - wep_min) / max_iter)
        TDR = 1.0 - (l ** (1.0 / p)) / (max_iter ** (1.0 / p))

        sorted_indices = np.argsort(fitness)
        universes = universes[sorted_indices]
        fitness = fitness[sorted_indices]

        best_universe = universes[0].copy()

        norm_fitness = (fitness - np.min(fitness)) / (np.max(fitness) - np.min(fitness) + 1e-10)
        NI = 1.0 - norm_fitness
        probs = NI / np.sum(NI)

        new_universes = universes.copy()
        for i in range(n_universes):
            for j in range(dim):
                if np.random.rand() < NI[i]:
                    white_hole_idx = np.random.choice(n_universes, p=probs)
                    new_universes[i, j] = universes[white_hole_idx, j]

            for j in range(dim):
                if np.random.rand() < WEP:
                    r3, r4 = np.random.rand(), np.random.rand()
                    offset = TDR * ((ub - lb) * r4 + lb)
                    if r3 < 0.5:
                        new_universes[i, j] = best_universe[j] + offset
                    else:
                        new_universes[i, j] = best_universe[j] - offset

        universes = np.clip(new_universes, lb, ub)
        fitness = np.array([objective_sphere(u) for u in universes])

    best_idx = np.argmin(fitness)
    return universes[best_idx], fitness[best_idx]


best_sol, min_val = mvo_sphere()
print(f"[Sphere F1] Min Fitness (Objective Value): {min_val:.6e}")