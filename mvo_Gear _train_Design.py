import numpy as np


def objective_gear_train(x):
    nA, nB, nC, nD = x[0], x[1], x[2], x[3]
    ratio = (nB * nC) / (nA * nD)
    target = 1.0 / 6.931
    return (target - ratio) ** 2


def mvo_gear_train(n_universes=30, max_iter=500):
    dim = 4
    lb, ub = 12, 60
    wep_min, wep_max, p = 0.2, 1.0, 6.0

    # Khởi tạo nghiệm số nguyên
    universes = np.random.randint(lb, ub + 1, size=(n_universes, dim)).astype(float)
    fitness = np.array([objective_gear_train(u) for u in universes])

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

        # Làm tròn về số nguyên và ép băng ranh giới
        universes = np.round(np.clip(new_universes, lb, ub))
        fitness = np.array([objective_gear_train(u) for u in universes])

    best_idx = np.argmin(fitness)
    return universes[best_idx].astype(int), fitness[best_idx]


best_gears, min_error = mvo_gear_train()
print(f"[Gear Train] Optimal Teeth [nA, nB, nC, nD]: {best_gears}")
print(f"[Gear Train] Min Error: {min_error:.6e}")