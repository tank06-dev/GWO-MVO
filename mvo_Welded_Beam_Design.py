import numpy as np


def objective_welded_beam(x):
    h, l, t, b = x[0], x[1], x[2], x[3]

    # Hàm mục tiêu (Chi phí)
    cost = 1.10471 * (h ** 2) * l + 0.04811 * t * b * (14.0 + l)

    # Các thông số vật lý và ràng buộc
    P, L, E, G = 6000.0, 14.0, 30e6, 12e6
    tau_max, sigma_max, delta_max = 13600.0, 30000.0, 0.25

    M = P * (L + l / 2.0)
    R = np.sqrt((l ** 2) / 4.0 + ((h + t) / 2.0) ** 2)
    J = 2.0 * (np.sqrt(2.0) * h * l * ((l ** 2) / 12.0 + ((h + t) / 2.0) ** 2))

    tau_prime = P / (np.sqrt(2.0) * h * l)
    tau_double_prime = (M * R) / J
    tau = np.sqrt(tau_prime ** 2 + (2.0 * tau_prime * tau_double_prime * l) / (2.0 * R) + tau_double_prime ** 2)

    sigma = (6.0 * P * L) / (b * (t ** 2))
    delta = (6.0 * P * (L ** 3)) / (E * (t ** 3) * b)
    P_c = (4.013 * E * np.sqrt((t ** 2 * b ** 6) / 36.0) / (L ** 2)) * (1.0 - (t / (2.0 * L)) * np.sqrt(E / (4.0 * G)))

    # Kiểm tra ràng buộc g1 -> g7
    g = [
        tau - tau_max,
        sigma - sigma_max,
        h - b,
        0.125 - h,
        delta - delta_max,
        P - P_c,
        1.10471 * (h ** 2) * l + 0.04811 * t * b * (14.0 + l) - 5.0
    ]

    # Death Penalty nếu vi phạm bất kỳ ràng buộc nào
    for cond in g:
        if cond > 0:
            return 1e9
    return cost


def mvo_welded_beam(n_universes=30, max_iter=500):
    dim = 4
    lb = np.array([0.1, 0.1, 0.1, 0.1])
    ub = np.array([2.0, 10.0, 10.0, 2.0])

    wep_min, wep_max, p = 0.2, 1.0, 6.0

    # Khởi tạo các vũ trụ ngẫu nhiên
    universes = lb + np.random.rand(n_universes, dim) * (ub - lb)
    fitness = np.array([objective_welded_beam(u) for u in universes])

    best_idx = np.argmin(fitness)
    best_universe = universes[best_idx].copy()
    best_fitness = fitness[best_idx]

    for l in range(1, max_iter + 1):
        WEP = wep_min + l * ((wep_max - wep_min) / max_iter)
        TDR = 1.0 - (l ** (1.0 / p)) / (max_iter ** (1.0 / p))

        # Sắp xếp quần thể
        sorted_indices = np.argsort(fitness)
        universes = universes[sorted_indices]
        fitness = fitness[sorted_indices]

        best_universe = universes[0].copy()
        best_fitness = fitness[0]

        # Chuẩn hóa độ giãn nở NI
        norm_fitness = (fitness - np.min(fitness)) / (np.max(fitness) - np.min(fitness) + 1e-10)
        NI = 1.0 - norm_fitness
        probs = NI / np.sum(NI)

        new_universes = universes.copy()
        for i in range(n_universes):
            # Hố trắng / Hố đen
            for j in range(dim):
                if np.random.rand() < NI[i]:
                    white_hole_idx = np.random.choice(n_universes, p=probs)
                    new_universes[i, j] = universes[white_hole_idx, j]

            # Lỗ sâu (Wormhole)
            for j in range(dim):
                if np.random.rand() < WEP:
                    r3, r4 = np.random.rand(), np.random.rand()
                    offset = TDR * ((ub[j] - lb[j]) * r4 + lb[j])
                    if r3 < 0.5:
                        new_universes[i, j] = best_universe[j] + offset
                    else:
                        new_universes[i, j] = best_universe[j] - offset

        universes = np.clip(new_universes, lb, ub)
        fitness = np.array([objective_welded_beam(u) for u in universes])

    return best_universe, best_fitness


best_x, best_f = mvo_welded_beam()
print(f"[Welded Beam] Optimal x [h, l, t, b]: {np.round(best_x, 6)}")
print(f"[Welded Beam] Min Cost: {best_f:.6f}")