import numpy as np


def sphere(x):
    """Hàm Sphere: f(x) = sum(x_i^2), cực tiểu toàn cục = 0 tại x = 0."""
    return np.sum(x ** 2)


def grey_wolf_optimizer(obj_func, dim, lb, ub, n_wolves=30, max_iter=200, seed=None):
    rng = np.random.default_rng(seed)

    # 1. Khởi tạo quần thể sói ngẫu nhiên trong [lb, ub]
    wolves = rng.uniform(lb, ub, size=(n_wolves, dim))

    # Khởi tạo alpha, beta, delta
    alpha_pos = np.zeros(dim); alpha_score = np.inf
    beta_pos = np.zeros(dim);  beta_score = np.inf
    delta_pos = np.zeros(dim); delta_score = np.inf

    history = []

    for t in range(max_iter):
        # 2. Đánh giá và cập nhật alpha, beta, delta
        for i in range(n_wolves):
            wolves[i] = np.clip(wolves[i], lb, ub)
            fitness = obj_func(wolves[i])

            if fitness < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = fitness, wolves[i].copy()
            elif fitness < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = fitness, wolves[i].copy()
            elif fitness < delta_score:
                delta_score, delta_pos = fitness, wolves[i].copy()

        # a giảm tuyến tính từ 2 về 0
        a = 2 - 2 * t / max_iter

        # 3. Cập nhật vị trí từng sói theo alpha, beta, delta
        for i in range(n_wolves):
            X = wolves[i]
            new_pos = np.zeros(dim)

            for leader in (alpha_pos, beta_pos, delta_pos):
                r1 = rng.random(dim)
                r2 = rng.random(dim)
                A = 2 * a * r1 - a
                C = 2 * r2
                D = np.abs(C * leader - X)
                new_pos += leader - A * D

            wolves[i] = new_pos / 3  # X(t+1) = (X1 + X2 + X3) / 3

        history.append(alpha_score)
        if (t + 1) % 20 == 0:
            print(f"Vòng lặp {t + 1:4d}: best = {alpha_score:.6e}")

    return alpha_pos, alpha_score, history


if __name__ == "__main__":
    best_pos, best_score, history = grey_wolf_optimizer(
        obj_func=sphere,
        dim=10,
        lb=-100,
        ub=100,
        n_wolves=30,
        max_iter=200,
        seed=42,
    )

    print("\nVị trí tốt nhất:", np.round(best_pos, 8))
    print("Giá trị hàm mục tiêu:", best_score)

    # Vẽ đồ thị hội tụ (tùy chọn, cần matplotlib)
    try:
        import matplotlib.pyplot as plt

        plt.semilogy(history)
        plt.xlabel("Vòng lặp")
        plt.ylabel("Giá trị tốt nhất (log)")
        plt.title("Đồ thị hội tụ của GWO trên hàm Sphere")
        plt.grid(True)
        plt.show()
    except ImportError:
        pass