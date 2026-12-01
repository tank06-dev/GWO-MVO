import numpy as np


# ---------------------------------------------------------------
# Thuật toán GWO (dạng vector hóa)
# ---------------------------------------------------------------
def gwo(obj_func, dim, lb, ub, n_wolves=40, max_iter=300, seed=None):
    rng = np.random.default_rng(seed)
    lb = np.full(dim, lb, dtype=float) if np.isscalar(lb) else np.asarray(lb, float)
    ub = np.full(dim, ub, dtype=float) if np.isscalar(ub) else np.asarray(ub, float)

    wolves = rng.uniform(lb, ub, size=(n_wolves, dim))
    alpha, beta, delta = wolves[0].copy(), wolves[1].copy(), wolves[2].copy()
    a_s, b_s, d_s = np.inf, np.inf, np.inf
    history = []

    for t in range(max_iter):
        wolves = np.clip(wolves, lb, ub)
        fit = np.array([obj_func(w) for w in wolves])

        for i in np.argsort(fit)[:3]:
            f, w = fit[i], wolves[i].copy()
            if f < a_s:
                d_s, delta, b_s, beta, a_s, alpha = b_s, beta, a_s, alpha, f, w
            elif f < b_s and f != a_s:
                d_s, delta, b_s, beta = b_s, beta, f, w
            elif f < d_s and f not in (a_s, b_s):
                d_s, delta = f, w

        a = 2 - 2 * t / max_iter
        new = np.zeros_like(wolves)
        for leader in (alpha, beta, delta):
            A = 2 * a * rng.random((n_wolves, dim)) - a
            C = 2 * rng.random((n_wolves, dim))
            D = np.abs(C * leader - wolves)
            new += leader - A * D
        wolves = new / 3
        history.append(a_s)

    return alpha, a_s, history


# ---------------------------------------------------------------
# Bài toán thiết kế lò xo nén (kỹ thuật, có ràng buộc)
# Biến: d (đường kính dây), D (đường kính trung bình), N (số vòng)
# Mục tiêu: cực tiểu khối lượng lò xo = (N + 2) * D * d^2
# Ràng buộc xử lý bằng hàm phạt (penalty).
# ---------------------------------------------------------------
def spring_design(x):
    d, D, N = x
    weight = (N + 2) * D * d ** 2

    g = [
        1 - (D ** 3 * N) / (71785 * d ** 4),
        (4 * D ** 2 - d * D) / (12566 * (D * d ** 3 - d ** 4)) + 1 / (5108 * d ** 2) - 1,
        1 - 140.45 * d / (D ** 2 * N),
        (d + D) / 1.5 - 1,
    ]
    penalty = 1e6 * sum(max(0, gi) ** 2 for gi in g)
    return weight + penalty


if __name__ == "__main__":
    best, score, _ = gwo(spring_design, dim=3,
                         lb=[0.05, 0.25, 2.0], ub=[2.0, 1.3, 15.0],
                         n_wolves=50, max_iter=500, seed=5)
    print(f"d (đường kính dây)        = {best[0]:.4f}")
    print(f"D (đường kính trung bình) = {best[1]:.4f}")
    print(f"N (số vòng hoạt động)     = {best[2]:.4f}")
    print(f"Khối lượng nhỏ nhất       = {score:.6f}  (giá trị tham khảo ~ 0.012665)")
