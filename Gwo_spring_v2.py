"""
Bài toán thiết kế lò xo kéo/nén (Tension/Compression Spring Design) bằng GWO.

Biến thiết kế x = [x1, x2, x3] = [d, D, N]
    d (x1): đường kính dây         0.05 <= d <= 2.0
    D (x2): đường kính trung bình  0.25 <= D <= 1.3
    N (x3): số vòng hoạt động      2.0  <= N <= 15.0

Hàm mục tiêu (cực tiểu khối lượng):
    f(x) = (x3 + 2) * x2 * x1^2

4 ràng buộc (g <= 0 là thỏa mãn):
    g1: độ võng
    g2: ứng suất cắt
    g3: tần số dao động tự do
    g4: giới hạn đường kính ngoài
"""
import numpy as np

LB = np.array([0.05, 0.25, 2.0])
UB = np.array([2.00, 1.30, 15.0])


def objective(x):
    d, D, N = x
    return (N + 2) * D * d ** 2


def constraints(x):
    d, D, N = x
    g1 = 1 - (D ** 3 * N) / (71785 * d ** 4)                       # độ võng
    g2 = ((4 * D ** 2 - d * D) / (12566 * (D * d ** 3 - d ** 4))
          + 1 / (5108 * d ** 2) - 1)                                # ứng suất cắt
    g3 = 1 - (140.45 * d) / (D ** 2 * N)                            # tần số dao động
    g4 = (d + D) / 1.5 - 1                                          # đường kính ngoài
    return np.array([g1, g2, g3, g4])


def penalized(x, rho=1e8):
    """Hàm mục tiêu + phạt bình phương cho phần vi phạm ràng buộc."""
    g = constraints(x)
    return objective(x) + rho * np.sum(np.maximum(0, g) ** 2)


def gwo(obj_func, lb, ub, n_wolves=50, max_iter=500, seed=None):
    rng = np.random.default_rng(seed)
    dim = len(lb)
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

        a = 2 - 2 * t / max_iter          # a giảm tuyến tính từ 2 về 0
        new = np.zeros_like(wolves)
        for leader in (alpha, beta, delta):
            A = 2 * a * rng.random((n_wolves, dim)) - a
            C = 2 * rng.random((n_wolves, dim))
            D = np.abs(C * leader - wolves)
            new += leader - A * D
        wolves = new / 3                  # X(t+1) = (X1 + X2 + X3) / 3
        history.append(a_s)

    return alpha, a_s, history


if __name__ == "__main__":
    N_RUNS = 30   # bài báo chạy 30 lần để lấy thống kê
    results = []
    best_x, best_f = None, np.inf

    for run in range(N_RUNS):
        x, f, _ = gwo(penalized, LB, UB, n_wolves=50, max_iter=500, seed=run)
        results.append(objective(x) if np.all(constraints(x) <= 1e-6) else np.nan)
        if f < best_f:
            best_x, best_f = x, f

    g = constraints(best_x)
    print("=== Thiết kế tốt nhất qua", N_RUNS, "lần chạy ===")
    print(f"d (x1) = {best_x[0]:.6f}")
    print(f"D (x2) = {best_x[1]:.6f}")
    print(f"N (x3) = {best_x[2]:.6f}")
    print(f"Khối lượng f(x) = {objective(best_x):.6f}   (bài báo: 0.012666)")

    print("\nKiểm tra ràng buộc (g <= 0 là thỏa mãn):")
    for name, gi in zip(["g1 độ võng", "g2 ứng suất cắt",
                         "g3 tần số dao động", "g4 đường kính ngoài"], g):
        print(f"  {name:20s} = {gi:+.6f}  {'OK' if gi <= 1e-6 else 'VI PHẠM'}")

    valid = np.array([r for r in results if not np.isnan(r)])
    print(f"\nThống kê {len(valid)}/{N_RUNS} lần chạy hợp lệ:")
    print(f"  trung bình = {valid.mean():.6f}")
    print(f"  độ lệch chuẩn = {valid.std():.6f}")
    print(f"  tốt nhất = {valid.min():.6f},  tệ nhất = {valid.max():.6f}")