"""
GWO cho bài toán thiết kế bộ đệm quang BSPCW (Mục 6 của bài báo GWO).

Biến (8 chiều, đã chia cho hằng số mạng a):
    x = [R1, R2, R3, R4, R5, l, w_h, w_l]
Miền: R1..R5 trong [0, 0.5];  l, w_h, w_l trong [0, 1].
Mục tiêu: CỰC ĐẠI NDBP. Vi phạm ràng buộc -> NDBP = -100 (như bài báo).

LƯU Ý QUAN TRỌNG
----------------
Trong bài báo, NDBP được tính từ mô phỏng cấu trúc băng quang tử của tinh thể
(cần phần mềm giải điện từ như MPB hoặc MEEP, chạy trên cụm 24 CPU).
Code dưới đây KHÔNG làm mô phỏng đó. Hàm `evaluate_bspcw` là một hàm THAY THẾ
(surrogate) đơn giản để chạy thử toàn bộ quy trình GWO. Muốn dùng thật, bạn chỉ
cần thay thân hàm `evaluate_bspcw` bằng lời gọi bộ giải điện từ.
"""
import numpy as np

# Thiết kế tối ưu mà bài báo báo cáo (Bảng 12), dùng để kiểm tra hàm thay thế
PAPER_BEST = np.array([0.33235, 0.24952, 0.26837, 0.29498,
                       0.34992, 0.7437, 0.2014, 0.60073])

LB = np.array([0, 0, 0, 0, 0, 0, 0, 0], dtype=float)
UB = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 1, 1, 1], dtype=float)


def evaluate_bspcw(x):
    """
    Trả về (ndbp, hop_le).
    Bản thay thế dưới đây chỉ là một "đồi" gồ ghề có đỉnh gần thiết kế của
    bài báo, cùng một ràng buộc giả, để thử quy trình.
    """
    x = np.asarray(x, float)
    dist2 = np.sum(((x - PAPER_BEST) / 0.15) ** 2)
    ripple = 1 + 0.05 * np.cos(12 * np.sum(x))
    ndbp = 0.43 * np.exp(-dist2) * ripple

    # Ràng buộc giả (thay cho 5 ràng buộc thật): khe không được rộng hơn l
    hop_le = x[6] < x[5]
    return ndbp, hop_le


def fitness(x):
    """GWO của ta là cực tiểu hóa, nên trả về -NDBP.
    Thiết kế vi phạm ràng buộc có NDBP = -100 => fitness = +100 (rất tệ)."""
    ndbp, hop_le = evaluate_bspcw(x)
    if not hop_le:
        return 100.0
    return -ndbp


def gwo(obj_func, lb, ub, n_wolves=30, max_iter=200, seed=None):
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


if __name__ == "__main__":
    names = ["R1/a", "R2/a", "R3/a", "R4/a", "R5/a", "l/a", "w_h/a", "w_l/a"]

    # Bài báo chạy 20 lần và lấy kết quả tốt nhất
    best_x, best_f = None, np.inf
    for run in range(20):
        x, f, _ = gwo(fitness, LB, UB, n_wolves=30, max_iter=200, seed=run)
        if f < best_f:
            best_x, best_f = x, f

    print("NDBP tốt nhất (hàm thay thế):", round(-best_f, 4))
    print("Thiết kế tìm được:")
    for n, v, ref in zip(names, best_x, PAPER_BEST):
        print(f"  {n:6s} = {v:.4f}   (bài báo: {ref:.4f})")