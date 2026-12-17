"""
Định nghĩa thống nhất 5 bài toán trong project GWO - MVO:
  1. Hàm Sphere (F1) - Benchmark chuẩn
  2. Thiết kế lò xo nén/kéo (Tension/Compression Spring Design)
  3. Thiết kế bộ đệm quang BSPCW (Optical Buffer Design)
  4. Thiết kế bộ truyền bánh răng (Gear Train Design)
  5. Thiết kế dầm hàn (Welded Beam Design)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional
import numpy as np


@dataclass
class ProblemSpec:
    key: str
    name: str
    short_name: str
    category: str
    description: str
    var_names: list[str]
    var_units: list[str]
    lb: np.ndarray
    ub: np.ndarray
    objective_label: str
    objective_unit: str = ""
    is_integer: bool = False
    is_maximize: bool = False
    ref_value: Optional[float] = None
    ref_label: str = ""
    ref_x: Optional[np.ndarray] = None
    constraint_names: list[str] = field(default_factory=list)
    objective_fn: Callable[[np.ndarray], float] = lambda x: 0.0
    constraints_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None
    fitness_fn: Callable[[np.ndarray], float] = lambda x: 0.0
    extra_metrics_fn: Optional[Callable[[np.ndarray], dict[str, str]]] = None

    @property
    def dim(self) -> int:
        return len(self.lb)

    def is_feasible(self, x: np.ndarray, tol: float = 1e-6) -> bool:
        if self.constraints_fn is None:
            return True
        g = self.constraints_fn(x)
        return bool(np.all(np.isfinite(g)) and np.all(g <= tol))


# ==============================================================================
# 1. Hàm Sphere (F1)
# ==============================================================================
def make_sphere_problem(dim: int = 10) -> ProblemSpec:
    dim = max(2, int(dim))
    lb = np.full(dim, -100.0, dtype=float)
    ub = np.full(dim, 100.0, dtype=float)

    def obj(x: np.ndarray) -> float:
        return float(np.sum(np.asarray(x, dtype=float) ** 2))

    return ProblemSpec(
        key="sphere",
        name="Hàm Sphere (F1 - Benchmark)",
        short_name="Sphere (F1)",
        category="Hàm chuẩn (Unconstrained)",
        description=(
            "Hàm unimodal kinh điển: f(x) = sum(x_i^2), miền [-100, 100]^D.\n"
            "Cực tiểu toàn cục f(x*) = 0 tại x* = (0, 0, ..., 0)."
        ),
        var_names=[f"x{i + 1}" for i in range(dim)],
        var_units=["" for _ in range(dim)],
        lb=lb,
        ub=ub,
        objective_label="f(x) = Σ x_i²",
        ref_value=0.0,
        ref_label="Cực tiểu lý thuyết: 0.0",
        ref_x=np.zeros(dim),
        objective_fn=obj,
        constraints_fn=None,
        fitness_fn=obj,
        extra_metrics_fn=lambda x: {
            "Khoảng cách tới gốc ||x||₂": f"{np.linalg.norm(x):.6e}",
            "Biến lệch lớn nhất max|x_i|": f"{np.max(np.abs(x)):.6e}",
        },
    )


# ==============================================================================
# 2. Thiết kế lò xo nén/kéo (Tension/Compression Spring Design)
# ==============================================================================
def make_spring_problem() -> ProblemSpec:
    lb = np.array([0.05, 0.25, 2.0], dtype=float)
    ub = np.array([2.00, 1.30, 15.0], dtype=float)

    def obj(x: np.ndarray) -> float:
        d, D, N = x
        return float((N + 2.0) * D * (d ** 2))

    def cons(x: np.ndarray) -> np.ndarray:
        d, D, N = x
        denom1 = max(71785.0 * (d ** 4), 1e-12)
        denom2 = 12566.0 * (D * (d ** 3) - (d ** 4))
        if abs(denom2) < 1e-12:
            denom2 = 1e-12 if denom2 >= 0 else -1e-12
        g1 = 1.0 - ((D ** 3) * N) / denom1
        g2 = (4.0 * (D ** 2) - d * D) / denom2 + 1.0 / max(5108.0 * (d ** 2), 1e-12) - 1.0
        g3 = 1.0 - (140.45 * d) / max((D ** 2) * N, 1e-12)
        g4 = (d + D) / 1.5 - 1.0
        return np.array([g1, g2, g3, g4], dtype=float)

    def fit(x: np.ndarray) -> float:
        g = cons(x)
        viol = np.maximum(0.0, g)
        return obj(x) + 1e6 * float(np.sum(viol ** 2)) + 1e3 * float(np.sum(viol > 1e-6))

    def extra(x: np.ndarray) -> dict[str, str]:
        d, D, N = x
        return {
            "Đường kính ngoài (D + d)": f"{D + d:.5f} in (≤ 1.5)",
            "Chỉ số lò xo C = D/d": f"{D / d:.4f}",
            "Tổng số vòng (N + 2)": f"{N + 2:.4f}",
        }

    return ProblemSpec(
        key="spring",
        name="Thiết kế lò xo nén/kéo (Spring Design)",
        short_name="Spring Design",
        category="Kỹ thuật cơ khí (4 ràng buộc)",
        description=(
            "Cực tiểu hóa khối lượng lò xo nén/kéo f(x) = (N + 2)·D·d².\n"
            "Biến: d (đường kính dây), D (đường kính trung bình), N (số vòng hoạt động).\n"
            "Thỏa mãn 4 ràng buộc: độ võng, ứng suất cắt, tần số dao động và đường kính ngoài."
        ),
        var_names=["d (Đường kính dây)", "D (Đường kính TB)", "N (Số vòng)"],
        var_units=["in", "in", "vòng"],
        lb=lb,
        ub=ub,
        objective_label="Khối lượng f(x)",
        objective_unit="lb",
        ref_value=0.012666,
        ref_label="Bài báo GWO: 0.012666",
        ref_x=np.array([0.05169, 0.356737, 11.28885]),
        constraint_names=[
            "g1: Độ võng",
            "g2: Ứng suất cắt",
            "g3: Tần số dao động",
            "g4: Đường kính ngoài",
        ],
        objective_fn=obj,
        constraints_fn=cons,
        fitness_fn=fit,
        extra_metrics_fn=extra,
    )


# ==============================================================================
# 3. Thiết kế bộ đệm quang BSPCW (Optical Buffer Design)
# ==============================================================================
PAPER_BSPCW_BEST = np.array(
    [0.33235, 0.24952, 0.26837, 0.29498, 0.34992, 0.7437, 0.2014, 0.60073],
    dtype=float,
)


def make_optical_buffer_problem() -> ProblemSpec:
    lb = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    ub = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0], dtype=float)

    def eval_ndbp(x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        dist2 = np.sum(((x - PAPER_BSPCW_BEST) / 0.15) ** 2)
        ripple = 1.0 + 0.05 * np.cos(12.0 * np.sum(x))
        return float(0.43 * np.exp(-dist2) * ripple)

    def cons(x: np.ndarray) -> np.ndarray:
        # Ràng buộc hình học: w_h < l (tức w_h - l <= 0)
        return np.array([x[6] - x[5]], dtype=float)

    def fit(x: np.ndarray) -> float:
        # Cực tiểu hóa -NDBP (vì mục tiêu là cực đại hóa NDBP)
        g = cons(x)
        if g[0] >= 0:
            return 100.0 + 100.0 * float(g[0])
        return -eval_ndbp(x)

    def extra(x: np.ndarray) -> dict[str, str]:
        err = np.linalg.norm(x - PAPER_BSPCW_BEST)
        return {
            "Sai số L2 so với Bảng 12": f"{err:.5f}",
            "Khe w_h / l": f"{x[6]:.4f} / {x[5]:.4f} ({'OK' if x[6] < x[5] else 'Vi phạm'})",
        }

    return ProblemSpec(
        key="optical_buffer",
        name="Thiết kế bộ đệm quang BSPCW (Optical Buffer)",
        short_name="Optical Buffer",
        category="Quang tử học (8 biến, Surrogate)",
        description=(
            "Cực đại hóa chỉ số NDBP (Normalized Delay-Bandwidth Product) cho bộ đệm quang\n"
            "tinh thể quang tử BSPCW với 8 tham số hình học chuẩn hóa theo hằng số mạng a.\n"
            "(Sử dụng hàm thay thế surrogate từ Gwo_optical_buffer.py)."
        ),
        var_names=["R1/a", "R2/a", "R3/a", "R4/a", "R5/a", "l/a", "w_h/a", "w_l/a"],
        var_units=["a"] * 8,
        lb=lb,
        ub=ub,
        objective_label="NDBP (Cực đại hóa)",
        is_maximize=True,
        ref_value=0.43,
        ref_label="Đỉnh hàm thay thế (~0.43)",
        ref_x=PAPER_BSPCW_BEST,
        constraint_names=["g1: w_h - l < 0 (ràng buộc khe)"],
        objective_fn=eval_ndbp,
        constraints_fn=cons,
        fitness_fn=fit,
        extra_metrics_fn=extra,
    )


# ==============================================================================
# 4. Thiết kế bộ truyền bánh răng (Gear Train Design)
# ==============================================================================
def make_gear_train_problem() -> ProblemSpec:
    lb = np.array([12, 12, 12, 12], dtype=float)
    ub = np.array([60, 60, 60, 60], dtype=float)
    target = 1.0 / 6.931

    def obj(x: np.ndarray) -> float:
        nA, nB, nC, nD = np.round(x)
        ratio = (nB * nC) / max(nA * nD, 1.0)
        return float((target - ratio) ** 2)

    def extra(x: np.ndarray) -> dict[str, str]:
        nA, nB, nC, nD = np.round(x).astype(int)
        ratio = (nB * nC) / (nA * nD)
        rel_err = abs(ratio - target) / target * 100.0
        return {
            "Tỉ số truyền thực tế": f"{ratio:.8f} (1 / {1.0 / ratio:.4f})",
            "Tỉ số mục tiêu": f"{target:.8f} (1 / 6.9310)",
            "Sai số tương đối": f"{rel_err:.6f} %",
        }

    return ProblemSpec(
        key="gear_train",
        name="Thiết kế bộ truyền bánh răng (Gear Train)",
        short_name="Gear Train",
        category="Kỹ thuật cơ khí (Biến nguyên)",
        description=(
            "Tìm số răng nguyên [nA, nB, nC, nD] ∈ [12, 60] của 4 bánh răng để tỉ số truyền\n"
            "i = (nB · nC) / (nA · nD) gần nhất với mục tiêu 1 / 6.931.\n"
            "Hàm mục tiêu: f(x) = (1/6.931 - (nB·nC)/(nA·nD))²."
        ),
        var_names=["nA (Bánh A)", "nB (Bánh B)", "nC (Bánh C)", "nD (Bánh D)"],
        var_units=["răng"] * 4,
        lb=lb,
        ub=ub,
        objective_label="Sai số bình phương f(x)",
        is_integer=True,
        ref_value=2.700857e-12,
        ref_label="Bài báo MVO: 2.70e-12",
        ref_x=np.array([43, 16, 19, 49], dtype=float),
        objective_fn=obj,
        constraints_fn=None,
        fitness_fn=obj,
        extra_metrics_fn=extra,
    )


# ==============================================================================
# 5. Thiết kế dầm hàn (Welded Beam Design)
# ==============================================================================
def make_welded_beam_problem() -> ProblemSpec:
    lb = np.array([0.1, 0.1, 0.1, 0.1], dtype=float)
    ub = np.array([2.0, 10.0, 10.0, 2.0], dtype=float)

    P, L, E, G = 6000.0, 14.0, 30e6, 12e6
    tau_max, sigma_max, delta_max = 13600.0, 30000.0, 0.25

    def _beam_physics(x: np.ndarray) -> dict[str, float]:
        h, l, t, b = x
        cost = 1.10471 * (h ** 2) * l + 0.04811 * t * b * (14.0 + l)
        M = P * (L + l / 2.0)
        R = np.sqrt((l ** 2) / 4.0 + ((h + t) / 2.0) ** 2)
        J = 2.0 * (np.sqrt(2.0) * h * l * ((l ** 2) / 12.0 + ((h + t) / 2.0) ** 2))
        tau_p = P / max(np.sqrt(2.0) * h * l, 1e-12)
        tau_pp = (M * R) / max(J, 1e-12)
        tau = np.sqrt(tau_p ** 2 + (2.0 * tau_p * tau_pp * l) / max(2.0 * R, 1e-12) + tau_pp ** 2)
        sigma = (6.0 * P * L) / max(b * (t ** 2), 1e-12)
        delta = (6.0 * P * (L ** 3)) / max(E * (t ** 3) * b, 1e-12)
        P_c = (4.013 * E * np.sqrt((t ** 2 * b ** 6) / 36.0) / (L ** 2)) * (
            1.0 - (t / (2.0 * L)) * np.sqrt(E / (4.0 * G))
        )
        return {"cost": cost, "tau": tau, "sigma": sigma, "delta": delta, "P_c": P_c}

    def obj(x: np.ndarray) -> float:
        h, l, t, b = x
        return float(1.10471 * (h ** 2) * l + 0.04811 * t * b * (14.0 + l))

    def cons(x: np.ndarray) -> np.ndarray:
        h, l, t, b = x
        ph = _beam_physics(x)
        return np.array(
            [
                ph["tau"] - tau_max,
                ph["sigma"] - sigma_max,
                h - b,
                0.125 - h,
                ph["delta"] - delta_max,
                P - ph["P_c"],
                ph["cost"] - 5.0,
            ],
            dtype=float,
        )

    scales = np.array([tau_max, sigma_max, 1.0, 0.125, delta_max, P, 5.0], dtype=float)

    def fit(x: np.ndarray) -> float:
        g = cons(x)
        norm_viol = np.maximum(0.0, g / scales)
        return obj(x) + 1e5 * float(np.sum(norm_viol ** 2)) + 1e3 * float(np.sum(g > 1e-6))

    def extra(x: np.ndarray) -> dict[str, str]:
        ph = _beam_physics(x)
        return {
            "Ứng suất cắt τ": f"{ph['tau']:.2f} psi (≤ {tau_max:.0f})",
            "Ứng suất uốn σ": f"{ph['sigma']:.2f} psi (≤ {sigma_max:.0f})",
            "Độ võng δ": f"{ph['delta']:.5f} in (≤ {delta_max:.2f})",
            "Tải oằn tới hạn Pc": f"{ph['P_c']:.2f} lb (≥ {P:.0f})",
        }

    return ProblemSpec(
        key="welded_beam",
        name="Thiết kế dầm hàn (Welded Beam Design)",
        short_name="Welded Beam",
        category="Kỹ thuật kết cấu (7 ràng buộc)",
        description=(
            "Cực tiểu hóa chi phí chế tạo dầm công-xôn hàn chịu tải P = 6000 lb tại đầu tự do (L = 14 in).\n"
            "Biến: h (bề dày mối hàn), l (chiều dài mối hàn), t (chiều cao dầm), b (bề rộng dầm).\n"
            "Thỏa mãn 7 ràng buộc về ứng suất cắt, ứng suất uốn, độ võng, ổn định oằn và hình học."
        ),
        var_names=["h (Bề dày hàn)", "l (Dài mối hàn)", "t (Chiều cao dầm)", "b (Bề rộng dầm)"],
        var_units=["in", "in", "in", "in"],
        lb=lb,
        ub=ub,
        objective_label="Chi phí chế tạo f(x)",
        objective_unit="$",
        ref_value=1.724852,
        ref_label="Bài báo GWO/MVO: 1.72485",
        ref_x=np.array([0.20573, 3.47049, 9.03662, 0.20573]),
        constraint_names=[
            "g1: Ứng suất cắt τ",
            "g2: Ứng suất uốn σ",
            "g3: Hình học h ≤ b",
            "g4: Bề dày h ≥ 0.125",
            "g5: Độ võng δ",
            "g6: Ổn định oằn Pc",
            "g7: Chi phí ≤ 5.0",
        ],
        objective_fn=obj,
        constraints_fn=cons,
        fitness_fn=fit,
        extra_metrics_fn=extra,
    )


def get_problem(key: str, sphere_dim: int = 10) -> ProblemSpec:
    builders = {
        "sphere": lambda: make_sphere_problem(sphere_dim),
        "spring": make_spring_problem,
        "optical_buffer": make_optical_buffer_problem,
        "gear_train": make_gear_train_problem,
        "welded_beam": make_welded_beam_problem,
    }
    if key not in builders:
        raise ValueError(f"Unknown problem key: {key}")
    return builders[key]()


# Phạm vi các ví dụ của project. Hai bộ tối ưu tổng quát vẫn dùng độc lập được.
DEMO_CATALOG = {
    "sphere": ("Hàm Sphere (F1)", ("GWO", "MVO")),
    "spring": ("Lò xo nén / kéo", ("GWO",)),
    "optical_buffer": ("Bộ đệm quang BSPCW", ("GWO",)),
    "gear_train": ("Bộ truyền bánh răng", ("MVO",)),
    "welded_beam": ("Dầm hàn", ("MVO",)),
}
PROBLEM_CHOICES = [(key, name) for key, (name, _) in DEMO_CATALOG.items()]


def demo_algorithms(key: str, mode: str) -> tuple[str, ...]:
    """Kiểm tra cả khi chế độ được đặt từ mã thay vì nút chọn."""
    name, supported = DEMO_CATALOG[key]
    chosen = ("GWO", "MVO") if mode == "BOTH" else (mode,)
    if not set(chosen).issubset(supported):
        raise ValueError(f"{name} chỉ hỗ trợ {' và '.join(supported)} trong demo này.")
    return chosen


if __name__ == "__main__":
    from gui_app import GwoMvoApp
    GwoMvoApp().mainloop()
