"""
Triển khai thống nhất hai thuật toán tối ưu hóa metaheuristic:
  - GWO (Grey Wolf Optimizer)
  - MVO (Multi-Verse Optimizer)

Cả hai đều ghi lại đầy đủ lịch sử hội tụ, giá trị trung bình quần thể,
độ đa dạng quần thể, lịch sử tham số điều khiển và quỹ đạo nghiệm tốt nhất
để phục vụ trực quan hóa chi tiết và so sánh.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional
import time
import numpy as np


@dataclass
class IterationSnapshot:
    iteration: int
    population: np.ndarray          # (n_agents, dim)
    fitness: np.ndarray             # (n_agents,)
    best_pos: np.ndarray            # (dim,)
    leaders: Optional[np.ndarray] = None  # (3, dim) cho GWO: alpha, beta, delta
    params: dict[str, float] = field(default_factory=dict)


@dataclass
class OptimizationResult:
    algorithm: str
    best_x: np.ndarray
    best_fitness: float
    best_objective: float
    is_feasible: bool
    elapsed_time: float
    best_history: np.ndarray
    mean_history: np.ndarray
    diversity_history: np.ndarray
    best_pos_history: np.ndarray
    final_population: np.ndarray
    param_history: dict[str, np.ndarray] = field(default_factory=dict)
    snapshots: list[IterationSnapshot] = field(default_factory=list)


def _compute_diversity(pop: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> float:
    """Độ đa dạng chuẩn hóa (khoảng cách trung bình tới tâm quần thể / đường chéo miền)."""
    span = np.maximum(ub - lb, 1e-12)
    norm_pop = (pop - lb) / span
    centroid = np.mean(norm_pop, axis=0)
    dists = np.linalg.norm(norm_pop - centroid, axis=1)
    return float(np.mean(dists) / np.sqrt(pop.shape[1]))


def _snapshot_steps(max_iter: int) -> set[int]:
    # Giữ chi tiết lúc bắt đầu hội tụ, giới hạn bộ nhớ với thí nghiệm dài.
    first = min(12, max_iter)
    return set(range(1, first + 1)) | set(np.linspace(first, max_iter, 49, dtype=int))


def run_gwo(
    fitness_func: Callable[[np.ndarray], float],
    lb: np.ndarray,
    ub: np.ndarray,
    n_agents: int = 40,
    max_iter: int = 300,
    seed: Optional[int] = None,
    is_integer: bool = False,
    objective_func: Optional[Callable[[np.ndarray], float]] = None,
    feasible_func: Optional[Callable[[np.ndarray], bool]] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    stop_flag: Optional[Callable[[], bool]] = None,
) -> OptimizationResult:
    """Thuật toán Grey Wolf Optimizer (GWO)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)
    dim = len(lb)

    if is_integer:
        wolves = rng.integers(lb.astype(int), ub.astype(int) + 1, size=(n_agents, dim)).astype(float)
    else:
        wolves = rng.uniform(lb, ub, size=(n_agents, dim))

    evaluated_wolves = wolves
    alpha = wolves[0].copy()
    beta = wolves[min(1, n_agents - 1)].copy()
    delta = wolves[min(2, n_agents - 1)].copy()
    a_score, b_score, d_score = np.inf, np.inf, np.inf

    best_hist = []
    mean_hist = []
    div_hist = []
    pos_hist = []
    a_hist = []
    snapshots: list[IterationSnapshot] = []
    steps = _snapshot_steps(max_iter)

    for t in range(max_iter):
        if stop_flag and stop_flag():
            break

        wolves = np.clip(wolves, lb, ub)
        if is_integer:
            wolves = np.round(wolves)

        fit = np.array([fitness_func(w) for w in wolves], dtype=float)

        for idx in np.argsort(fit)[:3]:
            f = fit[idx]
            w = wolves[idx].copy()
            if f < a_score:
                d_score, delta = b_score, beta
                b_score, beta = a_score, alpha
                a_score, alpha = f, w
            elif f < b_score and f != a_score:
                d_score, delta = b_score, beta
                b_score, beta = f, w
            elif f < d_score and f not in (a_score, b_score):
                d_score, delta = f, w

        a = 2.0 - 2.0 * t / max(max_iter, 1)

        if t + 1 in steps:
            snapshots.append(
                IterationSnapshot(
                    iteration=t + 1,
                    population=wolves.copy(),
                    fitness=fit.copy(),
                    best_pos=alpha.copy(),
                    leaders=np.vstack([alpha, beta, delta]),
                    params={"a": float(a)},
                )
            )

        evaluated_wolves = wolves
        div_hist.append(_compute_diversity(wolves, lb, ub))
        new_wolves = np.zeros_like(wolves)
        for leader in (alpha, beta, delta):
            r1 = rng.random((n_agents, dim))
            r2 = rng.random((n_agents, dim))
            A = 2.0 * a * r1 - a
            C = 2.0 * r2
            D = np.abs(C * leader - wolves)
            new_wolves += leader - A * D

        wolves = new_wolves / 3.0

        best_hist.append(a_score)
        finite_fit = fit[np.isfinite(fit)]
        mean_hist.append(float(np.median(finite_fit)) if len(finite_fit) else a_score)
        pos_hist.append(alpha.copy())
        a_hist.append(a)

        if progress_cb and (t % max(1, max_iter // 50) == 0 or t == max_iter - 1):
            progress_cb(t + 1, max_iter)

    best_x = np.round(alpha).astype(float) if is_integer else alpha.copy()
    best_obj = float(objective_func(best_x)) if objective_func else float(a_score)
    is_feas = bool(feasible_func(best_x)) if feasible_func else True

    return OptimizationResult(
        algorithm="GWO",
        best_x=best_x,
        best_fitness=float(a_score),
        best_objective=best_obj,
        is_feasible=is_feas,
        elapsed_time=time.perf_counter() - t0,
        best_history=np.asarray(best_hist, dtype=float),
        mean_history=np.asarray(mean_hist, dtype=float),
        diversity_history=np.asarray(div_hist, dtype=float),
        best_pos_history=np.asarray(pos_hist, dtype=float),
        final_population=evaluated_wolves,
        param_history={"a (hệ số hội tụ)": np.asarray(a_hist, dtype=float)},
        snapshots=snapshots,
    )


def run_mvo(
    fitness_func: Callable[[np.ndarray], float],
    lb: np.ndarray,
    ub: np.ndarray,
    n_agents: int = 40,
    max_iter: int = 300,
    seed: Optional[int] = None,
    is_integer: bool = False,
    wep_min: float = 0.2,
    wep_max: float = 1.0,
    p: float = 6.0,
    objective_func: Optional[Callable[[np.ndarray], float]] = None,
    feasible_func: Optional[Callable[[np.ndarray], bool]] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    stop_flag: Optional[Callable[[], bool]] = None,
) -> OptimizationResult:
    """Thuật toán Multi-Verse Optimizer (MVO)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)
    dim = len(lb)

    if is_integer:
        universes = rng.integers(lb.astype(int), ub.astype(int) + 1, size=(n_agents, dim)).astype(float)
    else:
        universes = rng.uniform(lb, ub, size=(n_agents, dim))

    fitness = np.array([fitness_func(u) for u in universes], dtype=float)
    best_idx = int(np.argmin(fitness))
    best_universe = universes[best_idx].copy()
    best_fitness = float(fitness[best_idx])

    best_hist = []
    mean_hist = []
    div_hist = []
    pos_hist = []
    wep_hist = []
    tdr_hist = []
    snapshots: list[IterationSnapshot] = []
    steps = _snapshot_steps(max_iter)

    for l in range(1, max_iter + 1):
        if stop_flag and stop_flag():
            break

        wep = wep_min + l * ((wep_max - wep_min) / max(max_iter, 1))
        tdr = 1.0 - (l ** (1.0 / p)) / (max(max_iter, 1) ** (1.0 / p))

        sorted_idx = np.argsort(fitness)
        universes = universes[sorted_idx]
        fitness = fitness[sorted_idx]

        if fitness[0] < best_fitness:
            best_fitness = float(fitness[0])
            best_universe = universes[0].copy()

        f_min, f_max = float(fitness[0]), float(fitness[-1])
        norm_fit = (fitness - f_min) / (f_max - f_min + 1e-12)
        ni = 1.0 - norm_fit
        ni_sum = float(np.sum(ni))
        if ni_sum <= 1e-12 or not np.isfinite(ni_sum):
            probs = np.full(n_agents, 1.0 / n_agents)
        else:
            probs = ni / ni_sum

        new_universes = universes.copy()
        # Giữ lại vũ trụ tốt nhất (elitism nhẹ giống bản chuẩn MVO)
        for i in range(1, n_agents):
            # Trao đổi hố trắng / hố đen
            r1 = rng.random(dim)
            mask_wh = r1 < norm_fit[i]
            if np.any(mask_wh):
                wh_indices = rng.choice(n_agents, size=int(np.sum(mask_wh)), p=probs)
                new_universes[i, mask_wh] = universes[wh_indices, np.where(mask_wh)[0]]

            # Lỗ sâu (Wormhole) hướng về vũ trụ tốt nhất
            r2 = rng.random(dim)
            mask_wh_tunnel = r2 < wep
            if np.any(mask_wh_tunnel):
                n_m = int(np.sum(mask_wh_tunnel))
                idxs = np.where(mask_wh_tunnel)[0]
                r3 = rng.random(n_m)
                r4 = rng.random(n_m)
                step = tdr * ((ub[idxs] - lb[idxs]) * r4 + lb[idxs] * 0.0)
                signs = np.where(r3 < 0.5, 1.0, -1.0)
                new_universes[i, idxs] = best_universe[idxs] + signs * step

        universes = np.clip(new_universes, lb, ub)
        if is_integer:
            universes = np.round(universes)
        universes[0] = best_universe.copy()
        fitness = np.array([fitness_func(u) for u in universes], dtype=float)

        cur_best_idx = int(np.argmin(fitness))
        if fitness[cur_best_idx] < best_fitness:
            best_fitness = float(fitness[cur_best_idx])
            best_universe = universes[cur_best_idx].copy()

        # Ghi cùng quần thể đã đánh giá với đường hội tụ của vòng l.
        if l in steps:
            snapshots.append(
                IterationSnapshot(
                    iteration=l,
                    population=universes.copy(),
                    fitness=fitness.copy(),
                    best_pos=best_universe.copy(),
                    params={"WEP": float(wep), "TDR": float(tdr)},
                )
            )

        best_hist.append(best_fitness)
        finite_fit = fitness[np.isfinite(fitness)]
        mean_hist.append(float(np.median(finite_fit)) if len(finite_fit) else best_fitness)
        div_hist.append(_compute_diversity(universes, lb, ub))
        pos_hist.append(best_universe.copy())
        wep_hist.append(wep)
        tdr_hist.append(tdr)

        if progress_cb and (l % max(1, max_iter // 50) == 0 or l == max_iter):
            progress_cb(l, max_iter)

    best_x = np.round(best_universe).astype(float) if is_integer else best_universe.copy()
    best_obj = float(objective_func(best_x)) if objective_func else float(best_fitness)
    is_feas = bool(feasible_func(best_x)) if feasible_func else True

    return OptimizationResult(
        algorithm="MVO",
        best_x=best_x,
        best_fitness=float(best_fitness),
        best_objective=best_obj,
        is_feasible=is_feas,
        elapsed_time=time.perf_counter() - t0,
        best_history=np.asarray(best_hist, dtype=float),
        mean_history=np.asarray(mean_hist, dtype=float),
        diversity_history=np.asarray(div_hist, dtype=float),
        best_pos_history=np.asarray(pos_hist, dtype=float),
        final_population=np.clip(universes, lb, ub),
        param_history={
            "WEP (Xác suất lỗ sâu)": np.asarray(wep_hist, dtype=float),
            "TDR (Tốc độ dịch chuyển)": np.asarray(tdr_hist, dtype=float),
        },
        snapshots=snapshots,
    )


if __name__ == "__main__":
    from gui_app import GwoMvoApp
    GwoMvoApp().mainloop()
