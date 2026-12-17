"""
Module vẽ hình chi tiết và đồ thị phân tích cho project GWO - MVO.

Hỗ trợ 4 nhóm biểu đồ chất lượng cao (sẵn sàng xuất PNG 300 DPI cho báo cáo):
  1. Hình vẽ kỹ thuật / Mô hình trực quan riêng cho từng bài toán
     (Sphere 3D+Contour, Lò xo 3D+Bản vẽ kỹ thuật, Bộ đệm quang BSPCW,
      Bộ truyền bánh răng ăn khớp, Dầm hàn + Mặt cắt + Hệ số an toàn).
  2. Bảng điều khiển hội tụ 2x2 (Hội tụ, Độ đa dạng, Tham số điều khiển, Biến thiên nghiệm).
  3. Phân tích ràng buộc & So sánh biến thiết kế.
  4. Thống kê đa lần chạy (Dải hội tụ Mean ± Std & Boxplot).
"""
from __future__ import annotations

import numpy as np
import matplotlib.patches as patches
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerBase
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.path import Path
from matplotlib.transforms import Affine2D
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from algorithms import OptimizationResult
from problems import ProblemSpec

# Bảng màu học thuật rõ nét, tương phản tốt trên nền sáng
COLORS = {
    "GWO": "#205fc5",       # Xanh dương đậm
    "MVO": "#007967",       # Xanh ngọc
    "ref": "#967336",       # Mốc tham khảo
    "accent": "#ff7f0e",    # Cam (nhấn mạnh mối hàn / quỹ đạo)
    "dark": "#1e293b",
    "muted": "#64748b",
    "grid": "#e2e8f0",
    "ok": "#16a34a",
    "fail": "#dc2626",
}


def _style_ax(ax, title: str = "", xlabel: str = "", ylabel: str = ""):
    ax.set_facecolor("#ffffff")
    ax.grid(True, linestyle="--", alpha=0.45, color="#cbd5e1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold", color=COLORS["dark"], pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.5, color=COLORS["dark"])
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5, color=COLORS["dark"])
    ax.tick_params(labelsize=8.5, colors=COLORS["dark"])


def _pick_primary_result(results: dict[str, OptimizationResult], problem: ProblemSpec) -> OptimizationResult:
    if len(results) == 1:
        return next(iter(results.values()))
    # Ưu tiên nghiệm hợp lệ có fitness tốt hơn
    vals = list(results.values())
    feasible_vals = [r for r in vals if r.is_feasible]
    pool = feasible_vals if feasible_vals else vals
    return min(pool, key=lambda r: r.best_fitness)


def _display_curve(res: OptimizationResult, problem: ProblemSpec) -> np.ndarray:
    if problem.is_maximize:
        # best_history lưu -NDBP (hoặc +100 nếu vi phạm)
        return np.where(res.best_history < 50.0, -res.best_history, np.nan)
    return res.best_history


# ==============================================================================
# 1. HÌNH VẼ KỸ THUẬT / MÔ HÌNH TRỰC QUAN TỪNG BÀI TOÁN
# ==============================================================================
def draw_engineering_diagram(
    fig: Figure,
    problem: ProblemSpec,
    results: dict[str, OptimizationResult],
):
    fig.clear()
    fig.patch.set_facecolor("#f8fafc")
    primary = _pick_primary_result(results, problem)

    if problem.key == "sphere":
        _draw_sphere_diagram(fig, problem, results)
    elif problem.key == "spring":
        _draw_spring_diagram(fig, problem, primary, results)
    elif problem.key == "optical_buffer":
        _draw_optical_buffer_diagram(fig, problem, primary, results)
    elif problem.key == "gear_train":
        _draw_gear_train_diagram(fig, problem, primary, results)
    elif problem.key == "welded_beam":
        _draw_welded_beam_diagram(fig, problem, primary, results)

    fig.tight_layout(pad=1.8)


def _draw_sphere_diagram(fig: Figure, problem: ProblemSpec, results: dict[str, OptimizationResult]):
    # Trái: Mặt 3D hàm Sphere (chiếu lên x1, x2) + Quỹ đạo
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax3d.set_facecolor("#f8fafc")
    grid = np.linspace(-100, 100, 60)
    X, Y = np.meshgrid(grid, grid)
    Z = X ** 2 + Y ** 2
    ax3d.plot_surface(X, Y, Z, cmap="viridis", alpha=0.45, edgecolor="none")
    ax3d.plot_wireframe(X, Y, Z, rstride=8, cstride=8, color="#334155", alpha=0.18, linewidth=0.5)

    for algo, res in results.items():
        traj = res.best_pos_history[:, :2]
        zt = traj[:, 0] ** 2 + traj[:, 1] ** 2
        ax3d.plot(traj[:, 0], traj[:, 1], zt, color=COLORS[algo], lw=2.2, label=f"Quỹ đạo {algo}")
        ax3d.scatter([traj[-1, 0]], [traj[-1, 1]], [zt[-1]], color=COLORS[algo], s=60, edgecolors="white", zorder=6)

    ax3d.scatter([0], [0], [0], color=COLORS["ref"], marker="*", s=160, label="Cực tiểu (0, 0)")
    ax3d.set_title("Hàm Sphere và quỹ đạo", fontsize=11, fontweight="bold", color=COLORS["dark"])
    ax3d.set_xlabel("x₁", fontsize=9)
    ax3d.set_ylabel("x₂", fontsize=9)
    ax3d.set_zlabel("f(x₁, x₂)", fontsize=9)
    ax3d.legend(loc="upper right", fontsize=8.5)

    # Phải: Bản đồ đường đồng mức 2D + Quần thể cuối + Quỹ đạo
    ax2d = fig.add_subplot(1, 2, 2)
    levels = np.geomspace(1, 20000, 16)
    cf = ax2d.contourf(X, Y, Z, levels=levels, cmap="viridis", alpha=0.35)
    ax2d.contour(X, Y, Z, levels=levels, colors="#475569", alpha=0.35, linewidths=0.6)
    fig.colorbar(cf, ax=ax2d, fraction=0.046, pad=0.04, label="f(x₁, x₂)")

    for algo, res in results.items():
        traj = res.best_pos_history[:, :2]
        pop = res.final_population[:, :2]
        ax2d.scatter(pop[:, 0], pop[:, 1], color=COLORS[algo], alpha=0.45, s=26, label=f"Quần thể cuối {algo}")
        ax2d.plot(traj[:, 0], traj[:, 1], color=COLORS[algo], lw=2.0, linestyle="-")
        ax2d.scatter([traj[0, 0]], [traj[0, 1]], color=COLORS[algo], marker="s", s=45, label=f"Bắt đầu {algo}")
        ax2d.scatter([traj[-1, 0]], [traj[-1, 1]], color=COLORS[algo], marker="o", s=70, edgecolors="black", zorder=7)

    ax2d.scatter([0], [0], color=COLORS["ref"], marker="*", s=200, edgecolors="black", zorder=8, label="Cực tiểu (0, 0)")
    _style_ax(ax2d, "Phân bố quần thể trên mặt phẳng", "x₁", "x₂")
    ax2d.set_aspect("equal", adjustable="box")
    ax2d.legend(loc="upper right", fontsize=8)


def _draw_spring_diagram(
    fig: Figure,
    problem: ProblemSpec,
    primary: OptimizationResult,
    results: dict[str, OptimizationResult],
):
    d, D, N = primary.best_x
    total_coils = N + 2.0
    pitch = max(d * 2.2, 0.14)
    free_len = total_coils * pitch

    # Trái: Lò xo 3D vẽ đúng tỉ lệ (d, D, N)
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax3d.set_facecolor("#f8fafc")
    theta = np.linspace(0, 2 * np.pi * total_coils, 900)
    R = D / 2.0
    xs = R * np.cos(theta)
    ys = R * np.sin(theta)
    zs = (theta / (2 * np.pi)) * pitch

    # Vẽ thân dây lò xo với độ dày tỉ lệ với d
    lw = np.clip(d * 55.0, 2.5, 10.0)
    ax3d.plot(xs, ys, zs, color="#334155", lw=lw + 1.8, alpha=0.35)
    ax3d.plot(xs, ys, zs, color="#2563eb", lw=lw, solid_capstyle="round")

    # Đĩa chặn hai đầu
    phi = np.linspace(0, 2 * np.pi, 60)
    for z_end in (0.0, free_len):
        ax3d.plot((R + d / 2) * np.cos(phi), (R + d / 2) * np.sin(phi), np.full_like(phi, z_end),
                  color="#64748b", lw=1.4, linestyle="--")

    ax3d.set_title(
        f"Mô hình 3D Lò xo tối ưu ({primary.algorithm})\n"
        f"d = {d:.5f} in | D = {D:.5f} in | N = {N:.3f} vòng",
        fontsize=10.5, fontweight="bold", color=COLORS["dark"],
    )
    ax3d.set_xlabel("X (in)", fontsize=8.5)
    ax3d.set_ylabel("Y (in)", fontsize=8.5)
    ax3d.set_zlabel("Chiều dài (in)", fontsize=8.5)
    lim = max(R * 1.6, 0.35)
    ax3d.set_xlim(-lim, lim)
    ax3d.set_ylim(-lim, lim)

    # Phải: Bản vẽ kỹ thuật 2D mặt cắt & ghi kích thước
    ax = fig.add_subplot(1, 2, 2)
    ax.set_facecolor("#ffffff")
    n_vis = int(np.clip(round(N), 3, 14))
    y_positions = np.linspace(0.15, 0.85, n_vis)
    dy = (y_positions[1] - y_positions[0]) if n_vis > 1 else 0.1
    r_wire = min(0.032, dy * 0.36)
    x_left, x_right = 0.28, 0.72

    # Đường tâm
    ax.plot([0.5, 0.5], [0.05, 0.96], color="#94a3b8", linestyle="-.", lw=1.1)

    # Các đoạn dây nghiêng nối giữa mặt cắt trái và phải
    for idx in range(n_vis):
        y = y_positions[idx]
        if idx < n_vis - 1:
            ax.plot([x_left, x_right], [y, y_positions[idx + 1]], color="#93c5fd", lw=4.5, zorder=1)
        ax.plot([x_left, x_right], [y, y], color="#1d4ed8", lw=2.2, alpha=0.85, zorder=2)

    # Vòng tròn mặt cắt dây lò xo (trái & phải)
    for y in y_positions:
        for x_c in (x_left, x_right):
            c = patches.Circle((x_c, y), r_wire, facecolor="#3b82f6", edgecolor="#1e3a8a", lw=1.4, zorder=4)
            ax.add_patch(c)

    # Đế chặn trên & dưới + mũi tên lực nén P
    ax.add_patch(patches.Rectangle((0.18, 0.08), 0.64, 0.035, facecolor="#cbd5e1", edgecolor="#475569", hatch="///"))
    ax.add_patch(patches.Rectangle((0.18, 0.885), 0.64, 0.035, facecolor="#cbd5e1", edgecolor="#475569"))
    ax.annotate("", xy=(0.5, 0.92), xytext=(0.5, 0.995),
                arrowprops=dict(arrowstyle="-|>", color="#dc2626", lw=2.4))
    ax.text(0.69, 0.98, "Lực nén F", color="#dc2626", fontsize=9.5, fontweight="bold")

    # Kích thước D (đường kính trung bình)
    ax.annotate("", xy=(x_left, 0.03), xytext=(x_right, 0.03),
                arrowprops=dict(arrowstyle="<->", color="#0f172a", lw=1.4))
    ax.text(0.5, -0.024, f"D = {D:.5f} in (ĐK trung bình)", ha="center", fontsize=8.8, fontweight="bold")

    # Kích thước d (đường kính dây)
    y_mid = y_positions[n_vis // 2]
    ax.annotate(f"d = {d:.5f} in", xy=(x_left - r_wire, y_mid), xytext=(0.01, y_mid + 0.06),
                arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
                fontsize=8.8, fontweight="bold", color="#dc2626")

    # Kích thước đường kính ngoài D + d
    ax.annotate("", xy=(x_left - r_wire, 0.945), xytext=(x_right + r_wire, 0.945),
                arrowprops=dict(arrowstyle="<->", color="#0369a1", lw=1.2))
    ax.text(0.05, 0.968, f"D+d = {D + d:.4f} ≤ 1.5", fontsize=8.2, color="#0369a1", fontweight="bold")

    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(-0.065, 1.06)
    ax.axis("off")
    ax.set_title("Mặt cắt và kích thước", fontsize=11, fontweight="bold", color=COLORS["dark"])


def _draw_optical_buffer_diagram(
    fig: Figure,
    problem: ProblemSpec,
    primary: OptimizationResult,
    results: dict[str, OptimizationResult],
):
    x = primary.best_x
    radii = x[:5]  # R1..R5
    l_val, w_h, w_l = x[5], x[6], x[7]

    # Trái: Sơ đồ cấu trúc tinh thể quang tử BSPCW (lưới lục giác)
    ax = fig.add_subplot(1, 2, 1)
    ax.set_facecolor("#e0f2fe")  # Nền silicon slab
    n_cols = 11
    row_colors = ["#ef4444", "#f97316", "#eab308", "#22c55e", "#0ea5e9"]
    dy = np.sqrt(3) / 2.0
    core_half = 0.65 + 0.45 * w_l

    # Vẽ vùng lõi dẫn sóng ở giữa
    ax.add_patch(patches.Rectangle((-0.6, -core_half), n_cols + 0.2, 2 * core_half,
                                   facecolor="#fef9c3", edgecolor="#ca8a04", linestyle="--", lw=1.2, alpha=0.85))

    # Vẽ 5 hàng lỗ khí đối xứng trên và dưới lõi (bán kính R1..R5)
    for row_idx in range(5):
        r = max(float(radii[row_idx]), 0.04)
        y_off = core_half + (row_idx + 0.55) * dy
        x_shift = 0.5 if row_idx % 2 == 1 else 0.0
        for col in range(n_cols):
            cx = col + x_shift
            for sign in (-1, 1):
                hole = patches.Circle((cx, sign * y_off), r, facecolor="#ffffff",
                                      edgecolor=row_colors[row_idx], lw=1.6, zorder=3)
                ax.add_patch(hole)
        ax.text(n_cols + 0.15, y_off, f"R{row_idx + 1}={radii[row_idx]:.3f}a",
                va="center", fontsize=8.2, fontweight="bold", color=row_colors[row_idx])

    # Vẽ khe biến điệu bên trong lõi theo w_h và l
    slot_len = max(l_val * 2.5, 0.35)
    slot_h = max(w_h * 0.7, 0.08)
    for sx in (2.5, 6.5):
        ax.add_patch(patches.Rectangle((sx, -slot_h / 2), slot_len, slot_h,
                                       facecolor="#ffffff", edgecolor="#7c3aed", lw=1.6, zorder=4))

    # Mũi tên truyền ánh sáng
    ax.annotate("", xy=(n_cols - 0.5, 0), xytext=(0.1, 0),
                arrowprops=dict(arrowstyle="-|>", color="#dc2626", lw=2.2, linestyle="-"))
    ax.text(n_cols / 2, 0.18, f"Truyền ánh sáng (NDBP = {primary.best_objective:.4f})",
            ha="center", fontsize=8.8, fontweight="bold", color="#b91c1c",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#ffffff", alpha=0.85, edgecolor="none"))

    ax.set_xlim(-0.7, n_cols + 2.3)
    ax.set_ylim(-(core_half + 5.3 * dy), core_half + 5.3 * dy)
    ax.set_aspect("equal", adjustable="box")
    _style_ax(ax, f"Cấu trúc tinh thể quang tử BSPCW ({primary.algorithm})", "Trục truyền sóng (x / a)", "Trục ngang (y / a)")

    # Phải: So sánh 8 tham số tìm được với thiết kế Bảng 12 bài báo
    ax2 = fig.add_subplot(1, 2, 2)
    idx = np.arange(len(problem.var_names))
    n_series = len(results) + 1
    width = 0.78 / n_series
    offset = -0.39 + width / 2

    for k, res in results.items():
        ax2.bar(idx + offset, res.best_x, width=width, label=f"{k} (NDBP={res.best_objective:.4f})",
                color=COLORS[k], alpha=0.88)
        offset += width

    if problem.ref_x is not None:
        ax2.bar(idx + offset, problem.ref_x, width=width, label="Bài báo (Bảng 12)",
                color=COLORS["ref"], alpha=0.82, hatch="//")

    ax2.set_xticks(idx)
    ax2.set_xticklabels(problem.var_names, rotation=25, ha="right")
    _style_ax(ax2, "Tám tham số hình học", "Tham số chuẩn hóa theo hằng số mạng a", "Giá trị")
    ax2.legend(fontsize=8.5)


def _draw_single_gear(ax, cx: float, cy: float, pitch_r: float, n_teeth: int, color: str, label: str):
    """Vẽ một bánh răng có răng thực tế theo số răng n_teeth."""
    n_pts = n_teeth * 8
    angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    addendum = max(pitch_r * 0.085, 0.045)
    dedendum = addendum * 1.15
    tooth_wave = np.sign(np.sin(n_teeth * angles))
    radii = pitch_r + np.where(tooth_wave > 0, addendum, -dedendum)
    xs = cx + radii * np.cos(angles)
    ys = cy + radii * np.sin(angles)
    xs = np.append(xs, xs[0])
    ys = np.append(ys, ys[0])

    ax.fill(xs, ys, facecolor=color, alpha=0.25, edgecolor=color, lw=1.4, zorder=3)
    # Vòng chia (pitch circle)
    pitch = patches.Circle((cx, cy), pitch_r, fill=False, edgecolor=color, linestyle="--", lw=1.2, zorder=4)
    ax.add_patch(pitch)
    # Trục tâm
    hub = patches.Circle((cx, cy), max(pitch_r * 0.16, 0.08), facecolor="#ffffff", edgecolor="#334155", lw=1.6, zorder=5)
    ax.add_patch(hub)
    ax.text(cx, cy, label, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0f172a", zorder=6)


def _draw_gear_train_diagram(
    fig: Figure,
    problem: ProblemSpec,
    primary: OptimizationResult,
    results: dict[str, OptimizationResult],
):
    nA, nB, nC, nD = np.round(primary.best_x).astype(int)
    ratio = (nB * nC) / (nA * nD)
    target = 1.0 / 6.931
    rel_err = abs(ratio - target) / target * 100.0

    # Trái: Sơ đồ 4 bánh răng ăn khớp theo tỉ lệ số răng
    ax = fig.add_subplot(1, 2, 1)
    scale = 0.028
    rA, rB, rC, rD = nA * scale, nB * scale, nC * scale, nD * scale

    # Bánh A ăn khớp với B; B và C đồng trục (hoặc nối trục); C ăn khớp với D
    cA = (0.0, 0.0)
    cB = (rA + rB, 0.0)
    cC = (rA + rB, 0.0)  # Đồng trục với B
    cD = (rA + rB + rC + rD, 0.0)

    _draw_single_gear(ax, cA[0], cA[1], rA, nA, "#2563eb", "A")
    _draw_single_gear(ax, cB[0], cB[1], rB, nB, "#ea580c", "")
    _draw_single_gear(ax, cC[0], cC[1], rC, nC, "#16a34a", "")
    _draw_single_gear(ax, cD[0], cD[1], rD, nD, "#9333ea", "D")

    extent = max(rA, rB, rC, rD)
    for sign, radius, label, color in [(1, rB, f"B · {nB} răng", "#bc520c"),
                                        (-1, rC, f"C · {nC} răng", "#08754c")]:
        ax.annotate(label, xy=(cB[0], sign*radius), xytext=(cB[0], sign*(extent+.78)),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.4),
                    ha="center", va="center", fontsize=9, fontweight="bold", color=color)
    ax.plot([cA[0], cD[0]], [0, 0], color="#94a3b8", linestyle=":", lw=1.1, zorder=1)
    ax.set_xlim(-rA-.5, cD[0]+rD+.5)
    ax.set_ylim(-extent-2.8, extent+1.3)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title("Bộ truyền bánh răng · B và C đồng trục", fontsize=10, fontweight="bold", color=COLORS["dark"])
    ax.text(.5, .03, f"Tỉ số truyền   {ratio:.7f}\nMục tiêu   {target:.7f}    ·    Sai số   {rel_err:.5f}%",
            transform=ax.transAxes, ha="center", va="bottom", linespacing=1.5,
            fontsize=8.7, weight="bold", color=COLORS["dark"])

    # Phải: Biểu đồ số răng & so sánh GWO vs MVO vs Bài báo
    ax2 = fig.add_subplot(1, 2, 2)
    labels = ["nA", "nB", "nC", "nD"]
    idx = np.arange(4)
    n_series = len(results) + 1
    w = 0.75 / n_series
    off = -0.375 + w / 2

    for k, res in results.items():
        vals = np.round(res.best_x).astype(int)
        bars = ax2.bar(idx + off, vals, width=w, label=f"{k} (err={res.best_objective:.2e})", color=COLORS[k], alpha=0.88)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.8, str(v), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        off += w

    if problem.ref_x is not None:
        bars = ax2.bar(idx + off, problem.ref_x, width=w, label="Tham khảo (43,16,19,49)", color=COLORS["ref"], alpha=0.75, hatch="//")
        for b, v in zip(bars, problem.ref_x):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.8, str(int(v)), ha="center", va="bottom", fontsize=8, color=COLORS["ref"])

    ax2.axhline(12, color="#94a3b8", linestyle="--", lw=1.0, label="Biên [12, 60]")
    ax2.axhline(60, color="#94a3b8", linestyle="--", lw=1.0)
    ax2.set_xticks(idx)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 86)
    _style_ax(ax2, "Số răng từng bánh", "Bánh răng", "Số răng")
    ax2.legend(fontsize=8.2, loc="upper right")


def _draw_welded_beam_diagram(
    fig: Figure,
    problem: ProblemSpec,
    primary: OptimizationResult,
    results: dict[str, OptimizationResult],
):
    h, l, t, b = primary.best_x
    L = 14.0

    # Trái: Bản vẽ kỹ thuật dầm công-xôn hàn (mặt đứng)
    ax = fig.add_subplot(1, 2, 1)
    ax.set_facecolor("#ffffff")

    # Tường ngàm bên trái
    wall_w = 2.6
    wall_h = max(t * 2.0, 14.0)
    ax.add_patch(patches.Rectangle((-wall_w, -wall_h * 0.4), wall_w, wall_h,
                                   facecolor="#cbd5e1", edgecolor="#334155", hatch="///", lw=1.5))

    # Thanh dầm chính (từ x = 0 đến x = l + L)
    # Tỉ lệ hóa trực quan để luôn đẹp mắt nhưng vẫn phản ánh đúng kích thước
    beam_len = l + L
    beam_y0 = 0.0
    ax.add_patch(patches.Rectangle((0.0, beam_y0), beam_len, t,
                                   facecolor="#dbeafe", edgecolor="#1e40af", lw=1.8, zorder=3))

    # Mối hàn trên & dưới (chiều dài l, bề dày h — phóng nhẹ nếu quá mỏng để dễ nhìn)
    h_vis = max(h * 2.2, 0.55)
    weld_top = patches.Polygon([[0, t], [l, t], [0, t + h_vis]], closed=True,
                               facecolor="#f97316", edgecolor="#9a3412", lw=1.5, zorder=4)
    weld_bot = patches.Polygon([[0, 0], [l, 0], [0, -h_vis]], closed=True,
                               facecolor="#f97316", edgecolor="#9a3412", lw=1.5, zorder=4)
    ax.add_patch(weld_top)
    ax.add_patch(weld_bot)

    # Đường phân tách đoạn hàn (l) và đoạn công-xôn (L=14)
    ax.plot([l, l], [-h_vis - 1.2, t + h_vis + 1.2], color="#64748b", linestyle="--", lw=1.0)

    # Mũi tên lực tập trung P = 6000 lb tại đầu tự do
    ax.annotate("", xy=(beam_len, t), xytext=(beam_len, t + 3.4),
                arrowprops=dict(arrowstyle="-|>", color="#dc2626", lw=2.6))
    ax.text(beam_len - 0.3, t + 3.6, "P = 6000 lb", ha="right", color="#dc2626", fontsize=9.5, fontweight="bold")

    # Ghi kích thước l và L
    y_dim = -h_vis - 1.6
    ax.annotate("", xy=(0, y_dim), xytext=(l, y_dim), arrowprops=dict(arrowstyle="<->", color="#9a3412", lw=1.3))
    ax.text(l / 2, y_dim - 0.9, f"l = {l:.3f} in", ha="center", fontsize=8.5, fontweight="bold", color="#9a3412")
    ax.annotate("", xy=(l, y_dim), xytext=(beam_len, y_dim), arrowprops=dict(arrowstyle="<->", color="#0f172a", lw=1.3))
    ax.text(l + L / 2, y_dim - 0.9, "L = 14.0 in", ha="center", fontsize=8.5, fontweight="bold", color="#0f172a")

    # Ghi kích thước t và h
    ax.annotate("", xy=(beam_len + 0.9, 0), xytext=(beam_len + 0.9, t),
                arrowprops=dict(arrowstyle="<->", color="#1e40af", lw=1.3))
    ax.text(beam_len + 1.25, t / 2, f"t = {t:.3f} in", va="center", fontsize=8.5, fontweight="bold", color="#1e40af")
    ax.annotate(f"Mối hàn h = {h:.4f} in", xy=(l * 0.35, t + h_vis * 0.55), xytext=(l + 2.0, t + 2.3),
                arrowprops=dict(arrowstyle="->", color="#c2410c", lw=1.3),
                fontsize=8.6, fontweight="bold", color="#c2410c")

    ax.text(
        l + 1.0, t * 0.5,
        f"Chi phí = ${primary.best_objective:.5f}\nb = {b:.4f} in\n({'HỢP LỆ' if primary.is_feasible else 'VI PHẠM'})",
        va="center", fontsize=8.6, fontweight="bold", color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", alpha=0.88, edgecolor="#93c5fd"),
    )

    ax.set_xlim(-wall_w - 0.6, beam_len + 4.8)
    ax.set_ylim(-h_vis - 3.6, t + 4.8)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title(f"Kết cấu dầm hàn ({primary.algorithm})", fontsize=11, fontweight="bold", color=COLORS["dark"])

    # Phải: Tỉ lệ sử dụng tải / ứng suất so với giới hạn cho phép (%)
    ax2 = fig.add_subplot(1, 2, 2)
    g = problem.constraints_fn(primary.best_x)
    # Tính tỉ lệ % sử dụng cho 4 chỉ tiêu vật lý chính
    P = 6000.0
    tau_max, sigma_max, delta_max = 13600.0, 30000.0, 0.25
    tau = g[0] + tau_max
    sigma = g[1] + sigma_max
    delta = g[4] + delta_max
    Pc = P - g[5]
    ratios = [
        tau / tau_max * 100.0,
        sigma / sigma_max * 100.0,
        delta / delta_max * 100.0,
        (P / max(Pc, 1e-6)) * 100.0,
        (primary.best_objective / 5.0) * 100.0,
    ]
    metric_names = [
        f"Ứng suất cắt τ\n({tau:.0f} / {tau_max:.0f} psi)",
        f"Ứng suất uốn σ\n({sigma:.0f} / {sigma_max:.0f} psi)",
        f"Độ võng δ\n({delta:.4f} / {delta_max:.2f} in)",
        f"Tải / Tải oằn (P/Pc)\n({P:.0f} / {Pc:.0f} lb)",
        f"Chi phí (USD)\n({primary.best_objective:.4f} / 5.0)",
    ]
    y_pos = np.arange(len(metric_names))
    bar_colors = [COLORS["fail"] if r > 100.001 else ("#f59e0b" if r > 90.0 else COLORS["ok"]) for r in ratios]
    bars = ax2.barh(y_pos, ratios, color=bar_colors, alpha=0.85, height=0.58)
    ax2.axvline(100.0, color="#dc2626", linestyle="--", lw=1.6, label="Giới hạn cho phép (100%)")

    for bar, r in zip(bars, ratios):
        ax2.text(min(r + 1.8, max(ratios) * 1.05), bar.get_y() + bar.get_height() / 2,
                 f"{r:.1f}%", va="center", fontsize=8.5, fontweight="bold", color=COLORS["dark"])

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(metric_names, fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(125.0, max(ratios) * 1.25))
    _style_ax(ax2, "Giới hạn cơ học và chi phí", "Tỉ lệ so với giới hạn (%)")
    ax2.legend(loc="lower right", fontsize=8.3)


# ==============================================================================
# 2. BẢNG ĐIỀU KHIỂN HỘI TỤ 2x2
# ==============================================================================
def draw_convergence_dashboard(
    fig: Figure,
    problem: ProblemSpec,
    results: dict[str, OptimizationResult],
):
    fig.clear()
    fig.patch.set_facecolor("#f8fafc")

    # (0, 0) Đường cong hội tụ
    ax1 = fig.add_subplot(2, 2, 1)
    use_log = not problem.is_maximize
    for algo, res in results.items():
        curve = _display_curve(res, problem)
        iters = np.arange(1, len(curve) + 1)
        if np.any(curve <= 0) or np.all(np.isnan(curve)):
            use_log = False
        ax1.plot(iters, curve, color=COLORS[algo], lw=2.2, label=f"{algo} (Tốt nhất: {res.best_objective:.4g})")

    if problem.ref_value is not None and (problem.ref_value > 0 or not use_log):
        ax1.axhline(problem.ref_value, color=COLORS["ref"], linestyle="--", lw=1.4, label=problem.ref_label)

    if use_log:
        ax1.set_yscale("log")
    _style_ax(ax1, "Đường cong hội tụ hàm mục tiêu", "Vòng lặp", problem.objective_label + (" (log)" if use_log else ""))
    ax1.legend(fontsize=8.2)

    # (0, 1) Độ đa dạng quần thể
    ax2 = fig.add_subplot(2, 2, 2)
    for algo, res in results.items():
        iters = np.arange(1, len(res.diversity_history) + 1)
        ax2.plot(iters, res.diversity_history, color=COLORS[algo], lw=2.0, label=f"Đa dạng {algo}")
    _style_ax(ax2, "Độ đa dạng quần thể", "Vòng lặp", "Độ đa dạng chuẩn hóa")
    ax2.legend(fontsize=8.2)

    # (1, 0) Tham số điều khiển của thuật toán
    ax3 = fig.add_subplot(2, 2, 3)
    linestyles = ["-", "--", ":"]
    ls_idx = 0
    for algo, res in results.items():
        for pname, pvals in res.param_history.items():
            iters = np.arange(1, len(pvals) + 1)
            ax3.plot(iters, pvals, lw=2.0, linestyle=linestyles[ls_idx % len(linestyles)],
                     label=f"[{algo}] {pname}")
            ls_idx += 1
    _style_ax(ax3, "Tham số điều khiển", "Vòng lặp", "Giá trị tham số")
    ax3.legend(fontsize=8.0)

    # (1, 1) Quỹ đạo biến thiết kế chuẩn hóa [0, 1] của thuật toán chính
    ax4 = fig.add_subplot(2, 2, 4)
    primary = _pick_primary_result(results, problem)
    span = np.maximum(problem.ub - problem.lb, 1e-12)
    norm_traj = (primary.best_pos_history - problem.lb) / span
    iters = np.arange(1, len(norm_traj) + 1)
    max_vars = min(problem.dim, 8)
    for j in range(max_vars):
        ax4.plot(iters, norm_traj[:, j], lw=1.6, label=problem.var_names[j].split()[0])
    _style_ax(
        ax4,
        f"Biến chuẩn hóa [{primary.algorithm}]" + (f" (top {max_vars})" if problem.dim > max_vars else ""),
        "Vòng lặp",
        "Vị trí chuẩn hóa",
    )
    ax4.set_ylim(-0.05, 1.05)
    ax4.legend(fontsize=7.6, ncol=min(max_vars,4), loc="upper right")

    fig.tight_layout(pad=1.6)


# ==============================================================================
# 3. PHÂN TÍCH RÀNG BUỘC & SO SÁNH BIẾN THIẾT KẾ
# ==============================================================================
def draw_constraints_and_variables(
    fig: Figure,
    problem: ProblemSpec,
    results: dict[str, OptimizationResult],
):
    fig.clear()
    fig.patch.set_facecolor("#f8fafc")
    primary = _pick_primary_result(results, problem)

    # Trái: Biểu đồ ràng buộc (hoặc sai số từng chiều nếu không có ràng buộc)
    ax1 = fig.add_subplot(1, 2, 1)
    if problem.constraints_fn is not None:
        g_vals = problem.constraints_fn(primary.best_x)
        # Dùng hàm nén signed log1p để các ràng buộc khác thang đo đều nhìn rõ
        signed_disp = np.sign(g_vals) * np.log1p(np.abs(g_vals))
        y_pos = np.arange(len(g_vals))
        bar_cols = [COLORS["ok"] if gv <= 1e-6 else COLORS["fail"] for gv in g_vals]
        bars = ax1.barh(y_pos, signed_disp, color=bar_cols, alpha=0.85, height=0.55)
        ax1.axvline(0.0, color="#0f172a", lw=1.5, linestyle="--")

        for bar, gv, sd in zip(bars, g_vals, signed_disp):
            # Đặt chữ phía đối diện thanh để không đè lên nhãn các ràng buộc.
            status = "Đạt" if gv <= 1e-6 else "Vi phạm"
            ax1.annotate(f"{gv:+.2e}  {status}", xy=(0, bar.get_y()+bar.get_height()/2),
                         xytext=(5 if sd<=0 else -5,0), textcoords="offset points",
                         va="center", ha="left" if sd<=0 else "right", fontsize=8, color=COLORS["dark"])

        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(problem.constraint_names, fontsize=8.5)
        ax1.invert_yaxis()
        lim = max(1.0, float(np.max(np.abs(signed_disp))) * 1.45)
        ax1.set_xlim(-lim, lim)
        _style_ax(ax1, f"Ràng buộc ({primary.algorithm})", "Thang log có dấu")
    else:
        # Không có ràng buộc -> Vẽ sai số |x_i| hoặc phân bố giá trị từng chiều
        n_show = min(problem.dim, 15)
        idx = np.arange(n_show)
        for algo, res in results.items():
            vals = np.abs(res.best_x[:n_show])
            ax1.plot(idx + 1, vals, marker="o", lw=1.8, color=COLORS[algo], label=algo)
        if problem.key == "sphere":
            ax1.set_yscale("log")
        _style_ax(ax1, f"Độ lớn của {n_show} biến đầu", "Chỉ số biến", "|x_i|")
        ax1.legend(fontsize=8.5)

    # Phải: Vị trí các biến thiết kế trong miền [lb, ub] (so sánh GWO, MVO, Bài báo)
    ax2 = fig.add_subplot(1, 2, 2)
    n_show = min(problem.dim, 12)
    idx = np.arange(n_show)
    span = np.maximum(problem.ub[:n_show] - problem.lb[:n_show], 1e-12)
    n_series = len(results) + (1 if problem.ref_x is not None else 0)
    w = 0.78 / max(n_series, 1)
    off = -0.39 + w / 2

    for algo, res in results.items():
        norm_v = (res.best_x[:n_show] - problem.lb[:n_show]) / span * 100.0
        ax2.bar(idx + off, norm_v, width=w, color=COLORS[algo], alpha=0.88, label=algo)
        off += w

    if problem.ref_x is not None:
        norm_ref = (problem.ref_x[:n_show] - problem.lb[:n_show]) / span * 100.0
        ax2.bar(idx + off, norm_ref, width=w, color=COLORS["ref"], alpha=0.72, hatch="//", label="Tham khảo")

    ax2.set_xticks(idx)
    ax2.set_xticklabels([n.split()[0] for n in problem.var_names[:n_show]], rotation=25, ha="right")
    ax2.set_ylim(0, 112)
    _style_ax(ax2, "Vị trí trong miền tìm kiếm", "Biến thiết kế", "% trong khoảng [lb, ub]")
    ax2.legend(fontsize=8.5)

    fig.tight_layout(pad=1.6)


# ==============================================================================
# 4. THỐNG KÊ ĐA LẦN CHẠY (MEAN ± STD & BOXPLOT)
# ==============================================================================
def draw_statistics_figure(
    fig: Figure,
    problem: ProblemSpec,
    multi_results: dict[str, list[OptimizationResult]],
):
    fig.clear()
    fig.patch.set_facecolor("#f8fafc")

    n_runs = max(len(v) for v in multi_results.values())
    if n_runs < 2:
        ax = fig.add_subplot(1, 1, 1)
        ax.set_facecolor("#ffffff")
        ax.axis("off")
        ax.text(
            0.5, 0.55,
            "Chưa có thống kê nhiều lần chạy\n\nĐặt số lần chạy từ 2 trở lên, sau đó nhấn Chạy tối ưu.",
            ha="center", va="center", fontsize=11, color=COLORS["dark"],
            bbox=dict(boxstyle="round,pad=0.8", facecolor="#eff6ff", edgecolor="#93c5fd", lw=1.4),
        )
        fig.tight_layout()
        return

    # Trái: Dải hội tụ Mean ± Std qua N lần chạy
    ax1 = fig.add_subplot(1, 2, 1)
    use_log = not problem.is_maximize
    for algo, runs in multi_results.items():
        min_len = min(len(r.best_history) for r in runs)
        mat = np.array([_display_curve(r, problem)[:min_len] for r in runs], dtype=float)
        mean_c = np.nanmean(mat, axis=0)
        std_c = np.nanstd(mat, axis=0)
        iters = np.arange(1, min_len + 1)

        if np.any(mean_c <= 0) or np.all(np.isnan(mean_c)):
            use_log = False
        ax1.plot(iters, mean_c, color=COLORS[algo], lw=2.2, label=f"{algo} (TB {len(runs)} lần)")
        low = mean_c - std_c
        if use_log:
            low = np.maximum(low, mean_c * 0.15)
        ax1.fill_between(iters, low, mean_c + std_c, color=COLORS[algo], alpha=0.18)

    if use_log:
        ax1.set_yscale("log")
    _style_ax(ax1, f"Trung bình ± độ lệch chuẩn ({n_runs} lần chạy)", "Vòng lặp", problem.objective_label)
    ax1.legend(fontsize=8.5)

    # Phải: Boxplot + Jitter điểm thực tế
    ax2 = fig.add_subplot(1, 2, 2)
    labels = []
    data = []
    colors_list = []
    for algo, runs in multi_results.items():
        vals = [r.best_objective for r in runs if r.is_feasible]
        if not vals:
            vals = [r.best_objective for r in runs]
        labels.append(f"{algo}\n(Hợp lệ: {sum(r.is_feasible for r in runs)}/{len(runs)})")
        data.append(vals)
        colors_list.append(COLORS[algo])

    bp = ax2.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.45,
                     medianprops=dict(color="#0f172a", lw=2.0))
    for patch, c in zip(bp["boxes"], colors_list):
        patch.set_facecolor(c)
        patch.set_alpha(0.32)
        patch.set_edgecolor(c)
        patch.set_linewidth(1.5)

    rng = np.random.default_rng(0)
    for i, (vals, c) in enumerate(zip(data, colors_list), start=1):
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        ax2.scatter(np.full(len(vals), i) + jitter, vals, color=c, s=28, alpha=0.8, zorder=4)
        ax2.text(
            i, np.max(vals),
            f"Best: {np.min(vals) if not problem.is_maximize else np.max(vals):.4g}\n"
            f"Mean: {np.mean(vals):.4g}\nStd: {np.std(vals):.2e}",
            ha="center", va="bottom", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor=c, alpha=0.9),
        )

    ax2.margins(y=.23)
    _style_ax(ax2, f"Phân bố kết quả Boxplot ({n_runs} lần chạy)", "Thuật toán", problem.objective_label)
    fig.tight_layout(pad=1.6)


# ==============================================================================
# 5. Mô phỏng từ các trạng thái đã đánh giá

def _symmetric_path(half):
    """Khép kín đường viền đối xứng quanh sống mũi."""
    side = np.array(half, dtype=float)
    return Path(np.vstack((side, side[-2::-1] * [-1, 1])))


WOLF = _symmetric_path(
    [
        (0, 0.72),
        (0.17, 0.69),
        (0.31, 0.64),
        (0.54, 0.94),
        (0.62, 0.98),
        (0.68, 0.90),
        (0.74, 0.62),
        (0.70, 0.32),
        (0.88, 0.07),
        (0.79, 0.09),
        (1, -0.24),
        (0.84, -0.20),
        (0.97, -0.47),
        (0.73, -0.40),
        (0.78, -0.60),
        (0.52, -0.52),
        (0.53, -0.70),
        (0.33, -0.66),
        (0.24, -0.88),
        (0.13, -0.96),
        (0, -0.98),
    ]
)
WOLF_MASK = _symmetric_path(
    [
        (0, -0.10),
        (0.14, -0.34),
        (0.42, -0.22),
        (0.78, 0.01),
        (0.65, -0.22),
        (0.76, -0.23),
        (0.48, -0.44),
        (0.52, -0.52),
        (0.30, -0.50),
        (0.23, -0.70),
        (0.12, -0.79),
        (0, -0.76),
    ]
)
WOLF_NOSE = _symmetric_path([(0, -0.45), (0.16, -0.47), (0.185, -0.53), (0.13, -0.64), (0, -0.70)])
WOLF_EYE = [(0.13, -0.075), (0.46, 0.064), (0.39, -0.08), (0.28, -0.14), (0.18, -0.127)]
WOLF_EYES = Path.make_compound_path(
    *[Path(np.array(WOLF_EYE + [WOLF_EYE[0]]) * [side, 1]) for side in (-1, 1)]
)


def draw_grey_wolf(ax):
    """Vẽ đầu sói xám bằng các mảng màu đối xứng."""
    dark, slate, grey, silver, snow = "#192738", "#35465a", "#647588", "#a2b0bc", "#eef3f6"

    def layer(points, color):
        ax.add_patch(patches.Polygon(points, facecolor=color, edgecolor="none"))

    def pair(points, color):
        for sign in (-1, 1):
            layer(np.array(points) * [sign, 1], color)

    layer(WOLF.vertices, dark)
    # Tai ngắn, trán rộng và các lớp lông ở hai bên má.
    pair([(0.30, 0.54), (0.57, 0.87), (0.61, 0.90), (0.68, 0.60), (0.64, 0.26)], silver)
    pair([(0.38, 0.51), (0.58, 0.78), (0.62, 0.56), (0.59, 0.28)], slate)
    pair([(0.44, 0.47), (0.57, 0.68), (0.55, 0.49), (0.60, 0.53), (0.56, 0.31)], grey)
    layer(
        _symmetric_path(
            [
                (0, 0.67),
                (0.23, 0.61),
                (0.50, 0.47),
                (0.76, 0.14),
                (0.66, 0.17),
                (0.87, -0.15),
                (0.70, -0.10),
                (0.84, -0.37),
                (0.61, -0.30),
                (0.65, -0.49),
                (0.42, -0.42),
                (0.45, -0.62),
                (0.16, -0.53),
                (0, -0.84),
            ]
        ).vertices,
        grey,
    )
    pair(
        [
            (0.09, 0.61),
            (0.32, 0.51),
            (0.56, 0.28),
            (0.47, 0.32),
            (0.69, 0.09),
            (0.52, 0.13),
            (0.60, 0.0),
            (0.24, -0.02),
            (0.17, 0.33),
        ],
        silver,
    )
    layer(
        _symmetric_path(
            [
                (0, 0.67),
                (0.18, 0.58),
                (0.31, 0.40),
                (0.23, 0.43),
                (0.38, 0.21),
                (0.26, 0.24),
                (0.13, 0.07),
                (0.18, -0.29),
                (0, -0.5),
            ]
        ).vertices,
        slate,
    )
    pair([(0.0, 0.55), (0.13, 0.33), (0.06, 0.38), (0.12, 0.17), (0, 0.03)], grey)
    layer(WOLF_MASK.vertices, snow)
    pair(
        [(0.30, -0.31), (0.65, -0.11), (0.42, -0.33), (0.51, -0.32), (0.28, -0.50), (0.24, -0.63)],
        "#c9d3dc",
    )
    pair([(0.075, 0.06), (0.36, 0.18), (0.50, 0.15), (0.23, 0.055), (0.13, -0.01)], snow)
    pair(
        [
            (0.10, 0.0),
            (0.31, 0.06),
            (0.57, 0.11),
            (0.44, -0.035),
            (0.55, -0.01),
            (0.30, -0.19),
            (0.19, -0.17),
            (0.13, -0.29),
        ],
        slate,
    )
    pair(WOLF_EYE, "#101c2b")
    pair([(0.20, -0.071), (0.38, 0.008), (0.35, -0.061), (0.28, -0.10)], "#ffc65d")
    for sign in (-1, 1):
        ax.add_patch(patches.Circle((sign * 0.29, -0.048), 0.032, facecolor=dark))
        ax.add_patch(patches.Circle((sign * 0.30, -0.033), 0.011, facecolor="white"))
    # Mõm sáng màu, mũi và hàm dưới.
    layer(
        _symmetric_path(
            [(0, 0.05), (0.10, -0.12), (0.16, -0.34), (0.25, -0.47), (0.15, -0.48), (0, -0.63)]
        ).vertices,
        silver,
    )
    layer(_symmetric_path([(0, -0.72), (0.21, -0.76), (0.14, -0.875), (0, -0.90)]).vertices, silver)
    layer(
        _symmetric_path(
            [(0, -0.60), (0.025, -0.71), (0.135, -0.756), (0.25, -0.704), (0.16, -0.81), (0, -0.774)]
        ).vertices,
        dark,
    )
    layer(WOLF_NOSE.vertices, "#101c2b")
    layer([(-0.135, -0.514), (0, -0.487), (0.135, -0.514), (0, -0.551)], grey)


GOLD = "#ffb72e"
VIOLET = "#8754dc"


def _reference_art(wolf):
    """Biểu tượng dùng chung cho màn hình đầu, chú giải và mốc tham chiếu."""
    if not wolf:
        # Hai nửa vành, một nửa đi sau và một nửa đi trước hành tinh.
        return [
            patches.Circle((0, 0), 1, fc="#192b50", ec="#abc9ff", lw=1),
            patches.Ellipse((0, 0), 1.86, 0.51, angle=25, fill=False, ec="#fdc36f", lw=1.5),
            patches.Circle((0, 0), 0.60, fc="#8165d6", ec="none"),
            patches.Wedge((0, 0), 0.60, 24, 204, fc="#b89afa", ec="none"),
            patches.Arc((0, 0), 1.84, 0.51, angle=25, theta1=180, theta2=360, ec="#ffe59b", lw=1.8),
            patches.Circle((-0.23, 0.32), 0.10, fc="#fff4ff", ec="none"),
            patches.Circle((0.45, 0.68), 0.055, fc="white", ec="none"),
            patches.Circle((-0.49, -0.65), 0.04, fc="white", ec="none"),
        ]

    brown, dark = "#a55426", "#522c1c"
    parts = [patches.Circle((0, 0), 1, fc="#fff6e5", ec="#c56b33", lw=1)]
    for side in (-1, 1):

        def mirror(points):
            return np.array(points) * (side, 1)

        # Gạc phân nhánh và tai xòe hai bên đầu hươu.
        for branch in [
            [(0.19, 0.06), (0.33, 0.31), (0.57, 0.44), (0.64, 0.62), (0.62, 0.72)],
            [(0.39, 0.35), (0.36, 0.54), (0.42, 0.78)],
            [(0.36, 0.55), (0.23, 0.68)],
            [(0.58, 0.48), (0.75, 0.47)],
        ]:
            parts.append(Line2D(*mirror(branch).T, lw=1.55, color=dark, solid_capstyle="round"))
        ear = mirror(
            [(0.21, 0.06), (0.55, 0.19), (0.81, 0.18), (0.65, -0.05), (0.49, -0.13), (0.27, -0.12)]
        )
        parts.append(patches.Polygon(ear, fc=brown, ec="none"))
        parts.append(
            patches.Polygon(mirror([(0.32, -0.05), (0.65, 0.10), (0.50, -0.04)]), fc="#ffbd90", ec="none")
        )
    parts.append(
        patches.PathPatch(
            _symmetric_path(
                [(0, 0.20), (0.23, 0.16), (0.40, -0.08), (0.35, -0.36), (0.21, -0.72), (0, -0.83)]
            ),
            fc=brown,
            ec="none",
        )
    )
    parts.append(
        patches.PathPatch(
            _symmetric_path([(0, 0.16), (0.16, 0.08), (0.09, -0.19), (0.20, -0.57), (0, -0.73)]),
            fc="#df9253",
            ec="none",
        )
    )
    for side in (-1, 1):
        parts.append(patches.Circle((side * 0.235, -0.225), 0.072, fc="#241912", ec="none"))
    parts.append(patches.Ellipse((0, -0.64), 0.40, 0.32, fc="#ffebc6", ec="none"))
    parts.append(patches.Ellipse((0, -0.58), 0.23, 0.15, fc="#241912", ec="none"))
    return parts


def _scaled_reference(wolf, diameter, x, y, transform):
    scale = diameter / 2
    artists = _reference_art(wolf)
    for artist in artists:
        artist.set_transform(Affine2D().scale(scale).translate(x, y) + transform)
        artist.set_linewidth(artist.get_linewidth() * diameter / 29)
    return artists


class _ReferenceLegend(HandlerBase):
    def __init__(self, wolf):
        super().__init__()
        self.wolf = wolf

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        return _scaled_reference(
            self.wolf, fontsize * 1.55, width / 2 - xdescent, height / 2 - ydescent, trans
        )


def draw_reference_icon(ax, wolf, xy, diameter, offset=None):
    """Chỉ đường nối chạm tọa độ đích, để sói Alpha hoặc ngôi sao vẫn nhìn thấy."""
    box = DrawingArea(diameter, diameter)
    for part in _scaled_reference(wolf, diameter, diameter / 2, diameter / 2, box.get_transform()):
        box.add_artist(part)
    color = "#b75b22" if wolf else "#ffcf78"
    arrow = None
    if offset is not None:
        arrow = dict(arrowstyle="-|>", color=color, lw=1.2, shrinkA=0, shrinkB=2, mutation_scale=9)
    ax.add_artist(
        AnnotationBbox(
            box,
            xy,
            xybox=offset or (0, 0),
            boxcoords="offset points",
            frameon=False,
            pad=0,
            arrowprops=arrow,
            zorder=12,
            annotation_clip=True,
        )
    )


def _draw_population(ax, problem, res, snap, follow, font):
    """Hai trục là hai biến đầu. Cửa sổ bám cụm dùng cùng tỉ lệ trên hai trục."""
    wolf = res.algorithm == "GWO"
    low, span = problem.lb[:2], problem.ub[:2] - problem.lb[:2]
    pop = (snap.population[:, :2] - low) / span
    best = (snap.best_pos[:2] - low) / span
    path = (res.best_pos_history[: snap.iteration, :2] - low) / span
    size = 1.0
    center = np.full(2, 0.5)
    if follow:
        radius = np.max(np.abs(pop - best))
        size = min(1.0, max(0.01, 2.2 * radius))
        center = np.clip(best, size / 2, 1.0 - size / 2)
    left, bottom = center - 0.56 * size
    ax.set(xlim=(left, left + size * 1.12), ylim=(bottom, bottom + size * 1.12))
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("#eef6fc" if wolf else "#101e38")
    ax.set_axisbelow(True)
    ax.grid(color="#c8deeb" if wolf else "#304364", lw=0.65)
    ax.tick_params(length=0, colors="#526680", labelsize=font - 1, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for axis, c in zip((ax.xaxis, ax.yaxis), center):
        axis.set_ticks(np.linspace(c - size / 2, c + size / 2, 5))
        axis.set_major_formatter("{x:.2f}" if size >= 0.1 else "{x:.3f}")
    x, y = [v.split()[0] for v in problem.var_names[:2]]
    ax.set_xlabel(
        f"{x}  ·  chuẩn hóa" + (f"    ×{1 / size:.1f}" if size < 1 else ""),
        fontsize=font,
        color=COLORS["muted"],
    )
    ax.set_ylabel(f"{y}  ·  chuẩn hóa", fontsize=font, color=COLORS["muted"])
    trail = "#1664cb" if wolf else "#5de3cd"
    ax.plot(*path.T, color=trail, lw=1.9, alpha=0.9, zorder=4)
    count = len(pop)
    dot = max(13, min(68, 3000 / count))
    if wolf:
        ax.scatter(*pop.T, s=dot, color="#596b80", alpha=0.84, edgecolors="white", lw=0.45, marker=WOLF)
        leaders = (snap.leaders[:, :2] - low) / span
        for index, color, area in [(2, VIOLET, 210), (1, "#198eb0", 260), (0, GOLD, 340)]:
            ax.scatter(
                *leaders[index],
                color="#8b9cac",
                marker=WOLF,
                s=area,
                edgecolors=color,
                lw=2.2,
                zorder=9 - index,
            )
            # Matplotlib chuẩn hóa mỗi marker riêng. Giữ chung tỉ lệ với đường viền.
            for shape, fill in [(WOLF_MASK, "#f5f8fc"), (WOLF_NOSE, "#112235"), (WOLF_EYES, "#112235")]:
                scale = np.abs(shape.vertices).max()
                ax.scatter(
                    *leaders[index], marker=shape, s=area * scale**2, color=fill, lw=0, zorder=9.1 - index
                )
        labels = [(WOLF, GOLD, "Alpha"), (WOLF, "#198eb0", "Beta"), (WOLF, VIOLET, "Delta")]
    else:
        order = np.argsort(snap.fitness)
        top, last = count // 4, count // 3
        for pts, fc, ec, mult in [
            (pop[order[top:-last]], "#8298dc", "#b7c9f6", 0.65),
            (pop[order[-last:]], "#091024", "#ff9967", 1.1),
            (pop[order[:top]], "white", "#50d4fd", 1.18),
        ]:
            ax.scatter(*pts.T, s=dot * mult, facecolors=fc, edgecolors=ec, lw=1.25, alpha=0.94)
        ax.scatter(*best, marker="*", color="#ffdc61", edgecolors="#a96300", lw=0.7, s=335, zorder=9)
        labels = [("*", GOLD, "Tốt nhất"), ("o", "#62d4fc", "Nhóm tốt"), ("o", "#ff9967", "Nhóm kém")]
    handles = [
        Line2D(
            [],
            [],
            ls="",
            marker=m,
            color=c,
            markersize=9,
            markeredgewidth=0.7,
            label=label,
        )
        for m, c, label in labels
    ]
    if problem.ref_x is not None:
        ref = (problem.ref_x[:2] - low) / span
        visible = np.all(np.abs(ref - center) <= 0.56 * size)
        if visible:
            # Đặt biểu tượng về phía còn chỗ trống, kể cả khi đích nằm sát biên.
            diameter = font * 3.2
            # Ưu tiên một góc cố định. Chỉ đổi góc khi che sói dẫn đầu hoặc ngôi sao.
            side_pt = min(ax.bbox.width, ax.bbox.height) * 72 / ax.figure.dpi
            points_per_unit = side_pt / (1.12 * size)
            important = leaders if wolf else best[None, :]
            offsets = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]]) * diameter * 0.91
            positions = (ref - center) * points_per_unit + offsets
            inside = np.max(np.abs(positions), axis=1) + diameter / 2 <= side_pt / 2
            distances = np.linalg.norm(offsets[:, None, :] - (important - ref) * points_per_unit, axis=2)
            score = np.minimum(distances.min(axis=1), diameter / 2 + 12)
            offset = offsets[np.argmax(np.where(inside, score, -1))]
            draw_reference_icon(ax, wolf, ref, diameter, tuple(offset))
            ax.scatter(
                *ref,
                marker="o",
                s=44,
                facecolors="none",
                edgecolors="#b75b22" if wolf else "#ffcf78",
                lw=1.3,
                zorder=5,
            )
        label = "Con mồi (tham chiếu)" if wolf else "Mốc tham chiếu"
        handles.append(patches.Patch(label=label if visible else "Mốc ngoài khung"))
    return handles


def _explain(ax, wolf, params, font):
    ax.set_axis_off()
    ink = COLORS["dark"]
    if wolf:
        title = "Cách bầy sói di chuyển"
        rows = [
            ("01    Chọn ba sói dẫn đầu", "Alpha, Beta và Delta giữ ba nghiệm\ntốt nhất đã tìm được."),
            ("02    Cập nhật vị trí", "Mỗi sói lấy trung bình ba vị trí\nước tính theo các sói dẫn đầu."),
            ("03    Thu hẹp tìm kiếm", "Hệ số a giảm dần từ 2 về 0,\ngiúp bầy sói tập trung quanh nghiệm."),
        ]
        bars = [("Hệ số a", params["a"], 2, COLORS["GWO"])]
    else:
        title = "Cách các vũ trụ trao đổi"
        rows = [
            ("01    Xếp hạng", "Mỗi vũ trụ là một nghiệm. Ngôi sao\nđánh dấu nghiệm tốt nhất đã biết."),
            (
                "02    Hố trắng và hố đen",
                "Vũ trụ tốt có xác suất cao hơn\nđể truyền giá trị biến cho vũ trụ khác.",
            ),
            (
                "03    Dịch chuyển qua lỗ sâu",
                "WEP là xác suất dịch chuyển.\nTDR điều chỉnh độ lớn của bước đi.",
            ),
        ]
        bars = [("WEP", params["WEP"], 1, COLORS["MVO"]), ("TDR", params["TDR"], 1, VIOLET)]
    ax.text(0.04, 0.97, title, color=ink, fontsize=font + 2, weight="bold", va="top")
    for i, (name, hint) in enumerate(rows):
        y = 0.83 - 0.21 * i
        ax.text(
            0.04,
            y,
            name,
            va="top",
            color=COLORS["GWO" if wolf else "MVO"],
            weight="bold",
            fontsize=font + 1,
        )
        ax.text(0.04, y - 0.065, hint, va="top", color="#455970", fontsize=font, linespacing=1.4)
    for i, (name, value, limit, color) in enumerate(bars):
        y = 0.15 - 0.095 * i
        ax.text(0.04, y, name, color=ink, fontsize=font, weight="bold", va="center")
        ax.text(0.96, y, f"{value:.3f}", color=color, fontsize=font, weight="bold", va="center", ha="right")
        for width, fill in [(0.44, "#e7eef5"), (0.44 * value / limit, color)]:
            ax.add_patch(patches.Rectangle((0.31, y - 0.009), width, 0.018, facecolor=fill))


def draw_algorithm_metaphor(
    fig: Figure,
    problem: ProblemSpec,
    results: dict[str, OptimizationResult],
    frame_idx: int = -1,
    follow: bool = False,
):
    """Hiển thị đồng bộ cùng vòng lặp, giữ nhãn và chú giải ngoài đám điểm."""
    fig.clear()
    fig.patch.set_facecolor("white")
    w, h = fig.get_size_inches() * 100
    dual = len(results) == 2
    col = w / 2 if dual else w * 0.57
    font = min(10, max(7.5, min(col / 42, h / 48)))
    head, foot = font * 6.7, font * 8.7
    if h < 180 or w < 400:
        return
    for j, (algo, result) in enumerate(results.items()):
        snap = result.snapshots[min(frame_idx, len(result.snapshots) - 1)]
        wolf = algo == "GWO"
        x = col * (j + 0.5) / w
        color = COLORS[algo]
        title = "GWO   /   Sói xám" if wolf else "MVO   /   Đa vũ trụ"
        title += f"   ·   Vòng {snap.iteration}"
        fig.text(x, 1 - 10 / h, title, ha="center", va="top", fontsize=font + 3, weight="bold", color=color)
        current = problem.objective_fn(snap.best_pos)
        valid = problem.is_feasible(snap.best_pos)
        param = (
            f"a = {snap.params['a']:.3f}"
            if wolf
            else f"WEP {snap.params['WEP']:.2f}    TDR {snap.params['TDR']:.2f}"
        )
        metric = "NDBP" if problem.is_maximize else "f"
        detail = f"{metric} = {current:.5g}    ·    " + (param if valid else "Vi phạm ràng buộc")
        fig.text(
            x,
            1 - (15 + font * 2.2) / h,
            detail,
            ha="center",
            va="top",
            fontsize=font + 0.3,
            color=COLORS["dark"] if valid else COLORS["fail"],
            weight="bold",
        )
        ax = fig.add_axes(
            ((j * col + font * 6.4) / w, foot / h, (col - font * 8.6) / w, 1 - (head + foot) / h)
        )
        handles = _draw_population(ax, problem, result, snap, follow, font)
        fig.legend(
            handles=handles,
            handler_map={patches.Patch: _ReferenceLegend(wolf)},
            loc="lower center",
            bbox_to_anchor=(x, 0.004),
            frameon=False,
            ncol=4,
            fontsize=font - 0.6,
            handlelength=1,
            handletextpad=0.4,
            columnspacing=0.9,
            labelcolor=COLORS["dark"],
        )
        if not dual:
            side = fig.add_axes((0.58, 0.045, 0.4, 0.91))
            _explain(side, wolf, snap.params, font)
    fig.add_artist(Line2D([col / w] * 2, [0.05, 0.95], transform=fig.transFigure, color="#dce6ef", lw=0.9))


if __name__ == "__main__":
    from gui_app import GwoMvoApp

    GwoMvoApp().mainloop()
