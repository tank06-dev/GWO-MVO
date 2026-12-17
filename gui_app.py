"""Phòng thí nghiệm GWO và MVO. Chạy bằng python gui_app.py."""

from __future__ import annotations

import datetime
import os
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from algorithms import OptimizationResult, run_gwo, run_mvo
from problems import DEMO_CATALOG, PROBLEM_CHOICES, ProblemSpec, demo_algorithms, get_problem
from visualizations import (
    draw_algorithm_metaphor,
    draw_constraints_and_variables,
    draw_convergence_dashboard,
    draw_engineering_diagram,
    draw_statistics_figure,
    draw_grey_wolf,
    draw_reference_icon,
)

BG, WHITE, INK, MUTED = "#edf2f7", "#ffffff", "#122844", "#516780"
BLUE, TEAL, BORDER = "#205fc5", "#007967", "#d9e3ed"
FONT = "Segoe UI"
CHARTS = {
    "diagram": draw_engineering_diagram,
    "convergence": draw_convergence_dashboard,
    "constraints": draw_constraints_and_variables,
    "stats": draw_statistics_figure,
}


class GwoMvoApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("GWO  /  MVO     •     Phòng thí nghiệm tối ưu hóa")
        self.geometry(
            f"{min(1440, self.winfo_screenwidth() - 32)}x{min(900, self.winfo_screenheight() - 95)}"
        )
        self.minsize(1000, 620)
        self.configure(bg=BG)
        self._running = self._stop_requested = self._anim_playing = False
        self._anim_after_id = self._redraw_id = None
        self._anim_frame_idx = 0
        self._anim_max_frames = 1
        self._last_problem = None
        self._last_results = {}
        self._last_multi_results = {}
        self._mode_sphere = "BOTH"
        self._focus_mode = False
        self._setup_style()
        self._build_layout()
        self._on_problem_change()
        self.bind("<F11>", self._focus)
        self.bind("<Escape>", lambda e: self._focus() if self._focus_mode else None)
        self.bind("<space>", self._key_play)
        for key, step in [("Left", -1), ("Right", 1)]:
            self.bind(f"<{key}>", lambda e, d=step: self._key_play(e, d))

    def _setup_style(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        self.option_add("*TCombobox*Listbox.font", (FONT, 10))
        style.configure(".", font=(FONT, 10), foreground=INK, background=WHITE)
        style.configure("TFrame", background=WHITE)
        style.configure("TLabel", background=WHITE, foreground=INK)
        style.configure("Sub.TLabel", foreground=MUTED, font=(FONT, 9))
        style.configure("Title.TLabel", foreground=INK, font=(FONT, 11, "bold"))
        style.configure(
            "TButton", background="#f1f5fa", borderwidth=0, padding=(9, 6), font=(FONT, 10, "bold")
        )
        style.map("TButton", background=[("active", "#dfeafa")], foreground=[("disabled", "#95a5b6")])
        style.configure("Main.TButton", background=BLUE, foreground=WHITE, padding=(10, 8))
        style.map(
            "Main.TButton",
            background=[("disabled", "#dae4ee"), ("active", "#174ca0")],
            foreground=[("disabled", "#6b8199"), ("!disabled", WHITE)],
        )
        style.configure(
            "Mode.TRadiobutton",
            background="#f2f5f9",
            padding=(3, 7),
            font=(FONT, 10, "bold"),
            anchor="center",
        )
        style.layout(
            "Mode.TRadiobutton",
            [
                (
                    "Radiobutton.padding",
                    {
                        "sticky": "nswe",
                        "children": [
                            (
                                "Radiobutton.focus",
                                {"sticky": "nswe", "children": [("Radiobutton.label", {"sticky": "nswe"})]},
                            )
                        ],
                    },
                )
            ],
        )
        style.map(
            "Mode.TRadiobutton",
            background=[("selected", "#dfeeff"), ("active", "#ebf3fa")],
            foreground=[("disabled", "#93a3b6"), ("selected", "#114fae")],
        )
        for s in ["TEntry", "TCombobox"]:
            style.configure(
                s, bordercolor=BORDER, lightcolor=WHITE, darkcolor=WHITE, padding=5, arrowsize=13
            )
            style.map(
                s,
                bordercolor=[("focus", BLUE)],
                fieldbackground=[("disabled", BG), ("readonly", WHITE)],
                selectbackground=[("readonly", WHITE)],
                selectforeground=[("readonly", INK)],
            )
        style.configure("TCheckbutton", font=(FONT, 9))
        style.map("TCheckbutton", background=[("active", WHITE)])
        style.configure(
            "Horizontal.TProgressbar",
            background=TEAL,
            troughcolor=BG,
            borderwidth=0,
            lightcolor=TEAL,
            darkcolor=TEAL,
            thickness=4,
        )
        style.layout(
            "Horizontal.TProgressbar",
            [
                (
                    "Horizontal.Progressbar.trough",
                    {
                        "sticky": "nswe",
                        "children": [("Horizontal.Progressbar.pbar", {"side": "left", "sticky": "ns"})],
                    },
                )
            ],
        )
        style.configure(
            "TNotebook",
            background=WHITE,
            borderwidth=0,
            tabmargins=(4, 4, 0, 0),
            bordercolor=WHITE,
            lightcolor=WHITE,
            darkcolor=WHITE,
        )
        style.layout(
            "TNotebook.Tab",
            [
                (
                    "Notebook.padding",
                    {
                        "sticky": "nswe",
                        "children": [
                            (
                                "Notebook.focus",
                                {"sticky": "nswe", "children": [("Notebook.label", {"sticky": "nswe"})]},
                            )
                        ],
                    },
                )
            ],
        )
        style.configure("TNotebook.Tab", font=(FONT, 10, "bold"), padding=(12, 9), borderwidth=0)
        style.map(
            "TNotebook.Tab",
            background=[("selected", "#e7f0ff"), ("!selected", WHITE)],
            foreground=[("disabled", "#8c9eb2"), ("selected", BLUE), ("!selected", MUTED)],
            padding=[("selected", (12, 9))],
        )
        style.configure("Horizontal.TScale", troughcolor="#cddef1", background=BLUE, borderwidth=0)

    def _build_layout(self):
        self.header = tk.Frame(self, bg=INK, padx=20, pady=10)
        self.header.pack(fill="x")
        logo = tk.Canvas(self.header, width=36, height=32, bg=INK, highlightthickness=0)
        logo.pack(side="left")
        logo.create_line(4, 24, 14, 9, 25, 22, 32, 5, fill="#6ce3ce", width=2)
        for x, y in [(4, 24), (14, 9), (25, 22), (32, 5)]:
            logo.create_oval(x - 3, y - 3, x + 3, y + 3, fill="white", outline="")
        tk.Label(self.header, text="GWO  /  MVO", bg=INK, fg=WHITE, font=(FONT, 14, "bold")).pack(
            side="left", padx=12
        )
        tk.Label(
            self.header, text="Phòng thí nghiệm tối ưu hóa", bg=INK, fg="#bfcee2", font=(FONT, 11)
        ).pack(side="left")
        self.btn_export = ttk.Button(
            self.header, text="Xuất PNG và báo cáo", state="disabled", command=self._export_all_figures
        )
        self.btn_export.pack(side="right")
        self.body = tk.Frame(self, bg=BG)
        self.body.pack(fill="both", expand=True, padx=12, pady=12)
        self.side = tk.Frame(self.body, bg=WHITE, width=300)
        self.side.pack(side="left", fill="y", padx=(0, 12))
        self.side.pack_propagate(False)
        self._build_settings()
        self.right = tk.Frame(self.body, bg=BG)
        self.right.pack(fill="both", expand=True)
        self.summary = tk.Frame(self.right, bg=BG)
        self.summary.pack(fill="x", pady=(0, 10))
        self.kpi_labels = {}
        for i, (key, title) in enumerate(
            [
                ("best_val", "Nghiệm tốt nhất"),
                ("ref_val", "Mốc tham khảo"),
                ("feasible", "Ràng buộc"),
                ("elapsed", "Thời gian tính"),
            ]
        ):
            self.summary.columnconfigure(i, weight=1, uniform="cards")
            card = ttk.Frame(self.summary, padding=(13, 9))
            card.grid(row=0, column=i, sticky="nsew", padx=(8 if i else 0, 0))
            ttk.Label(card, text=title, style="Sub.TLabel").pack(anchor="w")
            label = ttk.Label(card, text="—", font=(FONT, 12, "bold"))
            label.pack(anchor="w", pady=(2, 0))
            self.kpi_labels[key] = label
        self.notebook = ttk.Notebook(self.right)
        self.notebook.pack(fill="both", expand=True)
        self.figs, self.canvases = {}, {}
        tabs = [
            ("metaphor", "Mô phỏng"),
            ("diagram", "Mô hình"),
            ("convergence", "Hội tụ"),
            ("constraints", "Biến và ràng buộc"),
            ("stats", "Thống kê"),
        ]
        for key, title in tabs:
            page = ttk.Frame(self.notebook)
            self.notebook.add(page, text=title)
            fig = Figure(figsize=(10, 6), dpi=100, facecolor=WHITE)
            canvas = FigureCanvasTkAgg(fig, master=page)
            if key == "metaphor":
                self._build_player(page)
            else:
                toolbar = NavigationToolbar2Tk(canvas, page, pack_toolbar=False)
                toolbar.pack(side="bottom", fill="x")
            widget = canvas.get_tk_widget()
            widget.pack(fill="both", expand=True)
            widget.bind("<Configure>", self._resize_chart, add="+")
            self.figs[key], self.canvases[key] = fig, canvas
        page = ttk.Frame(self.notebook, padding=14)
        self.notebook.add(page, text="Báo cáo")
        row = ttk.Frame(page)
        row.pack(fill="x", pady=(0, 10))
        ttk.Label(row, text="Kết quả thực nghiệm", style="Title.TLabel").pack(side="left")
        ttk.Button(row, text="Sao chép", command=self._copy_report).pack(side="right")
        self.txt_report = tk.Text(
            page,
            font=("Consolas", 11),
            wrap="word",
            relief="flat",
            bg="#f6f9fc",
            fg=INK,
            padx=14,
            pady=10,
            spacing1=2,
        )
        scroll = ttk.Scrollbar(page, command=self.txt_report.yview)
        self.txt_report.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.txt_report.pack(fill="both", expand=True)
        self.notebook.bind("<<NotebookTabChanged>>", self._tab_changed)

    def _build_settings(self):
        footer = ttk.Frame(self.side, padding=(15, 8, 15, 12))
        footer.pack(side="bottom", fill="x")
        self.var_auto_play = tk.BooleanVar(value=True)
        ttk.Checkbutton(footer, text="Tự phát sau khi chạy", variable=self.var_auto_play).pack(
            anchor="w", pady=(0, 8)
        )
        row = ttk.Frame(footer)
        row.pack(fill="x")
        self.btn_run = ttk.Button(
            row, text="▶   Chạy tối ưu", style="Main.TButton", command=self._start_run
        )
        self.btn_run.pack(side="left", fill="x", expand=True)
        self.btn_stop = ttk.Button(row, text="Dừng", width=6, command=self._request_stop, state="disabled")
        self.btn_stop.pack(side="right", fill="y", padx=(6, 0))
        self.progress = ttk.Progressbar(footer, maximum=100, length=240)
        self.progress.pack(fill="x", pady=(10, 5))
        self.lbl_status = ttk.Label(footer, text="Sẵn sàng", style="Sub.TLabel", wraplength=266)
        self.lbl_status.pack(anchor="w")

        view = tk.Canvas(self.side, bg=WHITE, highlightthickness=0, width=1)
        scroll = ttk.Scrollbar(self.side, orient="vertical", command=view.yview)
        view.configure(yscrollcommand=scroll.set)
        view.pack(fill="both", expand=True, side="left")
        sb = ttk.Frame(view, padding=(15, 14, 15, 4))
        window = view.create_window((0, 0), window=sb, anchor="nw")

        def fit(event):
            view.itemconfigure(window, width=view.winfo_width())
            view.configure(scrollregion=view.bbox("all"))
            if sb.winfo_reqheight() > view.winfo_height():
                scroll.pack(side="right", fill="y")
            else:
                scroll.pack_forget()
                view.yview_moveto(0)

        sb.bind("<Configure>", fit)
        view.bind("<Configure>", fit)

        def wheel(event):
            if str(event.widget).startswith(str(view)) and scroll.winfo_ismapped():
                view.yview_scroll(-int(event.delta / 120), "units")

        self.bind("<MouseWheel>", wheel, add="+")
        ttk.Label(sb, text="Bài toán ứng dụng", style="Title.TLabel").pack(anchor="w", pady=(0, 7))
        self.problem_map = {label: key for key, label in PROBLEM_CHOICES}
        self.problem_var = tk.StringVar(value=PROBLEM_CHOICES[0][1])
        self.cb_problem = ttk.Combobox(
            sb,
            textvariable=self.problem_var,
            values=list(self.problem_map),
            state="readonly",
            font=(FONT, 10),
        )
        self.cb_problem.pack(fill="x")
        self.cb_problem.bind("<<ComboboxSelected>>", lambda e: self._on_problem_change())
        self.lbl_desc = ttk.Label(sb, style="Sub.TLabel", wraplength=247, justify="left")
        self.lbl_desc.pack(anchor="w", pady=(7, 14))
        ttk.Label(sb, text="Thuật toán", style="Title.TLabel").pack(anchor="w", pady=(0, 7))
        self.algo_var = tk.StringVar(value="BOTH")
        self.modes = {}
        row = ttk.Frame(sb)
        row.pack(fill="x")
        for i, (mode, label) in enumerate([("GWO", "GWO"), ("MVO", "MVO"), ("BOTH", "So sánh")]):
            row.columnconfigure(i, weight=1, uniform="mode")
            b = ttk.Radiobutton(
                row,
                text=label,
                value=mode,
                variable=self.algo_var,
                style="Mode.TRadiobutton",
                command=self._on_mode_change,
            )
            b.grid(row=0, column=i, padx=1, sticky="ew")
            self.modes[mode] = b
        self.hint = ttk.Label(sb, style="Sub.TLabel", foreground=BLUE)
        self.hint.pack(anchor="w", pady=(6, 15))
        ttk.Label(sb, text="Tham số chạy", style="Title.TLabel").pack(anchor="w", pady=(0, 6))
        grid = ttk.Frame(sb)
        grid.pack(fill="x")
        grid.columnconfigure(0, weight=1)
        self.entries = {}
        for i, (name, label, val) in enumerate(
            [
                ("agents", "Số cá thể", "40"),
                ("iter", "Số vòng lặp", "300"),
                ("dim", "Số chiều Sphere", "10"),
                ("runs", "Số lần chạy", "1"),
                ("seed", "Seed (có thể bỏ trống)", "42"),
                ("wep_min", "WEP tối thiểu", "0.2"),
                ("wep_max", "WEP tối đa", "1.0"),
                ("p", "Hệ số p", "6.0"),
            ]
        ):
            var = tk.StringVar(value=val)
            setattr(self, "var_" + name, var)
            lbl = ttk.Label(grid, text=label)
            ent = ttk.Entry(grid, width=9, textvariable=var, justify="center", font=(FONT, 10))
            lbl.grid(row=i, column=0, sticky="w", pady=3)
            ent.grid(row=i, column=1, sticky="e", pady=3)
            self.entries[name] = (lbl, ent)
        self._advanced = tk.BooleanVar()
        self.advanced_button = ttk.Checkbutton(
            sb, text="Điều chỉnh tham số MVO", variable=self._advanced, command=self._sync_fields
        )
        self.advanced_button.pack(anchor="w", pady=(6, 0))

    def _build_player(self, page):
        row = ttk.Frame(page, padding=(14, 10, 14, 0))
        row.pack(fill="x")
        self.player_title = ttk.Label(row, style="Title.TLabel")
        self.player_title.pack(side="left")
        self.btn_focus = ttk.Button(row, text="Phóng to  F11", command=self._focus)
        self.btn_focus.pack(side="right")
        self.follow = tk.BooleanVar(value=False)
        self.btn_follow = ttk.Checkbutton(
            row, text="Bám theo cụm", variable=self.follow, command=self._refresh_demo
        )
        self.btn_follow.pack(side="right", padx=12)
        bar = ttk.Frame(page, padding=(14, 10, 14, 12))
        bar.pack(side="bottom", fill="x")
        self.btn_play = ttk.Button(
            bar, text="Phát", width=9, style="Main.TButton", command=self._toggle_anim
        )
        self.btn_prev = ttk.Button(bar, text="←", width=2, command=lambda: self._seek(-1))
        self.btn_next = ttk.Button(bar, text="→", width=2, command=lambda: self._seek(1))
        for b in (self.btn_play, self.btn_prev, self.btn_next):
            b.pack(side="left", padx=(0, 5), fill="y")
        self._speed_map = {"0.25×": 1200, "0.5×": 600, "1×": 300, "2×": 150, "4×": 75}
        self.anim_speed_var = tk.StringVar(value="1×")
        ttk.Combobox(
            bar,
            textvariable=self.anim_speed_var,
            values=list(self._speed_map),
            width=6,
            state="readonly",
            font=(FONT, 10),
        ).pack(side="right", padx=(10, 0))
        self.lbl_anim_frame = ttk.Label(bar, text="Vòng 0 / 0", font=(FONT, 10, "bold"))
        self.lbl_anim_frame.pack(side="right")
        self.anim_slider_var = tk.DoubleVar()
        self.anim_slider = ttk.Scale(
            bar, from_=0, to=1, variable=self.anim_slider_var, command=self._on_slider_move
        )
        self.anim_slider.pack(side="left", fill="x", expand=True, padx=(8, 14))
        self.lbl_quick_res = ttk.Label(page, style="Sub.TLabel", anchor="center")
        self.lbl_quick_res.pack(side="bottom", fill="x", pady=(0, 2))

    def _on_problem_change(self):
        key = self.problem_map[self.problem_var.get()]
        supported = DEMO_CATALOG[key][1]
        self.algo_var.set(self._mode_sphere if len(supported) == 2 else supported[0])
        summaries = {
            "sphere": "Tìm điểm gần gốc tọa độ nhất. Giá trị nhỏ nhất của tổng bình phương các biến là 0.",
            "spring": "Giảm khối lượng lò xo bằng cách chọn đường kính dây, đường kính trung bình và số vòng.",
            "optical_buffer": "Tăng chỉ số NDBP của bộ đệm quang với 8 biến hình học. Demo sử dụng hàm thay thế.",
            "gear_train": "Chọn số răng của 4 bánh răng để tỉ số truyền gần 1 / 6.931 nhất có thể.",
            "welded_beam": "Giảm chi phí chế tạo dầm hàn chịu tải 6.000 lb với 7 ràng buộc kỹ thuật.",
        }
        self.lbl_desc.configure(text=summaries[key])
        self.hint.configure(
            text="Dùng chung cho GWO và MVO" if len(supported) == 2 else f"Demo này chỉ dùng {supported[0]}"
        )
        self._on_mode_change()

    def _sync_fields(self):
        key = self.problem_map[self.problem_var.get()]
        supported = DEMO_CATALOG[key][1]
        mvo = self.algo_var.get() in ("MVO", "BOTH")
        self.cb_problem.configure(state="disabled" if self._running else "readonly")
        for mode, btn in self.modes.items():
            ok = mode in supported or (mode == "BOTH" and len(supported) == 2)
            btn.configure(state="normal" if ok and not self._running else "disabled")
        if mvo:
            self.advanced_button.pack(anchor="w", pady=(6, 0))
        else:
            self.advanced_button.pack_forget()
        for key_field, (lbl, ent) in self.entries.items():
            visible = key_field != "dim" or key == "sphere"
            if key_field in ("wep_min", "wep_max", "p"):
                visible = mvo and self._advanced.get()
            ent.configure(state="normal" if visible and not self._running else "disabled")
            for widget in (lbl, ent):
                widget.grid() if visible else widget.grid_remove()

    def _on_mode_change(self):
        if self.problem_map[self.problem_var.get()] == "sphere":
            self._mode_sphere = self.algo_var.get()
        self._sync_fields()
        self._stop_anim()
        self.btn_play.configure(text="Phát")
        self._last_problem = None
        self._last_results = {}
        self._last_multi_results = {}
        for key in CHARTS:
            self.figs[key].clear()
        self.btn_export.configure(state="disabled")
        self.progress["value"] = 0
        self.lbl_status.configure(text="Sẵn sàng")
        for label in self.kpi_labels.values():
            label.configure(text="—", foreground=INK)
        prob = get_problem(self.problem_map[self.problem_var.get()])
        self.kpi_labels["ref_val"].configure(text=f"{prob.ref_value:.6g} {prob.objective_unit}")
        self.notebook.select(0)
        for i in range(1, 6):
            self.notebook.tab(i, state="disabled")
        self.txt_report.delete("1.0", "end")
        self.player_title.configure(text=self.problem_var.get())
        self.lbl_anim_frame.configure(text="Vòng 0 / 0")
        self.anim_slider_var.set(0)
        self._set_player(False)
        self._welcome()

    def _welcome(self):
        fig = self.figs["metaphor"]
        fig.clear()
        mode = self.algo_var.get()
        algos = ["GWO", "MVO"] if mode == "BOTH" else [mode]
        for j, algo in enumerate(algos):
            x = (j + 0.5) / len(algos)
            wolf = algo == "GWO"
            color = BLUE if wolf else TEAL
            ax = fig.add_axes([x - 0.18, 0.39, 0.36, 0.53])
            ax.set(aspect="equal", xlim=(-1.2, 1.2), ylim=(-1.2, 1.2))
            ax.axis("off")
            angle = np.linspace(0, 2 * np.pi, 128)
            for radius in (0.36, 0.69, 1):
                ax.plot(radius * np.cos(angle), radius * np.sin(angle), color="#d9e7ee", lw=1.2, zorder=0)
            if wolf:
                draw_grey_wolf(ax)
            else:
                for tilt in [0, np.pi / 3, 2 * np.pi / 3]:
                    u, v = np.cos(angle), 0.4 * np.sin(angle)
                    a, b = np.cos(tilt), np.sin(tilt)
                    ax.plot(a * u - b * v, b * u + a * v, color=color, lw=1.8)
                    ax.scatter(a, b, s=78, color=TEAL, edgecolor=WHITE, zorder=4)
                ax.scatter(0, 0, color="#f5ac39", marker="*", s=410, zorder=4)
            draw_reference_icon(ax, wolf, (.72, -.64), min(48, fig.get_figheight() * 7.5))
            name = "GWO   ·   Sói xám" if wolf else "MVO   ·   Đa vũ trụ"
            note = (
                "Hươu đánh dấu vị trí tham chiếu." if wolf else "Hành tinh đánh dấu vị trí tham chiếu."
            )
            fig.text(x, 0.335, name, ha="center", color=color, weight="bold", fontsize=14)
            fig.text(x, 0.25, note, ha="center", color=MUTED, fontsize=10)
        fig.text(
            0.5, 0.09, "Nhấn Chạy tối ưu để bắt đầu", ha="center", color=INK, fontsize=12, weight="bold"
        )
        self.lbl_quick_res.configure(
            text="Sau khi chạy, dùng phím cách để phát hoặc tạm dừng, phím trái và phải để xem từng khung."
        )
        self.canvases["metaphor"].draw_idle()

    def _set_player(self, enabled):
        for w in (
            self.btn_play,
            self.btn_prev,
            self.btn_next,
            self.anim_slider,
            self.btn_focus,
            self.btn_follow,
        ):
            w.configure(state="normal" if enabled else "disabled")

    def _focus(self, event=None):
        if not self._focus_mode and (not self._last_problem or self._running):
            return
        self._focus_mode = not self._focus_mode
        if self._focus_mode:
            self.notebook.select(0)
            self.side.pack_forget()
            self.summary.pack_forget()
            self.header.pack_forget()
        else:
            self.header.pack(fill="x", before=self.body)
            self.side.pack(side="left", fill="y", padx=(0, 12), before=self.right)
            self.summary.pack(fill="x", pady=(0, 10), before=self.notebook)
        self.attributes("-fullscreen", self._focus_mode)
        self.btn_focus.configure(text="Thu nhỏ  Esc" if self._focus_mode else "Phóng to  F11")
        self.focus_set()
        if not self._focus_mode:
            # Windows có thể giữ ảnh cũ của các ô nhập nằm bên trong Canvas sau khi thu nhỏ.
            self.after(180, self._repaint_settings)

    def _repaint_settings(self):
        widgets = [self.side, self.header, self.summary]
        while widgets:
            widget = widgets.pop()
            widgets.extend(widget.winfo_children())
            widget.event_generate("<Expose>")

    def _tab_changed(self, event):
        if self.notebook.index("current") != 0:
            self._stop_anim()
            if self._focus_mode:
                self._focus()
        self._resize_chart()

    def _resize_chart(self, event=None):
        if self._redraw_id:
            self.after_cancel(self._redraw_id)
        self._redraw_id = self.after(100, self._render_tab)

    def _render_tab(self):
        self._redraw_id = None
        i = self.notebook.index("current")
        if not self._last_problem or i >= len(self.figs):
            return
        key = list(self.figs)[i]
        if i == 0:
            self._refresh_demo()
        else:
            data = self._last_multi_results if key == "stats" else self._last_results
            CHARTS[key](self.figs[key], self._last_problem, data)
            self.canvases[key].draw_idle()

    def _request_stop(self):
        self._stop_requested = True
        self.btn_stop.configure(state="disabled")
        self.lbl_status.configure(text="Đang dừng…")

    def _set_running(self, running):
        self._running = running
        self._sync_fields()
        self.btn_run.configure(state="disabled" if running else "normal")
        self.btn_stop.configure(state="normal" if running else "disabled")
        self.btn_export.configure(state="normal" if not running and self._last_problem else "disabled")
        self._set_player(bool(not running and self._last_problem))

    def _start_run(self):
        if self._running:
            return
        key = self.problem_map[self.problem_var.get()]

        def number(field, lo, hi, kind=int):
            label, ent = self.entries[field]
            try:
                value = kind(ent.get().strip().replace(",", "."))
                if lo <= value <= hi:
                    return value
            except ValueError:
                pass
            if field in ("wep_min", "wep_max", "p"):
                self._advanced.set(True)
                self._sync_fields()
            ent.focus_set()
            raise ValueError(f"{label['text']} cần nằm trong khoảng {lo} đến {hi}.")

        try:
            algos = demo_algorithms(key, self.algo_var.get())
            dim = number("dim", 2, 100) if key == "sphere" else 10
            n_agents = number("agents", 5, 500)
            max_iter = number("iter", 10, 5000)
            n_runs = number("runs", 1, 50)
            base_seed = int(self.var_seed.get()) if self.var_seed.get().strip().isdecimal() else None
            if self.var_seed.get().strip() and base_seed is None:
                raise ValueError("Seed phải là số nguyên không âm hoặc để trống.")
            if "MVO" in algos:
                wep_min = number("wep_min", 0, 1, float)
                wep_max = number("wep_max", wep_min, 1, float)
                p_val = number("p", 1, 20, float)
        except ValueError as exc:
            messagebox.showwarning("Kiểm tra cấu hình", str(exc))
            return

        problem = get_problem(key, sphere_dim=dim)
        self._stop_anim()
        self._stop_requested = False
        self._set_running(True)
        self.progress["value"] = 0
        self.lbl_status.configure(text=f"Đang chạy {' và '.join(algos)}…")

        def worker():
            try:
                multi: dict[str, list[OptimizationResult]] = {a: [] for a in algos}
                representatives = {}
                total_steps = len(algos) * n_runs
                done_steps = 0

                for algo in algos:
                    for r_idx in range(n_runs):
                        if self._stop_requested:
                            break
                        seed = (base_seed + r_idx) if base_seed is not None else None

                        def prog_cb(cur_i: int, tot_i: int, _done=done_steps, name=algo, run=r_idx + 1):
                            pct = ((_done + cur_i / max(tot_i, 1)) / max(total_steps, 1)) * 100.0
                            self.after(
                                0,
                                lambda v=pct: self._update_progress(
                                    v, f"Đang chạy {name} — Lần {run}/{n_runs}..."
                                ),
                            )

                        if algo == "GWO":
                            res = run_gwo(
                                fitness_func=problem.fitness_fn,
                                lb=problem.lb,
                                ub=problem.ub,
                                n_agents=n_agents,
                                max_iter=max_iter,
                                seed=seed,
                                is_integer=problem.is_integer,
                                objective_func=problem.objective_fn,
                                feasible_func=problem.is_feasible,
                                progress_cb=prog_cb,
                                stop_flag=lambda: self._stop_requested,
                            )
                        else:
                            res = run_mvo(
                                fitness_func=problem.fitness_fn,
                                lb=problem.lb,
                                ub=problem.ub,
                                n_agents=n_agents,
                                max_iter=max_iter,
                                seed=seed,
                                is_integer=problem.is_integer,
                                wep_min=wep_min,
                                wep_max=wep_max,
                                p=p_val,
                                objective_func=problem.objective_fn,
                                feasible_func=problem.is_feasible,
                                progress_cb=prog_cb,
                                stop_flag=lambda: self._stop_requested,
                            )
                        # Chỉ giữ các khung mô phỏng của lần tốt nhất từng thuật toán.
                        previous = representatives.get(algo)
                        if previous is None or (not res.is_feasible, res.best_fitness) < (
                            not previous.is_feasible,
                            previous.best_fitness,
                        ):
                            representatives[algo] = res
                            if previous is not None:
                                previous.snapshots.clear()
                        else:
                            res.snapshots.clear()
                        multi[algo].append(res)
                        done_steps += 1

                self.after(0, lambda: self._on_run_complete(problem, representatives, multi))
            except Exception as exc:
                self.after(0, lambda e=exc: self._on_run_error(e))

        threading.Thread(target=worker, daemon=True).start()

    def _update_progress(self, pct, msg):
        if not self._stop_requested:
            self.progress["value"] = pct
            self.lbl_status.configure(text=msg)

    def _on_run_error(self, exc):
        self._set_running(False)
        self._refresh_demo()
        self.lbl_status.configure(text="Không thể hoàn tất lần chạy.")
        messagebox.showerror("Lỗi thực thi", str(exc))

    def _on_run_complete(self, problem, results, multi):
        if self._stop_requested or not results:
            self._set_running(False)
            self._refresh_demo()
            self.lbl_status.configure(
                text="Đã dừng. Giữ kết quả trước." if self._last_problem else "Đã dừng."
            )
            self.progress["value"] = 0
            return
        for key in CHARTS:
            self.figs[key].clear()
        self._last_problem = problem
        self._last_results = results
        self._last_multi_results = multi
        self._anim_max_frames = len(next(iter(results.values())).snapshots)
        self._anim_frame_idx = 0 if self.var_auto_play.get() else self._anim_max_frames - 1
        self._set_running(False)
        self.progress["value"] = 100
        primary = min(results.values(), key=lambda r: (not r.is_feasible, r.best_fitness))
        unit = problem.objective_unit
        self.kpi_labels["best_val"].configure(
            text=f"{primary.best_objective:.5g} {unit}  {primary.algorithm}", foreground=BLUE
        )
        self.kpi_labels["feasible"].configure(
            text=(
                "Không có"
                if problem.constraints_fn is None
                else "Thỏa mãn"
                if primary.is_feasible
                else "Vi phạm"
            ),
            foreground=TEAL if primary.is_feasible else "#bf3349",
        )
        total = sum(r.elapsed_time for runs in multi.values() for r in runs)
        self.kpi_labels["elapsed"].configure(text=f"{total:.2f} giây")
        self._fill_report(problem, results, multi)
        for i in range(1, 6):
            self.notebook.tab(i, state="normal")
        self.notebook.select(0)
        self.anim_slider.configure(to=self._anim_max_frames - 1)
        self.player_title.configure(text=f"{self.problem_var.get()}    /    {problem.dim} biến")
        self.lbl_status.configure(
            text=f"Đã chạy xong   ·   {len(multi[primary.algorithm])} lần / thuật toán"
        )
        self._refresh_demo()
        if self.var_auto_play.get():
            self._toggle_anim()

    def _stop_anim(self):
        self._anim_playing = False
        if self._anim_after_id is not None:
            self.after_cancel(self._anim_after_id)
            self._anim_after_id = None
        self.btn_play.configure(
            text="Phát lại"
            if self._last_problem and self._anim_frame_idx == self._anim_max_frames - 1
            else "Phát"
        )

    def _key_play(self, event, step=0):
        if (
            not self._last_problem
            or self._running
            or self.notebook.index("current") != 0
            or isinstance(
                event.widget, (ttk.Entry, ttk.Button, ttk.Checkbutton, ttk.Radiobutton, ttk.Scale)
            )
        ):
            return
        self._seek(step) if step else self._toggle_anim()
        return "break"

    def _toggle_anim(self):
        if not self._last_problem or self._running:
            return
        self.focus_set()
        if self._anim_playing:
            self._stop_anim()
            return
        if self._anim_frame_idx == self._anim_max_frames - 1:
            self._anim_frame_idx = 0
            self._refresh_demo()
        self._anim_playing = True
        self.btn_play.configure(text="Tạm dừng")
        self._anim_after_id = self.after(self._speed_map[self.anim_speed_var.get()], self._step_anim)

    def _step_anim(self):
        self._anim_after_id = None
        if not self._anim_playing:
            return
        self._anim_frame_idx += 1
        self._refresh_demo()
        if self._anim_frame_idx == self._anim_max_frames - 1:
            self._stop_anim()
        else:
            self._anim_after_id = self.after(self._speed_map[self.anim_speed_var.get()], self._step_anim)

    def _seek(self, step):
        self.focus_set()
        self._on_slider_move(self._anim_frame_idx + step)

    def _on_slider_move(self, value):
        if not self._last_problem or self._running:
            return
        self._stop_anim()
        self._anim_frame_idx = max(0, min(round(float(value)), self._anim_max_frames - 1))
        self._refresh_demo()

    def _refresh_demo(self):
        if not self._last_problem:
            return
        idx = self._anim_frame_idx
        res = next(iter(self._last_results.values()))
        iteration = res.snapshots[idx].iteration
        self.anim_slider_var.set(idx)
        self.lbl_anim_frame.configure(text=f"Vòng {iteration} / {len(res.best_history)}")
        self.btn_prev.configure(state="normal" if idx > 0 and not self._running else "disabled")
        self.btn_next.configure(
            state="normal" if idx < self._anim_max_frames - 1 and not self._running else "disabled"
        )
        if not self._anim_playing:
            self.btn_play.configure(text="Phát lại" if idx == self._anim_max_frames - 1 else "Phát")
        draw_algorithm_metaphor(
            self.figs["metaphor"], self._last_problem, self._last_results, idx, self.follow.get()
        )
        self.canvases["metaphor"].draw_idle()
        spreads = "      ".join(
            f"{a}   {r.diversity_history[iteration - 1]:.3g}" for a, r in self._last_results.items()
        )
        self.lbl_quick_res.configure(
            text=f"Khung {idx + 1} / {self._anim_max_frames}    •    Đường nối các nghiệm tốt nhất    •    Độ đa dạng    {spreads}"
        )

    def _fill_report(
        self,
        problem: ProblemSpec,
        results: dict[str, OptimizationResult],
        multi: dict[str, list[OptimizationResult]],
    ):
        lines = [
            "=" * 78,
            f"BÁO CÁO KẾT QUẢ TỐI ƯU HÓA: {problem.name.upper()}",
            f"Thời điểm: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 78,
            "",
        ]
        for algo, res in results.items():
            runs = multi.get(algo, [res])
            lines.append(f"--- THUẬT TOÁN {algo} (Tốt nhất trong {len(runs)} lần chạy) ---")
            lines.append(f"  Giá trị hàm mục tiêu : {res.best_objective:.8g} {problem.objective_unit}")
            lines.append(f"  Trạng thái ràng buộc : {'HỢP LỆ' if res.is_feasible else 'VI PHẠM'}")
            lines.append(f"  Thời gian chạy (lần) : {res.elapsed_time:.4f} giây")
            if problem.ref_value is not None:
                lines.append(f"  Giá trị tham khảo    : {problem.ref_label}")

            lines.append("\n  Nghiệm tối ưu tìm được:")
            for name, val, unit in zip(problem.var_names, res.best_x, problem.var_units):
                v_str = f"{int(round(val))}" if problem.is_integer else f"{val:.7g}"
                lines.append(f"    - {name:22s} = {v_str} {unit}")

            if problem.extra_metrics_fn is not None:
                lines.append("\n  Thông số kỹ thuật bổ sung:")
                for mk, mv in problem.extra_metrics_fn(res.best_x).items():
                    lines.append(f"    - {mk:28s}: {mv}")

            if problem.constraints_fn is not None:
                g = problem.constraints_fn(res.best_x)
                lines.append("\n  Kiểm tra chi tiết ràng buộc (g_i <= 0 là thỏa mãn):")
                for cname, gv in zip(problem.constraint_names, g):
                    st = "OK" if gv <= 1e-6 else "VI PHẠM"
                    lines.append(f"    - {cname:26s} = {gv:+.6e}   [{st}]")

            if len(runs) >= 2:
                vals = np.array([r.best_objective for r in runs if r.is_feasible], dtype=float)
                if len(vals) == 0:
                    vals = np.array([r.best_objective for r in runs], dtype=float)
                lines.append(
                    f"\n  Thống kê qua {len(runs)} lần chạy (Hợp lệ: {sum(r.is_feasible for r in runs)}/{len(runs)}):"
                )
                lines.append(
                    f"    - Tốt nhất (Best)      : {np.max(vals) if problem.is_maximize else np.min(vals):.6g}"
                )
                lines.append(
                    f"    - Tệ nhất (Worst)      : {np.min(vals) if problem.is_maximize else np.max(vals):.6g}"
                )
                lines.append(f"    - Trung bình (Mean)    : {np.mean(vals):.6g}")
                lines.append(f"    - Độ lệch chuẩn (Std)  : {np.std(vals):.6e}")
            lines.append("")

        self.txt_report.delete("1.0", tk.END)
        self.txt_report.insert("1.0", "\n".join(lines))

    def _copy_report(self):
        text = self.txt_report.get("1.0", tk.END).strip()
        if not text:
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self.lbl_status.configure(text="Đã sao chép bảng kết quả vào Clipboard!")

    def _export_all_figures(self):
        if self._last_problem is None:
            return
        self._stop_anim()
        base_dir = (
            os.path.dirname(os.path.abspath(sys.executable))
            if getattr(sys, "frozen", False)
            else os.path.dirname(os.path.abspath(__file__))
        )
        default_dir = os.path.join(base_dir, "exports")
        os.makedirs(default_dir, exist_ok=True)
        out_dir = filedialog.askdirectory(
            initialdir=default_dir, title="Chọn thư mục lưu hình (PNG 300 DPI)"
        )
        if not out_dir:
            return

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = f"{self._last_problem.key}_{ts}"
        saved = []
        # Dựng độc lập ở kích thước cố định, kể cả các thẻ chưa mở.
        for key in self.figs:
            fig = Figure(figsize=(12, 7), dpi=100)
            if key == "metaphor":
                draw_algorithm_metaphor(
                    fig, self._last_problem, self._last_results, self._anim_frame_idx, self.follow.get()
                )
            else:
                data = self._last_multi_results if key == "stats" else self._last_results
                CHARTS[key](fig, self._last_problem, data)
            path = os.path.join(out_dir, f"{prefix}_{key}.png")
            fig.savefig(path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
            saved.append(path)

        report_path = os.path.join(out_dir, f"{prefix}_report.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(self.txt_report.get("1.0", tk.END))
        saved.append(report_path)

        messagebox.showinfo(
            "Xuất hình thành công",
            f"Đã lưu {len(self.figs)} hình PNG (300 DPI) và file báo cáo vào:\n{out_dir}",
        )
        self.lbl_status.configure(text=f"Đã xuất {len(saved)} tệp.")


if __name__ == "__main__":
    app = GwoMvoApp()
    app.mainloop()
