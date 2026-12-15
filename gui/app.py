"""Simple Tkinter GUI for Part D (loads saved models & references all 3 notebooks)."""

from __future__ import annotations

import ctypes
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageTk

GUI_DIR = Path(__file__).resolve().parent
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))

from data_tasks import (  # noqa: E402
    build_task_b_figure,
    build_task_c_figure,
    get_task_a_notebook_plots,
    load_part_a_artifacts,
    load_part_b_index,
    load_part_c_artifacts,
    predict_part_a,
    predict_part_b,
    predict_part_c,
)


def _fit_photo(img: Image.Image, max_w: int, max_h: int) -> ImageTk.PhotoImage:
    """Scale a PIL image proportionally to fit within (max_w, max_h)."""
    w, h = img.size
    scale = min(max_w / w, max_h / h)
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return ImageTk.PhotoImage(img.resize(new_size, Image.Resampling.LANCZOS))


def _enable_dpi_awareness() -> None:
    """Enable crisp high-DPI rendering on Windows before creating Tk root."""
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:  # noqa: BLE001
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:  # noqa: BLE001
                pass


class SimpleMLGUI(tk.Tk):
    """Clean 3-button GUI showing Predicted vs Real values and notebook plots."""

    def __init__(self) -> None:
        _enable_dpi_awareness()
        super().__init__()
        self.title("ML Project GUI — Saved Models & Notebook Plots")
        dpi = float(self.winfo_fpixels("1i"))
        self._ui_scale = max(1.0, dpi / 96.0)
        self._plot_dpi = max(100, round(dpi))
        win_w = min(int(1180 * self._ui_scale), self.winfo_screenwidth() - 60)
        win_h = min(int(880 * self._ui_scale), self.winfo_screenheight() - 80)
        self.geometry(f"{win_w}x{win_h}")
        self.minsize(min(960, win_w), min(700, win_h))
        self.configure(bg="#f7fafc")

        self.active_task = "task_a"
        self._canvas: FigureCanvasTkAgg | None = None
        self._photo_refs: list[ImageTk.PhotoImage] = []
        self._render_token = 0
        self._result_queue: queue.Queue[tuple[int, bool, Any]] = queue.Queue()

        self._a_idx = 0
        self._a_real_price: float | None = None
        self._a_sample_snapshot: dict[str, str] = {}

        self._b_idx = 0
        self._b_image_path = ""
        self._b_real_label: str | None = None

        self._c_idx = 0
        self._c_real_sentiment: str | None = None
        self._c_sample_text = ""

        self._build_top_buttons()
        self._build_panels()
        self._build_result_banner()
        self._build_plot_area()

        self.after(50, self._poll_queue)
        self._load_next_real_a(render=False)
        self._load_next_real_b(render=False)
        self._load_next_real_c(render=False)
        self.select_task("task_a")

    def _build_top_buttons(self) -> None:
        top = tk.Frame(self, bg="#1a202c", padx=14, pady=10)
        top.pack(fill=tk.X)

        tk.Label(
            top,
            text="Select Task:",
            bg="#1a202c",
            fg="#e2e8f0",
            font=("Segoe UI", 11, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 12))

        self.nav_buttons: dict[str, tk.Button] = {}
        labels = {
            "task_a": "1. Used Cars (Numerical)",
            "task_b": "2. Flowers (Image)",
            "task_c": "3. IMDB Reviews (Text)",
        }
        for key, text in labels.items():
            btn = tk.Button(
                top,
                text=text,
                font=("Segoe UI", 10, "bold"),
                padx=16,
                pady=7,
                bd=0,
                cursor="hand2",
                command=lambda k=key: self.select_task(k),
            )
            btn.pack(side=tk.LEFT, padx=6)
            self.nav_buttons[key] = btn

    def _build_panels(self) -> None:
        self.panel_host = tk.Frame(self, bg="#edf2f7", padx=12, pady=8)
        self.panel_host.pack(fill=tk.X, padx=12, pady=(8, 4))
        self.panels: dict[str, tk.Frame] = {}

        # --- Part A ---
        pa = tk.Frame(self.panel_host, bg="#edf2f7")
        self.a_vars: dict[str, tk.StringVar] = {}
        a_specs = [
            ("vehicle_age", "Age (yrs)", 7, None),
            ("power_ps", "Power (PS)", 7, None),
            ("kilometer", "Kilometer", 9, None),
            ("brand", "Brand", 12, None),
            ("model", "Model", 11, None),
            ("gearbox", "Gearbox", 10, ["manuell", "automatik"]),
            (
                "pred_model",
                "Saved Model",
                26,
                ["KNN Regressor", "Linear Regression (sklearn)", "Linear Regression (From Scratch)"],
            ),
        ]
        for key, lbl, width, choices in a_specs:
            cell = tk.Frame(pa, bg="#edf2f7")
            cell.pack(side=tk.LEFT, padx=(0, 10))
            tk.Label(cell, text=lbl, bg="#edf2f7", fg="#2d3748", font=("Segoe UI", 8, "bold")).pack(anchor="w")
            var = tk.StringVar(value="KNN Regressor" if key == "pred_model" else "")
            self.a_vars[key] = var
            if choices:
                w = ttk.Combobox(cell, textvariable=var, values=choices, width=width, state="readonly")
                if key == "pred_model":
                    w.bind("<<ComboboxSelected>>", lambda _e: self._predict_a())
            else:
                w = ttk.Entry(cell, textvariable=var, width=width)
                w.bind("<Return>", lambda _e: self._predict_a())
            w.pack(anchor="w")

        self.a_extra_cat: dict[str, str] = {}
        tk.Button(
            pa,
            text="Predict Price",
            bg="#2f855a",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=5,
            bd=0,
            cursor="hand2",
            command=self._predict_a,
        ).pack(side=tk.RIGHT, padx=(6, 0), pady=(10, 0))
        tk.Button(
            pa,
            text="Next Real Test Car",
            bg="#2b6cb0",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=5,
            bd=0,
            cursor="hand2",
            command=lambda: self._load_next_real_a(render=True),
        ).pack(side=tk.RIGHT, padx=(6, 0), pady=(10, 0))
        self.panels["task_a"] = pa

        # --- Part B ---
        pb = tk.Frame(self.panel_host, bg="#edf2f7")
        self.b_model_var = tk.StringVar(value="Logistic Regression")
        self.b_file_var = tk.StringVar(value="No image selected")

        cell_m = tk.Frame(pb, bg="#edf2f7")
        cell_m.pack(side=tk.LEFT, padx=(0, 12))
        tk.Label(cell_m, text="Saved Model", bg="#edf2f7", fg="#2d3748", font=("Segoe UI", 8, "bold")).pack(anchor="w")
        cb_b = ttk.Combobox(
            cell_m,
            textvariable=self.b_model_var,
            values=["Logistic Regression", "KNN Classifier", "K-Means"],
            width=22,
            state="readonly",
        )
        cb_b.bind("<<ComboboxSelected>>", lambda _e: self._predict_and_plot_b())
        cb_b.pack(anchor="w")

        tk.Button(
            pb,
            text="Upload Image...",
            bg="#2f855a",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=6,
            bd=0,
            cursor="hand2",
            command=self._upload_image_b,
        ).pack(side=tk.LEFT, padx=(0, 8), pady=(8, 0))

        tk.Button(
            pb,
            text="Next Real Test Flower",
            bg="#2b6cb0",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=6,
            bd=0,
            cursor="hand2",
            command=lambda: self._load_next_real_b(render=True),
        ).pack(side=tk.LEFT, padx=(0, 12), pady=(8, 0))

        tk.Label(pb, textvariable=self.b_file_var, bg="#edf2f7", fg="#4a5568", font=("Segoe UI", 9)).pack(
            side=tk.LEFT, pady=(8, 0)
        )
        self.panels["task_b"] = pb

        # --- Part C ---
        pc = tk.Frame(self.panel_host, bg="#edf2f7")
        self.c_text_var = tk.StringVar(value="")
        self.c_model_var = tk.StringVar(value="Logistic Regression")

        cell_t = tk.Frame(pc, bg="#edf2f7")
        cell_t.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        tk.Label(cell_t, text="Type Movie Review Text", bg="#edf2f7", fg="#2d3748", font=("Segoe UI", 8, "bold")).pack(
            anchor="w"
        )
        ent_c = ttk.Entry(cell_t, textvariable=self.c_text_var, width=56)
        ent_c.bind("<Return>", lambda _e: self._predict_and_plot_c())
        ent_c.pack(fill=tk.X)

        cell_cm = tk.Frame(pc, bg="#edf2f7")
        cell_cm.pack(side=tk.LEFT, padx=(0, 10))
        tk.Label(cell_cm, text="Saved Model", bg="#edf2f7", fg="#2d3748", font=("Segoe UI", 8, "bold")).pack(anchor="w")
        cb_c = ttk.Combobox(
            cell_cm,
            textvariable=self.c_model_var,
            values=["Logistic Regression", "Linear SVM", "Hard Voting Ensemble"],
            width=22,
            state="readonly",
        )
        cb_c.bind("<<ComboboxSelected>>", lambda _e: self._predict_and_plot_c())
        cb_c.pack(anchor="w")

        tk.Button(
            pc,
            text="Predict Sentiment",
            bg="#2f855a",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=5,
            bd=0,
            cursor="hand2",
            command=self._predict_and_plot_c,
        ).pack(side=tk.RIGHT, padx=(6, 0), pady=(10, 0))
        tk.Button(
            pc,
            text="Next Real Test Review",
            bg="#2b6cb0",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=5,
            bd=0,
            cursor="hand2",
            command=lambda: self._load_next_real_c(render=True),
        ).pack(side=tk.RIGHT, padx=(6, 0), pady=(10, 0))
        self.panels["task_c"] = pc

    def _build_result_banner(self) -> None:
        self.pred_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Ready.")

        banner = tk.Frame(self, bg="#bee3f8", padx=14, pady=8)
        banner.pack(fill=tk.X, padx=12, pady=(0, 4))
        tk.Label(
            banner,
            textvariable=self.pred_var,
            bg="#bee3f8",
            fg="#1a365d",
            font=("Segoe UI", 11, "bold"),
            anchor="w",
        ).pack(fill=tk.X)

        sbar = tk.Frame(self, bg="#e2e8f0", padx=14, pady=4)
        sbar.pack(fill=tk.X, padx=12, pady=(0, 4))
        tk.Label(
            sbar,
            textvariable=self.status_var,
            bg="#e2e8f0",
            fg="#2d3748",
            font=("Segoe UI", 9),
            anchor="w",
        ).pack(fill=tk.X)

    def _build_plot_area(self) -> None:
        self.plot_container = tk.Frame(self, bg="white", bd=1, relief=tk.SOLID, padx=8, pady=8)
        self.plot_container.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))

    def _clear_plot_area(self) -> None:
        self._render_token += 1
        if self._canvas is not None:
            self._canvas.get_tk_widget().destroy()
            self._canvas = None
        for child in self.plot_container.winfo_children():
            child.destroy()
        self._photo_refs.clear()

    def select_task(self, task_key: str) -> None:
        """Switch top button, show corresponding controls, and update prediction + plots."""
        self.active_task = task_key
        for k, btn in self.nav_buttons.items():
            btn.configure(bg="#3182ce" if k == task_key else "#2d3748", fg="white" if k == task_key else "#cbd5e0")

        for k, frame in self.panels.items():
            if k == task_key:
                frame.pack(fill=tk.X)
            else:
                frame.pack_forget()

        if task_key == "task_a":
            self._predict_a()
            self._render_notebook_plots_a()
        elif task_key == "task_b":
            self._predict_and_plot_b()
        elif task_key == "task_c":
            self._predict_and_plot_c()

    # --- Part A (100% direct PNGs from part_a_numerical/postpreprocessing.ipynb) ---
    def _load_next_real_a(self, render: bool = True) -> None:
        samples = load_part_a_artifacts()["real_samples"]
        s = samples[self._a_idx % len(samples)]
        self._a_idx += 1

        self.a_vars["vehicle_age"].set(str(s["vehicle_age"]))
        self.a_vars["power_ps"].set(str(s["power_ps"]))
        self.a_vars["kilometer"].set(str(s["kilometer"]))
        self.a_vars["brand"].set(str(s["brand"]))
        self.a_vars["model"].set(str(s["model"]))
        self.a_vars["gearbox"].set(str(s["gearbox"]))
        self.a_extra_cat = {
            "vehicle_type": s["vehicle_type"],
            "fuel_type": s["fuel_type"],
            "not_repaired_damage": s["not_repaired_damage"],
        }
        self._a_real_price = float(s["real_price"])
        self._a_sample_snapshot = {
            k: self.a_vars[k].get() for k in ("vehicle_age", "power_ps", "kilometer", "brand", "model", "gearbox")
        }
        if render:
            self._predict_a()

    def _predict_a(self) -> None:
        try:
            inputs = {k: v.get() for k, v in self.a_vars.items()}
            inputs.update(self.a_extra_cat)
            is_same = all(
                self.a_vars[k].get() == self._a_sample_snapshot.get(k)
                for k in ("vehicle_age", "power_ps", "kilometer", "brand", "model", "gearbox")
            )
            real_val = self._a_real_price if is_same else None
            _, banner = predict_part_a(inputs, real_val)
            self.pred_var.set(banner)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Input Error", str(exc))

    def _render_notebook_plots_a(self) -> None:
        self._clear_plot_area()
        plots = get_task_a_notebook_plots()

        if "comparison" in plots:
            top_row = tk.LabelFrame(
                self.plot_container,
                text="From part_a_numerical/postpreprocessing.ipynb (Cell 38 — Model Comparison)",
                bg="white",
                fg="#2d3748",
                font=("Segoe UI", 9, "bold"),
                padx=6,
                pady=4,
            )
            top_row.pack(fill=tk.X, pady=(0, 8))
            photo = _fit_photo(plots["comparison"], int(1080 * self._ui_scale), int(290 * self._ui_scale))
            self._photo_refs.append(photo)
            tk.Label(top_row, image=photo, bg="white").pack()

        bot_row = tk.LabelFrame(
            self.plot_container,
            text="From part_a_numerical/postpreprocessing.ipynb (Cells 25, 30, 35 — Predicted vs Actual for Each Model)",
            bg="white",
            fg="#2d3748",
            font=("Segoe UI", 9, "bold"),
            padx=6,
            pady=4,
        )
        bot_row.pack(fill=tk.BOTH, expand=True)

        inner = tk.Frame(bot_row, bg="white")
        inner.pack(expand=True)
        for key in ("lr", "knn", "scratch"):
            if key in plots:
                photo = _fit_photo(plots[key], int(355 * self._ui_scale), int(265 * self._ui_scale))
                self._photo_refs.append(photo)
                tk.Label(inner, image=photo, bg="white", bd=1, relief=tk.SOLID).pack(side=tk.LEFT, padx=5, pady=2)

        self.status_var.set(
            "Part A: Exact plots from postpreprocessing.ipynb (Cells 38, 25, 30, 35) | Saved models loaded (no retraining)."
        )

    # --- Part B ---
    def _load_next_real_b(self, render: bool = True) -> None:
        items = load_part_b_index()
        if not items:
            self.b_file_var.set("No local flowers dataset — use 'Upload Image...'")
            if render:
                messagebox.showinfo(
                    "Dataset Not Found",
                    "Local flowers dataset was not found under part_b_images/flowers "
                    "or part_b_images/dataset/flowers. You can still test with 'Upload Image...'.",
                )
            return
        step = max(1, len(items) // 25)
        real_cls, path = items[(self._b_idx * step) % len(items)]
        self._b_idx += 1
        self._b_image_path = str(path)
        self._b_real_label = real_cls
        self.b_file_var.set(f"Image: {path.name} (Real: {real_cls})")
        if render:
            self._predict_and_plot_b()

    def _upload_image_b(self) -> None:
        fp = filedialog.askopenfilename(
            title="Upload a Flower Image",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.webp"), ("All Files", "*.*")],
        )
        if not fp:
            return
        self._b_image_path = fp
        self._b_real_label = None
        self.b_file_var.set(f"Uploaded: {Path(fp).name}")
        self._predict_and_plot_b()

    def _predict_and_plot_b(self) -> None:
        try:
            model_name = self.b_model_var.get()
            if self._b_image_path:
                banner, _ = predict_part_b(self._b_image_path, model_name, self._b_real_label)
                self.pred_var.set(banner)
            else:
                self.pred_var.set("Upload an image or click 'Next Real Test Flower'.")
            img_p, real_l, plot_dpi = self._b_image_path, self._b_real_label, self._plot_dpi
            self._async_render(lambda: build_task_b_figure(model_name, img_p, real_l, dpi=plot_dpi))
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Image Error", str(exc))

    # --- Part C ---
    def _load_next_real_c(self, render: bool = True) -> None:
        samples = load_part_c_artifacts()["real_samples"]
        s = samples[self._c_idx % len(samples)]
        self._c_idx += 1
        self._c_sample_text = s["review"]
        self._c_real_sentiment = s["real_sentiment"]
        self.c_text_var.set(s["review"])
        if render:
            self._predict_and_plot_c()

    def _predict_and_plot_c(self) -> None:
        try:
            txt = self.c_text_var.get()
            model_name = self.c_model_var.get()
            real_s = self._c_real_sentiment if txt == self._c_sample_text else None
            banner = predict_part_c(txt, model_name, real_s)
            self.pred_var.set(banner)
            plot_dpi = self._plot_dpi
            self._async_render(lambda: build_task_c_figure(model_name, dpi=plot_dpi))
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Text Error", str(exc))

    # --- Background Canvas Rendering (Part B & C) ---
    def _async_render(self, fn: Any) -> None:
        self._clear_plot_area()
        token = self._render_token
        self.status_var.set("Loading plots...")

        def worker() -> None:
            try:
                fig, summary = fn()
                self._result_queue.put((token, True, (fig, summary)))
            except Exception as exc:  # noqa: BLE001
                self._result_queue.put((token, False, str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_queue(self) -> None:
        while True:
            try:
                token, ok, payload = self._result_queue.get_nowait()
            except queue.Empty:
                break
            if token != self._render_token:
                continue
            if ok:
                fig, summary = payload
                if self._canvas is not None:
                    self._canvas.get_tk_widget().destroy()
                canvas = FigureCanvasTkAgg(fig, master=self.plot_container)
                canvas.draw()
                canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
                self._canvas = canvas
                self.status_var.set(summary)
            else:
                self.status_var.set(f"Error: {payload}")
                messagebox.showerror("Plot Error", payload)
        self.after(50, self._poll_queue)


def main() -> None:
    app = SimpleMLGUI()
    app.mainloop()


if __name__ == "__main__":
    main()
