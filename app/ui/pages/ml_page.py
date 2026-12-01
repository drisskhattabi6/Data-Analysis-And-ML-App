import queue
import threading
import tkinter as tk
from tkinter import filedialog

import customtkinter as ctk
import pandas as pd
from PIL import Image, ImageDraw

from app.services.export_service import ExportService
from app.services.ml_service import MLService, ModelRun
from app.services.plot_service import PlotService
from app.state import AppState
from app.ui.utils import clear_frame, show_error, show_success


class ToolTip:
    """Small tooltip for an icon-only button."""

    def __init__(self, widget, text: str) -> None:
        self.widget = widget
        self.text = text
        self.window = None
        self.job = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress-1>", self._hide, add="+")
        widget.bind("<Destroy>", self._hide, add="+")

    def _schedule(self, _event=None) -> None:
        self._hide()
        self.job = self.widget.after(500, self._show)

    def _show(self) -> None:
        self.job = None
        if not self.widget.winfo_exists():
            return
        x = self.widget.winfo_rootx()
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 5
        self.window = tk.Toplevel(self.widget)
        self.window.wm_overrideredirect(True)
        self.window.wm_geometry(f"+{x}+{y}")
        tk.Label(
            self.window,
            text=self.text,
            background="#252525",
            foreground="white",
            relief="solid",
            borderwidth=1,
            padx=7,
            pady=4,
            font=("Arial", 10),
        ).pack()

    def _hide(self, _event=None) -> None:
        if self.job is not None:
            try:
                self.widget.after_cancel(self.job)
            except tk.TclError:
                pass
            self.job = None
        if self.window is not None:
            try:
                self.window.destroy()
            except tk.TclError:
                pass
            self.window = None


def make_icon(name: str) -> ctk.CTkImage:
    """Draw icons with Pillow, so no external icon files are required."""
    image = Image.new("RGBA", (48, 48), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    white = "#ffffff"
    width = 3

    def line(points):
        draw.line(points, fill=white, width=width, joint="curve")

    if name == "models":
        for y in (11, 23, 35):
            draw.rectangle((5, y - 4, 13, y + 4), outline=white, width=2)
            line([(19, y), (42, y)])
    elif name == "train":
        draw.polygon([(15, 7), (15, 41), (40, 24)], fill=white)
    elif name == "train_all":
        draw.polygon([(5, 8), (5, 40), (24, 24)], fill=white)
        draw.polygon([(24, 8), (24, 40), (43, 24)], fill=white)
    elif name == "visuals":
        line([(7, 7), (7, 40), (42, 40)])
        draw.rectangle((13, 26, 19, 38), fill=white)
        draw.rectangle((23, 18, 29, 38), fill=white)
        draw.rectangle((33, 10, 39, 38), fill=white)
    elif name == "predict":
        draw.ellipse((6, 6, 30, 30), outline=white, width=width)
        line([(28, 28), (42, 42)])
        line([(18, 11), (18, 25)])
        line([(11, 18), (25, 18)])
    elif name == "save":
        draw.rectangle((7, 6, 41, 42), outline=white, width=width)
        draw.rectangle((14, 7, 33, 19), outline=white, width=2)
        draw.rectangle((14, 27, 34, 41), outline=white, width=2)
    elif name == "export":
        draw.rectangle((7, 6, 30, 40), outline=white, width=width)
        line([(13, 14), (24, 14)])
        line([(13, 21), (24, 21)])
        line([(22, 29), (42, 29)])
        line([(35, 22), (42, 29), (35, 36)])
    elif name in ("results_on", "results_off"):
        draw.rectangle((6, 6, 42, 42), outline=white, width=width)
        line([(13, 15), (35, 15)])
        line([(13, 23), (35, 23)])
        line([(13, 31), (30, 31)])
        if name.endswith("off"):
            line([(5, 43), (43, 5)])
    elif name in ("plots_on", "plots_off"):
        draw.rectangle((6, 7, 42, 41), outline=white, width=width)
        line([(12, 34), (20, 25), (27, 30), (36, 17)])
        if name.endswith("off"):
            line([(5, 43), (43, 5)])
    else:
        raise ValueError(f"Unknown icon: {name}")

    return ctk.CTkImage(light_image=image, dark_image=image, size=(24, 24))


class MLPage(ctk.CTkFrame):
    def __init__(self, parent, state: AppState, controller) -> None:
        super().__init__(parent)
        self.state = state
        self.controller = controller
        self.is_training = False
        self.results_visible = True
        self.visuals_visible = True
        self.displayed_visual_model = None
        self.plot_images = []
        self.plot_aspect_ratios = []
        self._plot_resize_job = None
        self.training_queue = queue.Queue()
        self.icons = {}
        self.tooltips = []

        self.test_size_var = tk.StringVar(self, value="0.2")
        self.selected_model_names: set[str] = set()
        self.model_selection_text = tk.StringVar(self, value="No models selected")
        self.model_var = tk.StringVar(
            self, value=self.state.selected_model or "Choose a trained model"
        )
        self.status_var = tk.StringVar(self, value="Train a model to display results.")

        if not self.state.has_dataset():
            ctk.CTkLabel(
                self,
                text="No dataset loaded.\nGo to the Import Dataset page first.",
                font=("Arial", 20, "bold"),
            ).pack(expand=True)
            return

        if not self.state.target_name or not self.state.target_type:
            ctk.CTkLabel(
                self,
                text="Please configure the target column and task type in the Import Dataset page first.",
                font=("Arial", 18, "bold"),
                wraplength=700,
                justify="center",
            ).pack(expand=True)
            return

        self.available_model_names = MLService.get_model_names(self.state.target_type)
        if self.available_model_names:
            self.selected_model_names = {self.available_model_names[0]}
            self._update_model_selection_text()

        self._build_ui()
        self._configure_trained_model_menu()

    def _icon_button(self, parent, icon: str, tooltip: str, command, **kwargs):
        if icon not in self.icons:
            self.icons[icon] = make_icon(icon)
        button = ctk.CTkButton(
            parent,
            text="",
            image=self.icons[icon],
            width=42,
            height=36,
            command=command,
            **kwargs,
        )
        tip = ToolTip(button, tooltip)
        self.tooltips.append(tip)
        return button, tip

    def _build_ui(self) -> None:
        controls = ctk.CTkFrame(self)
        controls.pack(fill="x", padx=10, pady=10)

        training_row = ctk.CTkFrame(controls, fg_color="transparent")
        training_row.pack(fill="x", padx=5, pady=(5, 2))
        ctk.CTkLabel(training_row, text="Test Size", font=("Arial", 11, "bold")).pack(
            side="left", padx=(8, 5)
        )
        self.test_size_menu = ctk.CTkOptionMenu(
            training_row,
            variable=self.test_size_var,
            values=["0.1", "0.15", "0.2", "0.25", "0.3", "0.35", "0.4", "0.45", "0.5"],
            width=75,
        )
        self.test_size_menu.pack(side="left", padx=5, pady=6)
        ctk.CTkLabel(training_row, text="Models to Train", font=("Arial", 11, "bold")).pack(
            side="left", padx=(12, 5)
        )
        self.select_models_button, _ = self._icon_button(
            training_row, "models", "Choose models", self.open_model_selection_dialog
        )
        self.select_models_button.pack(side="left", padx=4)
        ctk.CTkLabel(training_row, textvariable=self.model_selection_text, anchor="w").pack(
            side="left", padx=(4, 12)
        )
        self.train_selected_button, _ = self._icon_button(
            training_row, "train", "Train selected models", self.train_selected_model,
            fg_color="green", hover_color="#006600",
        )
        self.train_selected_button.pack(side="left", padx=4)
        self.train_all_button, _ = self._icon_button(
            training_row, "train_all", "Train all models", self.train_all_models,
            fg_color="#176B87", hover_color="#12556B",
        )
        self.train_all_button.pack(side="left", padx=4)

        actions_row = ctk.CTkFrame(controls, fg_color="transparent")
        actions_row.pack(fill="x", padx=5, pady=(2, 2))
        ctk.CTkLabel(actions_row, text="Trained Model", font=("Arial", 11, "bold")).pack(
            side="left", padx=(8, 5)
        )
        self.trained_model_menu = ctk.CTkOptionMenu(
            actions_row,
            variable=self.model_var,
            values=["Choose a trained model"],
            width=180,
            command=self._on_trained_model_selected,
        )
        self.trained_model_menu.pack(side="left", padx=5, pady=6)

        for icon, tooltip, command in (
            ("visuals", "Generate and show visualizations", self.show_visuals),
            ("predict", "Predict a sample", self.open_prediction_dialog),
            ("save", "Save model", self.save_model),
            ("export", "Export PDF report", self.export_report),
        ):
            button, _ = self._icon_button(actions_row, icon, tooltip, command)
            button.pack(side="left", padx=3)

        self.toggle_results_button, self.results_tip = self._icon_button(
            actions_row, "results_on", "Hide training results", self.toggle_results
        )
        self.toggle_results_button.pack(side="left", padx=(12, 3))
        self.toggle_visuals_button, self.visuals_tip = self._icon_button(
            actions_row, "plots_on", "Hide visualizations", self.toggle_visuals
        )
        self.toggle_visuals_button.pack(side="left", padx=3)

        ctk.CTkLabel(controls, textvariable=self.status_var, anchor="w").pack(
            fill="x", padx=13, pady=(0, 5)
        )

        self.body = ctk.CTkFrame(self)
        self.body.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.body.grid_rowconfigure(0, weight=1)

        self.results_panel = ctk.CTkFrame(self.body)
        ctk.CTkLabel(
            self.results_panel, text="Model Results", font=("Arial", 17, "bold")
        ).pack(fill="x", padx=10, pady=(10, 5))
        self.results_textbox = ctk.CTkTextbox(
            self.results_panel, wrap="none", font=("Courier", 12)
        )
        self.results_textbox.pack(fill="both", expand=True, padx=8, pady=8)
        self.results_textbox.configure(state="disabled")

        self.visuals_container = ctk.CTkFrame(self.body)
        self.visuals_container.bind("<Configure>", self._schedule_plot_resize, add="+")
        self.empty_body_label = ctk.CTkLabel(
            self.body,
            text="Both panels are hidden. Use the toolbar icons to show them.",
            font=("Arial", 15, "bold"),
            wraplength=500,
        )
        self._show_visuals_placeholder()
        self._update_panel_layout()

    def _update_panel_layout(self) -> None:
        self.results_panel.grid_forget()
        self.visuals_container.grid_forget()
        self.empty_body_label.grid_forget()

        if self.results_visible and self.visuals_visible:
            self.body.grid_columnconfigure(0, weight=1)
            self.body.grid_columnconfigure(1, weight=2)
            self.results_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
            self.visuals_container.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        elif self.results_visible:
            self.body.grid_columnconfigure(0, weight=1)
            self.body.grid_columnconfigure(1, weight=0)
            self.results_panel.grid(row=0, column=0, columnspan=2, sticky="nsew")
        elif self.visuals_visible:
            self.body.grid_columnconfigure(0, weight=1)
            self.body.grid_columnconfigure(1, weight=0)
            self.visuals_container.grid(row=0, column=0, columnspan=2, sticky="nsew")
        else:
            self.body.grid_columnconfigure(0, weight=1)
            self.body.grid_columnconfigure(1, weight=0)
            self.empty_body_label.grid(row=0, column=0, columnspan=2, sticky="nsew")

        for name in ("results_on", "results_off", "plots_on", "plots_off"):
            if name not in self.icons:
                self.icons[name] = make_icon(name)
        self.toggle_results_button.configure(
            image=self.icons["results_on" if self.results_visible else "results_off"]
        )
        self.results_tip.text = "Hide training results" if self.results_visible else "Show training results"
        self.toggle_visuals_button.configure(
            image=self.icons["plots_on" if self.visuals_visible else "plots_off"]
        )
        self.visuals_tip.text = "Hide visualizations" if self.visuals_visible else "Show visualizations"
        self._schedule_plot_resize()

    def toggle_results(self) -> None:
        self.results_visible = not self.results_visible
        self._update_panel_layout()

    def toggle_visuals(self) -> None:
        self.visuals_visible = not self.visuals_visible
        self._update_panel_layout()

    def _configure_trained_model_menu(self) -> None:
        trained_names = [
            name for name in self.state.model_results if name in self.available_model_names
        ]
        if not trained_names:
            self.trained_model_menu.configure(values=["Choose a trained model"])
            self.model_var.set("Choose a trained model")
        else:
            self.trained_model_menu.configure(values=trained_names)
            selected = self.state.selected_model
            if selected not in trained_names:
                selected = trained_names[0]
                self.state.selected_model = selected
            self.model_var.set(selected)
        self._render_result_tabs()

    def _on_trained_model_selected(self, model_name: str) -> None:
        if model_name in self.state.model_results:
            self.state.selected_model = model_name
        self._render_result_tabs()
        if self.displayed_visual_model and self.displayed_visual_model != model_name:
            self._show_visuals_placeholder()

    def _update_model_selection_text(self) -> None:
        count = len(self.selected_model_names)
        self.model_selection_text.set(
            "No models selected" if count == 0 else f"{count} model{'s' if count != 1 else ''} selected"
        )

    def open_model_selection_dialog(self) -> None:
        dialog = ctk.CTkToplevel(self)
        dialog.title("Select Models to Train")
        dialog.geometry("420x540")
        dialog.transient(self.winfo_toplevel())
        dialog.grab_set()
        ctk.CTkLabel(
            dialog, text="Choose one or more models to train", font=("Arial", 17, "bold")
        ).pack(padx=15, pady=(15, 8))
        list_frame = ctk.CTkScrollableFrame(dialog, label_text="Available models")
        list_frame.pack(fill="both", expand=True, padx=15, pady=8)
        check_vars: dict[str, tk.BooleanVar] = {}
        for model_name in self.available_model_names:
            var = tk.BooleanVar(dialog, value=model_name in self.selected_model_names)
            check_vars[model_name] = var
            ctk.CTkCheckBox(list_frame, text=model_name, variable=var).pack(
                anchor="w", padx=10, pady=5
            )

        quick_actions = ctk.CTkFrame(dialog, fg_color="transparent")
        quick_actions.pack(fill="x", padx=15, pady=(4, 0))

        def set_all(value: bool) -> None:
            for variable in check_vars.values():
                variable.set(value)

        ctk.CTkButton(
            quick_actions, text="Select All", width=110, command=lambda: set_all(True)
        ).pack(side="left", padx=(0, 8))
        ctk.CTkButton(
            quick_actions, text="Clear", width=90, command=lambda: set_all(False)
        ).pack(side="left")

        def apply_selection() -> None:
            self.selected_model_names = {
                name for name, variable in check_vars.items() if variable.get()
            }
            self._update_model_selection_text()
            dialog.destroy()

        ctk.CTkButton(dialog, text="Apply Selection", command=apply_selection).pack(
            fill="x", padx=15, pady=15
        )

    def train_selected_model(self) -> None:
        model_names = [
            name for name in self.available_model_names if name in self.selected_model_names
        ]
        if not model_names:
            show_error("Error", "Please choose at least one model to train.")
            return
        self._start_training(model_names)

    def train_all_models(self) -> None:
        self._start_training(self.available_model_names.copy())

    def _start_training(self, model_names: list[str]) -> None:
        if self.is_training:
            return
        if not model_names:
            show_error("Error", "No models are available to train.")
            return
        try:
            test_size = float(self.test_size_var.get())
            if not 0 < test_size < 1:
                raise ValueError
        except ValueError:
            show_error("Error", "Test size must be a number between 0 and 1.")
            return

        dataset_snapshot = self.state.dataset.copy()
        target_name = self.state.target_name
        task_type = self.state.target_type
        self.is_training = True
        self._set_training_controls_enabled(False)
        self.status_var.set(f"Training {len(model_names)} model(s)...")
        threading.Thread(
            target=self._train_worker,
            args=(dataset_snapshot, target_name, task_type, test_size, model_names),
            daemon=True,
        ).start()
        self.after(100, self._poll_training_queue)

    def _set_training_controls_enabled(self, enabled: bool) -> None:
        widget_state = "normal" if enabled else "disabled"
        self.train_selected_button.configure(state=widget_state)
        self.train_all_button.configure(state=widget_state)
        self.select_models_button.configure(state=widget_state)
        self.test_size_menu.configure(state=widget_state)

    def _train_worker(
        self, df: pd.DataFrame, target_name: str, task_type: str,
        test_size: float, model_names: list[str],
    ) -> None:
        # The worker never updates Tk widgets; the main thread reads this queue.
        try:
            results, errors = MLService.train_models(
                df=df, target_name=target_name, task_type=task_type,
                test_size=test_size, model_names=model_names,
            )
            self.training_queue.put(("complete", results, errors))
        except Exception as exc:
            self.training_queue.put(("error", str(exc), None))

    def _poll_training_queue(self) -> None:
        try:
            kind, first, second = self.training_queue.get_nowait()
        except queue.Empty:
            if self.is_training:
                self.after(100, self._poll_training_queue)
            return
        if kind == "complete":
            self._on_training_complete(first, second)
        else:
            self._on_training_error(first)

    def _on_training_complete(
        self, results: dict[str, ModelRun], errors: dict[str, str]
    ) -> None:
        self.is_training = False
        self._set_training_controls_enabled(True)
        if not results:
            self.status_var.set("Training failed.")
            details = "\n".join(f"{name}: {message}" for name, message in errors.items())
            show_error("Training Error", details or "No models could be trained.")
            return

        self.state.model_results.update(results)
        for name in results:
            self.state.model_plot_paths.pop(name, None)
        self.state.selected_model = next(iter(results))
        self._configure_trained_model_menu()
        # Previously displayed plots may be for another model or an older run.
        self._show_visuals_placeholder()
        self.status_var.set(f"Training completed: {len(results)} model(s).")
        if errors:
            details = "\n".join(f"{name}: {message}" for name, message in errors.items())
            show_error(
                "Training Finished with Warnings",
                f"Successfully trained {len(results)} model(s).\n\n"
                f"Some models could not be trained:\n{details}",
            )
        else:
            show_success("Training Complete", f"Successfully trained {len(results)} model(s).")

    def _on_training_error(self, message: str) -> None:
        self.is_training = False
        self._set_training_controls_enabled(True)
        self.status_var.set("Training failed.")
        show_error("Training Error", message)

    def _render_result_tabs(self) -> None:
        model_name = self.model_var.get().strip()
        self.results_textbox.configure(state="normal")
        self.results_textbox.delete("1.0", "end")
        if model_name not in self.state.model_results:
            text = "No trained model results to display yet."
        else:
            text = MLService.format_result_text(self.state.model_results[model_name])
        self.results_textbox.insert("1.0", text)
        self.results_textbox.configure(state="disabled")

    def _get_selected_model_name(self) -> str | None:
        model_name = self.model_var.get().strip()
        return model_name if model_name in self.state.model_results else None

    def _ensure_plot_paths(self, model_name: str) -> list:
        if model_name in self.state.model_plot_paths:
            return self.state.model_plot_paths[model_name]
        model_run = self.state.model_results[model_name]
        full_df = self.state.dataset.dropna(subset=[self.state.target_name]).copy()
        X = full_df.drop(columns=[self.state.target_name])
        y = full_df[self.state.target_name]
        plot_paths = PlotService.create_model_plots(model_run, X, y)
        self.state.model_plot_paths[model_name] = plot_paths
        return plot_paths

    def _show_visuals_placeholder(self) -> None:
        clear_frame(self.visuals_container)
        self.plot_images.clear()
        self.plot_aspect_ratios.clear()
        self.displayed_visual_model = None
        ctk.CTkLabel(
            self.visuals_container,
            text="Choose a trained model, then use the chart icon to generate visualizations.",
            font=("Arial", 15, "bold"), wraplength=450, justify="center",
        ).pack(expand=True, padx=20, pady=20)

    def show_visuals(self) -> None:
        model_name = self._get_selected_model_name()
        if not model_name:
            show_error("Error", "Please choose a trained model first.")
            return
        try:
            plot_paths = self._ensure_plot_paths(model_name)
            self.state.selected_model = model_name
            self._display_plot_grid(plot_paths)
            self.displayed_visual_model = model_name
            if not self.visuals_visible:
                self.visuals_visible = True
                self._update_panel_layout()
            self.status_var.set(f"Showing visuals for: {model_name}")
        except Exception as exc:
            self._show_visuals_placeholder()
            show_error("Visualization Error", str(exc))

    def _display_plot_grid(self, plot_paths: list) -> None:
        clear_frame(self.visuals_container)
        self.plot_images.clear()
        self.plot_aspect_ratios.clear()
        if not plot_paths:
            ctk.CTkLabel(self.visuals_container, text="No visualizations available.").pack(
                expand=True, padx=20, pady=20
            )
            return

        grid = ctk.CTkScrollableFrame(self.visuals_container)
        grid.pack(fill="both", expand=True, padx=5, pady=5)
        grid.grid_columnconfigure(0, weight=1, uniform="plots")
        grid.grid_columnconfigure(1, weight=1, uniform="plots")
        for index, plot_path in enumerate(plot_paths):
            with Image.open(plot_path) as image:
                pil_image = image.convert("RGBA")
            aspect_ratio = pil_image.height / pil_image.width
            ctk_image = ctk.CTkImage(
                light_image=pil_image, dark_image=pil_image, size=(250, max(1, int(250 * aspect_ratio)))
            )
            self.plot_images.append(ctk_image)
            self.plot_aspect_ratios.append(aspect_ratio)
            ctk.CTkLabel(grid, text="", image=ctk_image).grid(
                row=index // 2, column=index % 2, padx=5, pady=5, sticky="nsew"
            )
        self._schedule_plot_resize()

    def _schedule_plot_resize(self, _event=None) -> None:
        if self._plot_resize_job is not None:
            self.after_cancel(self._plot_resize_job)
        self._plot_resize_job = self.after(100, self._resize_plots)

    def _resize_plots(self) -> None:
        self._plot_resize_job = None

        if not self.visuals_visible or not self.plot_images:
            return

        # Tk reports physical pixels, while CTkImage uses scaled dimensions.
        scaling = self._get_widget_scaling()

        container_width = self.visuals_container.winfo_width() / scaling
        container_height = self.visuals_container.winfo_height() / scaling

        # Wait until the panel has been laid out.
        if container_width <= 1 or container_height <= 1:
            return

        # The plot grid has two columns. Fit up to two rows on screen;
        # additional plots remain accessible by scrolling.
        columns = 2
        visible_rows = 1 if len(self.plot_images) <= 2 else 2

        # Reserve space for padding and the scrollbar.
        cell_width = max(1, (container_width - 70) / columns)
        cell_height = max(1, (container_height - 60) / visible_rows)

        for image, ratio in zip(
            self.plot_images,
            self.plot_aspect_ratios,
        ):
            # Preserve the chart's original aspect ratio.
            width = min(cell_width, cell_height / ratio)
            height = width * ratio

            image.configure(
                size=(
                    max(1, int(width)),
                    max(1, int(height)),
                )
            )
        
    def open_prediction_dialog(self) -> None:
        model_name = self._get_selected_model_name()
        if not model_name:
            show_error("Error", "Please choose a trained model first.")
            return
        model_run = self.state.model_results[model_name]
        feature_df = self.state.dataset.drop(columns=[self.state.target_name])
        dialog = ctk.CTkToplevel(self)
        dialog.title(f"Predict Sample - {model_name}")
        dialog.geometry("700x650")
        dialog.transient(self.winfo_toplevel())
        dialog.grab_set()
        ctk.CTkLabel(dialog, text=f"Enter values for {model_name}", font=("Arial", 18, "bold")).pack(
            pady=(15, 10)
        )
        scroll = ctk.CTkScrollableFrame(dialog)
        scroll.pack(fill="both", expand=True, padx=15, pady=10)
        entries = {}
        for feature_name in feature_df.columns:
            row = ctk.CTkFrame(scroll)
            row.pack(fill="x", padx=10, pady=6)
            ctk.CTkLabel(row, text=str(feature_name), width=220, anchor="w").pack(
                side="left", padx=10
            )
            entry = ctk.CTkEntry(row)
            entry.pack(side="left", fill="x", expand=True, padx=10)
            entries[feature_name] = entry
        result_var = tk.StringVar(dialog, value="")
        ctk.CTkLabel(dialog, textvariable=result_var, font=("Arial", 15, "bold")).pack(pady=10)

        def predict_now() -> None:
            try:
                input_row = {}
                for column in feature_df.columns:
                    raw_value = entries[column].get().strip()
                    if raw_value == "":
                        raise ValueError(f"Value required for '{column}'.")
                    input_row[column] = (
                        float(raw_value) if pd.api.types.is_numeric_dtype(feature_df[column])
                        else raw_value
                    )
                prediction = MLService.predict(model_run, input_row)
                if self.state.target_type == "regression":
                    result_var.set(f"Predicted value: {float(prediction):.4f}")
                else:
                    result_var.set(f"Predicted class: {prediction}")
            except Exception as exc:
                show_error("Prediction Error", str(exc))

        ctk.CTkButton(dialog, text="Predict", command=predict_now).pack(pady=(0, 15))

    def save_model(self) -> None:
        model_name = self._get_selected_model_name()
        if not model_name:
            show_error("Error", "Please choose a trained model first.")
            return
        file_path = filedialog.asksaveasfilename(
            defaultextension=".pkl", filetypes=[("Pickle Files", "*.pkl")]
        )
        if not file_path:
            return
        try:
            ExportService.save_model(self.state.model_results[model_name], file_path)
            show_success("Saved", f"Model saved successfully:\n{file_path}")
        except Exception as exc:
            show_error("Save Error", str(exc))

    def export_report(self) -> None:
        model_name = self._get_selected_model_name()
        if not model_name:
            show_error("Error", "Please choose a trained model first.")
            return
        file_path = filedialog.asksaveasfilename(
            defaultextension=".pdf", filetypes=[("PDF Files", "*.pdf")]
        )
        if not file_path:
            return
        try:
            self._ensure_plot_paths(model_name)
            ExportService.export_report(
                self.state, model_name, self.state.model_results[model_name], file_path
            )
            show_success("Saved", f"PDF report exported successfully:\n{file_path}")
        except Exception as exc:
            show_error("Export Error", str(exc))