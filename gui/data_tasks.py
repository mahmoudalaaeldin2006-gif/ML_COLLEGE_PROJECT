"""Saved-model inference and notebook-referenced plot loaders (no retraining)."""

from __future__ import annotations

import base64
import importlib.util
import json
import re
from io import BytesIO
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_ROOT = PROJECT_ROOT / "models"

PART_A_NB = PROJECT_ROOT / "part_a_numerical" / "postpreprocessing.ipynb"
PART_A_SCRATCH_LR = PROJECT_ROOT / "part_a_numerical" / "linear_regression.py"

def _resolve_part_b_dir() -> Path:
    """Locate the Part B flowers dataset directory (supports both notebook and nested layouts)."""
    for candidate in (
        PROJECT_ROOT / "part_b_images" / "flowers",
        PROJECT_ROOT / "part_b_images" / "dataset" / "flowers",
    ):
        if candidate.is_dir():
            return candidate
    return PROJECT_ROOT / "part_b_images" / "flowers"


PART_B_NB = PROJECT_ROOT / "part_b_images" / "Flower_Recognition.ipynb"
PART_B_DIR = _resolve_part_b_dir()
PART_B_OUTPUT = PROJECT_ROOT / "part_b_images" / "output"

PART_C_NB = PROJECT_ROOT / "part_c_text" / "IMDB_Reviews_Classification.ipynb"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
_CACHE: dict[str, Any] = {}


def _extract_pngs_from_notebook(
    nb_path: Path,
    preferred_keywords: tuple[str, ...] = (),
) -> list[tuple[str, Image.Image]]:
    """Read saved `image/png` outputs directly from a Jupyter notebook's cells."""
    if not nb_path.is_file():
        return []
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    results: list[tuple[str, Image.Image]] = []
    for idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if preferred_keywords and not any(kw in src for kw in preferred_keywords):
            continue
        titles = [l.strip() for l in src.splitlines() if "title(" in l.lower() or "suptitle(" in l.lower()]
        label = titles[0] if titles else f"Cell {idx}"
        for out in cell.get("outputs", []):
            data = out.get("data", {})
            if "image/png" in data:
                raw = base64.b64decode(data["image/png"])
                img = Image.open(BytesIO(raw)).copy()
                results.append((f"Notebook Cell {idx}: {label}", img))
    return results


def get_task_a_notebook_plots() -> dict[str, Image.Image]:
    """Extract Part A plots directly from part_a_numerical/postpreprocessing.ipynb."""
    if "nb_plots_a" not in _CACHE:
        nb = json.loads(PART_A_NB.read_text(encoding="utf-8"))
        named: dict[str, Image.Image] = {}
        for key, cell_idx in [("comparison", 38), ("lr", 25), ("knn", 30), ("scratch", 35)]:
            if cell_idx < len(nb["cells"]):
                for out in nb["cells"][cell_idx].get("outputs", []):
                    data = out.get("data", {})
                    if "image/png" in data:
                        named[key] = Image.open(BytesIO(base64.b64decode(data["image/png"]))).copy()
                        break
        _CACHE["nb_plots_a"] = named
    return _CACHE["nb_plots_a"]


def get_task_b_notebook_eval_pngs() -> list[tuple[str, Image.Image]]:
    """Return Phase 5/6/8 evaluation PNGs from Flower_Recognition.ipynb if executed."""
    if "nb_plots_b_eval" not in _CACHE:
        plots = _extract_pngs_from_notebook(
            PART_B_NB,
            preferred_keywords=("phase5_logreg_tuning_curve", "phase6_knn_accuracy_vs_k", "test_cm_"),
        )
        if PART_B_OUTPUT.is_dir():
            for name in ("test_cm_logreg.png", "test_cm_knn.png", "test_cm_kmeans.png", "phase5_logreg_tuning_curve.png"):
                p = PART_B_OUTPUT / name
                if p.is_file():
                    with Image.open(p) as im:
                        plots.append((name, im.copy()))
        _CACHE["nb_plots_b_eval"] = plots
    return _CACHE["nb_plots_b_eval"]


def get_task_c_notebook_eval_pngs() -> list[tuple[str, Image.Image]]:
    """Return Section 6 comparison/evaluation PNGs from IMDB_Reviews_Classification.ipynb if executed."""
    if "nb_plots_c_eval" not in _CACHE:
        _CACHE["nb_plots_c_eval"] = _extract_pngs_from_notebook(
            PART_C_NB,
            preferred_keywords=(
                "Final Test Performance Comparison",
                "Per-Class F1-Score Comparison",
                "Test Confusion Matrix",
            ),
        )
    return _CACHE["nb_plots_c_eval"]


def _load_scratch_lr_model():
    """Load saved from-scratch LinearRegression parameters and its preprocessor."""
    if "part_a_scratch" not in _CACHE:
        spec = importlib.util.spec_from_file_location("custom_linear_regression", PART_A_SCRATCH_LR)
        if spec is None or spec.loader is None:
            raise FileNotFoundError(f"Cannot load {PART_A_SCRATCH_LR}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        state = joblib.load(MODELS_ROOT / "part_a" / "scratch_linear_regression.joblib")
        obj = mod.LinearRegression(fit_intercept=state["fit_intercept"], degree=state["degree"])
        obj.coef_ = state["coef_"]
        obj.intercept_ = state["intercept_"]
        obj.n_features_in_ = state["n_features_in_"]
        obj.n_features_out_ = state["n_features_out_"]
        obj.n_outputs_ = state["n_outputs_"]
        obj.is_fitted_ = True
        _CACHE["part_a_scratch"] = (obj, state["preprocessor"])
    return _CACHE["part_a_scratch"]


def load_part_a_artifacts() -> dict[str, Any]:
    """Load Part A saved models, preprocessors, real test samples, and metrics."""
    if "part_a" not in _CACHE:
        pa_dir = MODELS_ROOT / "part_a"
        scratch_obj, scratch_prep = _load_scratch_lr_model()
        _CACHE["part_a"] = {
            "lr_bundle": joblib.load(pa_dir / "linear_regression.joblib"),
            "knn_bundle": joblib.load(pa_dir / "knn_regressor.joblib"),
            "scratch": scratch_obj,
            "scratch_prep": scratch_prep,
            "metrics": json.loads((pa_dir / "part_a_metrics.json").read_text(encoding="utf-8")),
            "real_samples": json.loads((pa_dir / "part_a_real_samples.json").read_text(encoding="utf-8")),
        }
    return _CACHE["part_a"]


def predict_part_a(inputs: dict[str, str], real_price: float | None = None) -> tuple[float, str]:
    """Predict car price from user inputs using a saved model; format Predicted vs Real."""
    age = float(inputs["vehicle_age"])
    power = float(inputs["power_ps"])
    km = float(inputs["kilometer"])
    brand = str(inputs["brand"]).strip().lower() or "volkswagen"
    model_name = str(inputs["model"]).strip().lower() or "golf"
    gearbox = str(inputs["gearbox"]).strip().lower() or "manuell"
    chosen_model = str(inputs["pred_model"])

    if not (0.0 <= age <= 80.0):
        raise ValueError("Age must be between 0 and 80 years.")
    if not (20.0 <= power <= 1000.0):
        raise ValueError("Power (PS) must be between 20 and 1000.")
    if not (0.0 <= km <= 500_000.0):
        raise ValueError("Kilometer must be between 0 and 500,000.")

    row = pd.DataFrame(
        [
            {
                "vehicle_type": str(inputs.get("vehicle_type", "limousine")),
                "gearbox": gearbox,
                "power_ps": power,
                "model": model_name,
                "kilometer": km,
                "fuel_type": str(inputs.get("fuel_type", "benzin")),
                "brand": brand,
                "not_repaired_damage": str(inputs.get("not_repaired_damage", "nein")),
                "vehicle_age": age,
                "plz_region": "5",
                "brand_model": f"{brand}_{model_name}",
                "kw_damage": 0,
                "kw_sport": 0,
                "kw_awd": 0,
                "kw_cabrio_or_panorama": 0,
                "kw_leather_navi": 0,
            }
        ]
    )

    art = load_part_a_artifacts()
    if chosen_model == "KNN Regressor":
        b = art["knn_bundle"]
        pred = float(b["model"].predict(b["preprocessor"].transform(row).astype(np.float32))[0])
    elif chosen_model == "Linear Regression (sklearn)":
        b = art["lr_bundle"]
        pred = float(b["model"].predict(b["preprocessor"].transform(row))[0])
    elif chosen_model == "Linear Regression (From Scratch)":
        pred = float(art["scratch"].predict(art["scratch_prep"].transform(row).astype(np.float64))[0])
    else:
        raise ValueError(f"Unknown model: {chosen_model}")

    pred = max(0.0, pred)
    real_str = f"{real_price:,.0f} EUR" if real_price is not None else "Custom Input (N/A)"
    text = f"Predicted Value: {pred:,.0f} EUR   |   Real Value: {real_str}   ({chosen_model})"
    return pred, text


def load_part_b_index() -> list[tuple[str, Path]]:
    """Return held-out test split (648 images) matching Flower_Recognition.ipynb Cell 14."""
    if "part_b_list" not in _CACHE:
        if not PART_B_DIR.is_dir():
            _CACHE["part_b_list"] = []
            return _CACHE["part_b_list"]

        from sklearn.model_selection import train_test_split

        items: list[tuple[str, Path]] = []
        labels: list[str] = []
        for class_dir in sorted(PART_B_DIR.iterdir()):
            if class_dir.is_dir():
                for p in sorted(class_dir.iterdir()):
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                        items.append((class_dir.name, p))
                        labels.append(class_dir.name)
        if not items:
            _CACHE["part_b_list"] = []
            return _CACHE["part_b_list"]
        _, rem_items, _, rem_labels = train_test_split(
            items, labels, test_size=0.30, random_state=2006, stratify=labels
        )
        _, test_items, _, _ = train_test_split(
            rem_items, rem_labels, test_size=0.50, random_state=42, stratify=rem_labels
        )
        _CACHE["part_b_list"] = test_items
    return _CACHE["part_b_list"]


def load_part_b_artifacts() -> dict[str, Any]:
    """Load Part B saved classifier models, preprocessing pipeline, and test metrics."""
    if "part_b" not in _CACHE:
        pb_dir = MODELS_ROOT / "part_b"
        _CACHE["part_b"] = {
            "logreg": joblib.load(pb_dir / "best_logreg_model.joblib"),
            "knn": joblib.load(pb_dir / "best_knn_model.joblib"),
            "kmeans": joblib.load(pb_dir / "best_kmeans_model.joblib"),
            "cluster_to_idx": joblib.load(pb_dir / "kmeans_cluster_to_label.joblib"),
            "pipeline": joblib.load(pb_dir / "feature_pipeline.joblib"),
            "label_encoder": joblib.load(pb_dir / "label_encoder.joblib"),
            "eval": json.loads((pb_dir / "part_b_eval.json").read_text(encoding="utf-8")),
        }
    return _CACHE["part_b"]


def extract_flower_features_single(img: Image.Image, target_size: tuple[int, int] = (192, 192)) -> tuple[np.ndarray, np.ndarray]:
    """192x192 centered fit + skimage HOG & 2x2 Spatial HSV (matching Flower_Recognition.ipynb)."""
    from skimage.color import rgb2hsv
    from skimage.feature import hog

    img_resized = ImageOps.fit(img.convert("RGB"), target_size, method=Image.Resampling.LANCZOS)
    img_array = np.asarray(img_resized, dtype=np.float32) / 255.0

    hog_vec = np.asarray(
        hog(
            img_array,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            channel_axis=-1,
        ),
        dtype=np.float32,
    )

    hsv_image = rgb2hsv(img_array)
    height, width, _ = hsv_image.shape
    hists = []
    for row in range(2):
        for col in range(2):
            y1, y2 = row * height // 2, (row + 1) * height // 2
            x1, x2 = col * width // 2, (col + 1) * width // 2
            region = hsv_image[y1:y2, x1:x2]
            hist, _ = np.histogramdd(
                region.reshape(-1, 3),
                bins=(18, 8, 4),
                range=[(0, 1), (0, 1), (0, 1)],
            )
            hist = hist.astype(np.float32)
            hist /= hist.sum() + 1e-8
            hists.append(hist.flatten())
    color_vec = np.concatenate(hists).astype(np.float32)

    return hog_vec, color_vec


def predict_part_b(image_path: str, model_name: str, real_label: str | None = None) -> tuple[str, np.ndarray]:
    """Predict flower class for an image using saved models; return banner text & full-res preview."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    art = load_part_b_artifacts()
    classes = set(art["eval"]["class_names"])
    if real_label is None and path.parent.name.lower() in classes:
        real_label = path.parent.name.lower()

    with Image.open(path) as im:
        im_oriented = ImageOps.exif_transpose(im)
        hog_vec, color_vec = extract_flower_features_single(im_oriented)
        preview_im = im_oriented.convert("RGB")
        preview_im.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        preview_arr = np.asarray(preview_im)

    pipe = art["pipeline"]
    feat_hog_pca = pipe["pca"].transform(pipe["hog_scaler"].transform(hog_vec.reshape(1, -1)))
    feat_comb = pipe["norm_comb"].transform(
        np.hstack([pipe["norm_hog"].transform(feat_hog_pca), pipe["norm_color"].transform(color_vec.reshape(1, -1))])
    )
    le = art["label_encoder"]

    if model_name == "Logistic Regression":
        probs = art["logreg"].predict_proba(feat_comb)[0]
        idx = int(np.argmax(probs))
        pred_label = f"{le.inverse_transform([idx])[0].upper()} ({probs[idx]*100:.1f}%)"
    elif model_name == "KNN Classifier":
        probs = art["knn"].predict_proba(feat_comb)[0]
        idx = int(np.argmax(probs))
        pred_label = f"{le.inverse_transform([idx])[0].upper()} ({probs[idx]*100:.1f}%)"
    elif model_name == "K-Means":
        cid = int(art["kmeans"].predict(feat_comb)[0])
        idx = art["cluster_to_idx"][cid]
        pred_label = f"{le.inverse_transform([idx])[0].upper()} (Cluster {cid})"
    else:
        raise ValueError(f"Unknown model: {model_name}")

    real_str = real_label.upper() if real_label else "External Image (N/A)"
    text = f"Predicted Value: {pred_label}   |   Real Value: {real_str}   ({model_name})"
    return text, preview_arr


def build_task_b_figure(
    model_name: str,
    image_path: str | None = None,
    real_label: str | None = None,
    dpi: int = 120,
) -> tuple[Figure, str]:
    """Build Part B 1x2 figure: Image Preview + Notebook Phase 8 Accuracy Comparison."""
    art = load_part_b_artifacts()
    eval_data = art["eval"]
    nb_eval_pngs = get_task_b_notebook_eval_pngs()

    fig = Figure(figsize=(10.2, 4.7), dpi=dpi, constrained_layout=True)
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.1, 1.0]})

    # Left: Uploaded / Test Flower Image Preview
    if image_path and Path(image_path).is_file():
        pred_banner, preview_arr = predict_part_b(image_path, model_name, real_label)
        ax1.imshow(preview_arr, interpolation="lanczos")
        ax1.set_title(pred_banner.replace("   |   ", "\n"), fontsize=9.5)
        ax1.axis("off")
    else:
        ax1.text(0.5, 0.5, "Click 'Upload Image...'\nor 'Next Real Flower'", ha="center", va="center", fontsize=11)
        ax1.axis("off")

    # Right: Accuracy Comparison (directly from Flower_Recognition.ipynb Phase 8 if available, else notebook-exact chart)
    comp_models = ["Logistic Regression", "KNN Classifier", "K-Means"]
    short_names = ["Logistic\nRegression", "KNN\nClassifier", "K-Means\n(Cluster)"]
    accs = [eval_data["models"][name]["accuracy"] * 100.0 for name in comp_models]
    f1s = [eval_data["models"][name]["macro_f1"] for name in comp_models]
    bars = ax2.bar(short_names, accs, color=["#2b6cb0", "#d97706", "#2f855a"], width=0.58)
    for bar, name, acc_v, f1_v in zip(bars, comp_models, accs, f1s):
        label_txt = f"Acc = {acc_v:.2f}%\nMacro F1 = {f1_v:.3f}"
        if name == "K-Means":
            sil_val = eval_data["models"]["K-Means"].get(
                "silhouette_score", eval_data["models"]["K-Means"].get("silhouette_cosine", 0.0)
            )
            label_txt += f"\nSil = {sil_val:.3f}"
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2.0,
            label_txt,
            ha="center",
            va="bottom",
            color="#1a202c",
            fontweight="bold",
            fontsize=8.0,
        )
    ax2.set_ylim(0, 115)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_title("Part B: Model Accuracy Comparison\n(Ref: Flower_Recognition.ipynb — Phase 8.6)", fontsize=10)
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.grid(axis="y", alpha=0.25)

    src_note = (
        f"Loaded {len(nb_eval_pngs)} PNG(s) from notebook"
        if nb_eval_pngs
        else "Ref: Flower_Recognition.ipynb Phase 8.6"
    )
    summary = (
        f"Part B ({src_note}) | "
        f"Test Acc: LR={eval_data['models']['Logistic Regression']['accuracy']*100:.1f}%, "
        f"KNN={eval_data['models']['KNN Classifier']['accuracy']*100:.1f}%, "
        f"K-Means={eval_data['models']['K-Means']['accuracy']*100:.1f}%"
    )
    return fig, summary


def clean_imdb_text(text: str) -> str:
    """Match Part C notebook cleaning: BeautifulSoup HTML strip, URL strip, whitespace norm."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(str(text), "html.parser")
    for tag in soup(["script", "style", "img"]):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)
    text = re.sub(r"http?://\S+|www\.\S+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def load_part_c_artifacts() -> dict[str, Any]:
    """Load Part C saved models, TF-IDF vectorizer, real test samples, and test metrics."""
    if "part_c" not in _CACHE:
        pc_dir = MODELS_ROOT / "part_c"
        _CACHE["part_c"] = {
            "logreg": joblib.load(pc_dir / "lr_sentiment_model.joblib"),
            "svm": joblib.load(pc_dir / "svm_sentiment_model.joblib"),
            "ensemble": joblib.load(pc_dir / "ensemble_sentiment_model.joblib"),
            "vectorizer": joblib.load(pc_dir / "tfidf_vectorizer.joblib"),
            "eval": json.loads((pc_dir / "part_c_eval.json").read_text(encoding="utf-8")),
            "real_samples": json.loads((pc_dir / "part_c_real_samples.json").read_text(encoding="utf-8")),
        }
    return _CACHE["part_c"]


def predict_part_c(review_text: str, model_name: str, real_sentiment: str | None = None) -> str:
    """Predict sentiment from user-entered review text using loaded saved model."""
    text = str(review_text).strip()
    if not text:
        raise ValueError("Please enter a movie review to predict.")

    art = load_part_c_artifacts()
    vec = art["vectorizer"].transform([clean_imdb_text(text)])

    if model_name == "Logistic Regression":
        probs = art["logreg"].predict_proba(vec)[0]
        label = "POSITIVE" if probs[1] >= 0.5 else "NEGATIVE"
        pred_str = f"{label} ({max(probs)*100:.1f}%)"
    elif model_name == "Linear SVM":
        score = float(art["svm"].decision_function(vec)[0])
        label = "POSITIVE" if score >= 0.0 else "NEGATIVE"
        pred_str = f"{label} (margin={abs(score):.2f})"
    elif model_name == "Hard Voting Ensemble":
        pred_idx = int(art["ensemble"].predict(vec)[0])
        label = "POSITIVE" if pred_idx == 1 else "NEGATIVE"
        pred_str = f"{label} (Hard Vote: LR + SVM)"
    else:
        raise ValueError(f"Unknown model: {model_name}")

    real_str = real_sentiment.upper() if real_sentiment else "Custom Input (N/A)"
    return f"Predicted Value: {pred_str}   |   Real Value: {real_str}   ({model_name})"


def build_task_c_figure(model_name: str, dpi: int = 120) -> tuple[Figure, str]:
    """Build Part C 1x2 figure matching IMDB_Reviews_Classification.ipynb Section 6.4-6.8."""
    art = load_part_c_artifacts()
    eval_data = art["eval"]
    m = eval_data["models"][model_name]
    nb_eval_pngs = get_task_c_notebook_eval_pngs()

    fig = Figure(figsize=(10.2, 4.7), dpi=dpi, constrained_layout=True)
    ax1, ax2 = fig.subplots(1, 2)

    # Left: Test Confusion Matrix (Section 6.4 - 6.6)
    cm = np.array(m["confusion_matrix"])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["negative", "positive"],
        yticklabels=["negative", "positive"],
        cbar=False,
        ax=ax1,
    )
    ax1.set_title(
        f"{model_name} — Test Confusion Matrix\n"
        f"(Ref: IMDB_Reviews_Classification.ipynb | Acc={m['accuracy']*100:.2f}%)",
        fontsize=9.5,
    )
    ax1.set_xlabel("Predicted label")
    ax1.set_ylabel("True label")

    # Right: Notebook Section 6.8 Cell 137 "Final Test Performance Comparison"
    comp_models = ["Logistic Regression", "Linear SVM", "Hard Voting Ensemble"]
    short_names = ["Logistic\nRegression", "Linear\nSVM", "Hard Voting\nEnsemble"]
    accs, macro_f1s, weighted_f1s = [], [], []
    for name in comp_models:
        md = eval_data["models"][name]
        accs.append(md["accuracy"])
        macro_f1s.append(md["macro_f1"])
        cm_m = np.array(md["confusion_matrix"])
        sup_neg, sup_pos = int(cm_m[0].sum()), int(cm_m[1].sum())
        wf1 = (
            sup_neg * md["per_class"]["negative"]["f1"]
            + sup_pos * md["per_class"]["positive"]["f1"]
        ) / (sup_neg + sup_pos)
        weighted_f1s.append(wf1)

    x_pos = np.arange(len(comp_models))
    w = 0.25
    b1 = ax2.bar(x_pos - w, accs, width=w, label="Accuracy", color="#1f77b4")
    b2 = ax2.bar(x_pos, macro_f1s, width=w, label="Macro F1", color="#ff7f0e")
    b3 = ax2.bar(x_pos + w, weighted_f1s, width=w, label="Weighted F1", color="#2ca02c")
    for container in (b1, b2, b3):
        ax2.bar_label(container, fmt="%.4f", padding=3, fontsize=7, rotation=90)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(short_names, fontsize=8.5)
    ax2.set_ylim(0.85, 1.0)
    ax2.set_title("Final Test Performance Comparison\n(Ref: IMDB_Reviews_Classification.ipynb — Cell 137)", fontsize=9.5)
    ax2.set_xlabel("Model")
    ax2.set_ylabel("Score")
    ax2.legend(title="Metrics", fontsize=7.5, title_fontsize=8, loc="upper center", ncol=3)
    ax2.grid(axis="y", alpha=0.3)

    lr_acc = eval_data["models"]["Logistic Regression"]["accuracy"] * 100
    svm_acc = eval_data["models"]["Linear SVM"]["accuracy"] * 100
    ens_acc = eval_data["models"]["Hard Voting Ensemble"]["accuracy"] * 100
    src_note = (
        f"Loaded {len(nb_eval_pngs)} PNG(s) from notebook"
        if nb_eval_pngs
        else "Ref: IMDB_Reviews_Classification.ipynb Cell 137"
    )
    summary = (
        f"Part C ({src_note}) | Vocab={eval_data['vocab_size']:,} | "
        f"Test Acc: LogReg={lr_acc:.2f}%, Linear SVM={svm_acc:.2f}%, Ensemble={ens_acc:.2f}%"
    )
    return fig, summary
