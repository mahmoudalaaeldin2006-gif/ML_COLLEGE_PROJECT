"""Offline training and export script for all 3 parts (run once, outside the GUI).

Matches the exact preprocessing, train/val/test splits, and tuned hyperparameters
from the project notebooks, evaluates once on the test set, and saves all models
and test metrics into `models/` so the GUI strictly loads saved models without
retraining.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression as SklearnLinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import KFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    Normalizer,
    OneHotEncoder,
    PolynomialFeatures,
    StandardScaler,
    TargetEncoder,
)
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_ROOT = PROJECT_ROOT / "models"
GUI_DIR = Path(__file__).resolve().parent
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))

from data_tasks import PART_B_DIR, clean_imdb_text, extract_flower_features_single  # noqa: E402


def _prepare_part_a_dataframe() -> tuple[pd.DataFrame, pd.Series]:
    """Reproduce exact cleaning & feature engineering from postpreprocessing.ipynb."""
    raw = pd.read_csv(PROJECT_ROOT / "part_a_numerical" / "autos.csv", encoding="cp1252", low_memory=False)
    raw.columns = [
        "date_crawled", "name", "seller", "offer_type", "price", "abtest",
        "vehicle_type", "year_of_registration", "gearbox", "power_ps", "model",
        "kilometer", "month_of_registration", "fuel_type", "brand",
        "not_repaired_damage", "date_created", "num_of_pictures", "postal_code", "last_seen",
    ]
    clean_df = raw.loc[
        (raw["offer_type"] == "Angebot")
        & (raw["seller"] == "privat")
        & raw["price"].between(150, 150_000)
        & raw["year_of_registration"].between(1950, 2016)
        & raw["power_ps"].between(20, 600)
        & ~((raw["year_of_registration"] == 2016) & (raw["month_of_registration"] > 4))
    ].copy()

    name_lower_raw = clean_df["name"].fillna("").str.lower()
    parts_mask = name_lower_raw.str.contains(r"schlacht|ersatzteil|ausschlacht|einzelteil|teiletr", regex=True)
    clean_df = clean_df.loc[~parts_mask].copy()

    dedup_cols = [c for c in clean_df.columns if c not in ("date_crawled", "last_seen", "date_created")]
    clean_df = clean_df.drop_duplicates(subset=dedup_cols).reset_index(drop=True)

    month_clean = clean_df["month_of_registration"].replace(0, 6)
    clean_df["vehicle_age"] = ((2016 + 4 / 12) - (clean_df["year_of_registration"] + month_clean / 12.0)).clip(lower=0.0)
    clean_df["plz_region"] = clean_df["postal_code"].astype(str).str.zfill(5).str[0]
    clean_df["brand_model"] = clean_df["brand"].fillna("missing") + "_" + clean_df["model"].fillna("missing")

    name_lower = clean_df["name"].fillna("").str.lower()
    clean_df["kw_damage"] = name_lower.str.contains(
        r"unfall|motorschaden|getriebeschaden|defekt|bastler|hagelschaden|schaden", regex=True
    ).astype(int)
    clean_df["kw_sport"] = name_lower.str.contains(
        r"(?:^|[^a-z0-9])(?:amg|gti|gtd|r32|rs\d?|s3|s4|s5|s6|m3|m5|m6|cupra|opc|brabus|alpina|jcw|type_r|v6|v8)(?:$|[^a-z0-9])",
        regex=True,
    ).astype(int)
    clean_df["kw_awd"] = name_lower.str.contains(
        r"quattro|4matic|xdrive|4motion|allrad|4x4|awd|syncro", regex=True
    ).astype(int)
    clean_df["kw_cabrio_or_panorama"] = name_lower.str.contains(
        r"cabrio|roadster|panorama|pano|schiebedach", regex=True
    ).astype(int)
    clean_df["kw_leather_navi"] = name_lower.str.contains(
        r"leder|navi|xenon|bixenon|bi_xenon|led", regex=True
    ).astype(int)

    drop_cols = [
        "date_crawled", "date_created", "last_seen", "num_of_pictures",
        "seller", "offer_type", "abtest", "name", "postal_code",
        "year_of_registration", "month_of_registration",
    ]
    model_df = clean_df.drop(columns=drop_cols)
    return model_df.drop(columns=["price"]), model_df["price"]


def _build_knn_preprocessor() -> ColumnTransformer:
    numeric_features = ["vehicle_age", "power_ps", "kilometer"]
    flag_features = ["kw_damage", "kw_sport", "kw_awd", "kw_cabrio_or_panorama", "kw_leather_navi"]
    knn_low_card = ["vehicle_type", "gearbox", "fuel_type", "not_repaired_damage"]
    knn_high_card = ["brand", "model", "brand_model"]
    cv = KFold(5, shuffle=True, random_state=42)

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features),
            ("high_cat", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="missing")), ("target_enc", TargetEncoder(target_type="continuous", cv=cv)), ("scaler", StandardScaler())]), knn_high_card),
            ("flags", "passthrough", flag_features),
            ("low_cat", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="missing")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), knn_low_card),
        ],
        verbose_feature_names_out=False,
    )


def _build_linear_preprocessor(degree: int = 3) -> ColumnTransformer:
    numeric_features = ["vehicle_age", "power_ps", "kilometer"]
    flag_features = ["kw_damage", "kw_sport", "kw_awd", "kw_cabrio_or_panorama", "kw_leather_navi"]
    lin_low_card = ["vehicle_type", "gearbox", "fuel_type", "not_repaired_damage", "plz_region", "brand"]
    lin_te_cols = ["brand", "model", "brand_model", "vehicle_type", "fuel_type", "gearbox", "not_repaired_damage"]
    cv = KFold(5, shuffle=True, random_state=42)

    poly_block = Pipeline([
        ("sub", ColumnTransformer(
            transformers=[
                ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features),
                ("te", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="missing")), ("target_enc", TargetEncoder(target_type="continuous", cv=cv)), ("scaler", StandardScaler())]), lin_te_cols),
            ],
            verbose_feature_names_out=False,
        )),
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("poly_scaler", StandardScaler()),
    ])
    ohe_block = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("poly_num_te", poly_block, numeric_features + lin_te_cols),
            ("flags", "passthrough", flag_features),
            ("ohe_cat", ohe_block, lin_low_card),
        ],
        verbose_feature_names_out=False,
    )


def build_part_a_models() -> None:
    """Train, tune on val, refit on train+val, evaluate on test, and save Part A models."""
    t0 = time.time()
    out_dir = MODELS_ROOT / "part_a"
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y = _prepare_part_a_dataframe()
    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.15 / 0.85, random_state=42)

    # 1. Sklearn Linear Regression (tune degree on validation set -> degree=3, refit on train+val)
    best_deg = 3
    best_val_rmse = float("inf")
    for deg in (1, 2, 3):
        lp = _build_linear_preprocessor(degree=deg)
        X_tr_l = lp.fit_transform(X_train, y_train)
        X_va_l = lp.transform(X_val)
        m = SklearnLinearRegression()
        m.fit(X_tr_l, y_train)
        vrmse = float(np.sqrt(mean_squared_error(y_val, m.predict(X_va_l))))
        if vrmse < best_val_rmse:
            best_val_rmse = vrmse
            best_deg = deg

    final_lin_prep = _build_linear_preprocessor(degree=best_deg)
    X_tv_lin = final_lin_prep.fit_transform(X_train_val, y_train_val)
    X_te_lin = final_lin_prep.transform(X_test)
    linear_model = SklearnLinearRegression()
    linear_model.fit(X_tv_lin, y_train_val)
    lr_test_pred = linear_model.predict(X_te_lin)

    # 2. Compact KNN preprocessor refit on train+val (matching postpreprocessing.ipynb)
    final_knn_prep = _build_knn_preprocessor()
    X_tv_knn = final_knn_prep.fit_transform(X_train_val, y_train_val).astype(np.float32)
    X_te_knn = final_knn_prep.transform(X_test).astype(np.float32)

    # Tune k on validation split using train-only preprocessor (matching postpreprocessing.ipynb Cell 27: min Val MAE)
    knn_val_prep = _build_knn_preprocessor()
    X_tr_k = knn_val_prep.fit_transform(X_train, y_train).astype(np.float32)
    X_va_k = knn_val_prep.transform(X_val).astype(np.float32)
    best_k, best_w, best_k_mae = 9, "distance", float("inf")
    for k in (5, 7, 9, 11, 15, 21):
        cand = KNeighborsRegressor(n_neighbors=k, weights="distance", p=2, n_jobs=-1)
        cand.fit(X_tr_k, y_train)
        vmae = float(mean_absolute_error(y_val, cand.predict(X_va_k)))
        if vmae < best_k_mae:
            best_k_mae = vmae
            best_k = k

    knn_model = KNeighborsRegressor(n_neighbors=best_k, weights=best_w, p=2, n_jobs=-1)
    knn_model.fit(X_tv_knn, y_train_val)
    knn_test_pred = knn_model.predict(X_te_knn)

    # 3. Bonus: From-Scratch Linear Regression (degree=2, 629 features, matching notebook!)
    scratch_path = PROJECT_ROOT / "part_a_numerical" / "linear_regression.py"
    spec = importlib.util.spec_from_file_location("custom_linear_regression", scratch_path)
    scratch_mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(scratch_mod)
    ScratchLR = scratch_mod.LinearRegression

    scratch_model = ScratchLR(fit_intercept=True, degree=2)
    scratch_model.fit(X_tv_knn.astype(np.float64), y_train_val.to_numpy(dtype=np.float64))
    scratch_test_pred = scratch_model.predict(X_te_knn.astype(np.float64))

    y_test_arr = y_test.to_numpy(dtype=np.float64)

    def _metrics(yt, yp):
        return {
            "mae": round(float(mean_absolute_error(yt, yp)), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(yt, yp))), 2),
            "r2": round(float(r2_score(yt, yp)), 4),
        }

    eval_summary = {
        "Linear Regression (sklearn)": {
            **_metrics(y_test_arr, lr_test_pred),
            "hyperparams": f"degree={best_deg} ({X_tv_lin.shape[1]} features)",
        },
        "KNN Regressor": {
            **_metrics(y_test_arr, knn_test_pred),
            "hyperparams": f"k={best_k}, weights={best_w}",
        },
        "Linear Regression (From Scratch)": {
            **_metrics(y_test_arr, scratch_test_pred),
            "hyperparams": f"degree=2 ({scratch_model.n_features_out_} features, NumPy lstsq)",
        },
    }

    joblib.dump({"model": linear_model, "preprocessor": final_lin_prep, "degree": best_deg}, out_dir / "linear_regression.joblib")
    joblib.dump({"model": knn_model, "preprocessor": final_knn_prep}, out_dir / "knn_regressor.joblib")
    joblib.dump(
        {
            "preprocessor": final_knn_prep,
            "coef_": scratch_model.coef_,
            "intercept_": scratch_model.intercept_,
            "degree": scratch_model.degree,
            "fit_intercept": scratch_model.fit_intercept,
            "n_features_in_": scratch_model.n_features_in_,
            "n_features_out_": scratch_model.n_features_out_,
            "n_outputs_": scratch_model.n_outputs_,
        },
        out_dir / "scratch_linear_regression.joblib",
    )

    rng = np.random.default_rng(42)
    idx = rng.choice(len(y_test_arr), size=min(4000, len(y_test_arr)), replace=False)
    np.savez_compressed(
        out_dir / "part_a_test_samples.npz",
        y_test=y_test_arr[idx].astype(np.float32),
        lr_pred=lr_test_pred[idx].astype(np.float32),
        knn_pred=knn_test_pred[idx].astype(np.float32),
        scratch_pred=scratch_test_pred[idx].astype(np.float32),
    )
    (out_dir / "part_a_metrics.json").write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")
    print(f"[Part A] Saved models & metrics in {time.time() - t0:.1f}s -> {eval_summary}")


def build_part_b_models() -> None:
    """Train, tune on val, evaluate on test, and save Part B flower classification models."""
    t0 = time.time()
    out_dir = MODELS_ROOT / "part_b"
    out_dir.mkdir(parents=True, exist_ok=True)

    flowers_dir = PART_B_DIR
    if not flowers_dir.is_dir():
        raise FileNotFoundError(
            f"Flowers dataset not found at {flowers_dir} (or part_b_images/dataset/flowers)."
        )
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    paths: list[Path] = []
    labels_txt: list[str] = []
    for class_dir in sorted([d for d in flowers_dir.iterdir() if d.is_dir()]):
        for p in class_dir.iterdir():
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            try:
                with Image.open(p) as im:
                    im.verify()
                paths.append(p)
                labels_txt.append(class_dir.name)
            except Exception:
                continue

    le = LabelEncoder()
    y_all = le.fit_transform(labels_txt)
    class_names = list(le.classes_)

    # Match Flower_Recognition.ipynb Cell 14 splits (2006 then 42)
    p_train, p_rem, y_train, y_rem = train_test_split(
        paths, y_all, test_size=0.30, random_state=2006, stratify=y_all
    )
    p_val, p_test, y_val, y_test = train_test_split(
        p_rem, y_rem, test_size=0.50, random_state=42, stratify=y_rem
    )

    def _extract_split(split_paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
        hogs, colors = [], []
        for p in split_paths:
            with Image.open(p) as im:
                h_vec, c_vec = extract_flower_features_single(im, (192, 192))
                hogs.append(h_vec)
                colors.append(c_vec)
        return np.asarray(hogs, dtype=np.float32), np.asarray(colors, dtype=np.float32)

    X_tr_hog, X_tr_color = _extract_split(p_train)
    X_va_hog, X_va_color = _extract_split(p_val)
    X_te_hog, X_te_color = _extract_split(p_test)

    # Match Flower_Recognition.ipynb Phase 4.4 & 4.6: StandardScaler -> PCA(200) on HOG + L2 block norm
    hog_scaler = StandardScaler()
    X_tr_hog_sc = hog_scaler.fit_transform(X_tr_hog)
    X_va_hog_sc = hog_scaler.transform(X_va_hog)
    X_te_hog_sc = hog_scaler.transform(X_te_hog)

    hog_pca = PCA(n_components=200, svd_solver="randomized", random_state=42)
    X_tr_hog_pca = hog_pca.fit_transform(X_tr_hog_sc)
    X_va_hog_pca = hog_pca.transform(X_va_hog_sc)
    X_te_hog_pca = hog_pca.transform(X_te_hog_sc)

    norm_hog = Normalizer(norm="l2")
    norm_color = Normalizer(norm="l2")
    norm_comb = Normalizer(norm="l2")

    X_tr_comb = norm_comb.fit_transform(
        np.hstack([norm_hog.fit_transform(X_tr_hog_pca), norm_color.fit_transform(X_tr_color)])
    )
    X_va_comb = norm_comb.transform(
        np.hstack([norm_hog.transform(X_va_hog_pca), norm_color.transform(X_va_color)])
    )
    X_te_comb = norm_comb.transform(
        np.hstack([norm_hog.transform(X_te_hog_pca), norm_color.transform(X_te_color)])
    )

    # 1. Logistic Regression (Phase 5 Cell 41 grid)
    best_lr = None
    best_lr_f1 = -1.0
    best_lr_cfg = {}
    for cw in (None, "balanced"):
        for c_val in (1e-7, 1e-6, 3e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0):
            clf = LogisticRegression(C=c_val, class_weight=cw, max_iter=1000, random_state=42)
            clf.fit(X_tr_comb, y_train)
            vf1 = f1_score(y_val, clf.predict(X_va_comb), average="macro", zero_division=0)
            if vf1 > best_lr_f1:
                best_lr_f1 = vf1
                best_lr = clf
                best_lr_cfg = {"C": c_val, "class_weight": str(cw), "feature_set": "Normalized PCA-HOG + Spatial HSV"}

    # 2. KNN Classifier (Phase 6 Cell 56 grid)
    best_knn = None
    best_knn_f1 = -1.0
    best_knn_cfg = {}
    for metric in ("euclidean", "manhattan", "cosine"):
        for weights in ("uniform", "distance"):
            for k in (3, 5, 7, 11, 15, 21, 31):
                knn = KNeighborsClassifier(n_neighbors=k, weights=weights, metric=metric, n_jobs=-1)
                knn.fit(X_tr_comb, y_train)
                vf1 = f1_score(y_val, knn.predict(X_va_comb), average="macro", zero_division=0)
                if vf1 > best_knn_f1:
                    best_knn_f1 = vf1
                    best_knn = knn
                    best_knn_cfg = {"k": k, "weights": weights, "metric": metric}

    # 3. K-Means (Phase 7 & Phase 8.5 Cell 83)
    kmeans = KMeans(n_clusters=len(class_names), random_state=42, n_init=10)
    kmeans.fit(X_tr_comb)
    ct = pd.crosstab(kmeans.labels_, y_train)
    cluster_to_idx = {int(cl): int(ct.loc[cl].idxmax()) for cl in ct.index}

    lr_pred = best_lr.predict(X_te_comb)
    knn_pred = best_knn.predict(X_te_comb)
    test_clusters = kmeans.predict(X_te_comb)
    km_pred = np.array([cluster_to_idx[int(c)] for c in test_clusters])
    sil_test = float(silhouette_score(X_te_comb, test_clusters))

    def _eval_cls(yt, yp):
        rep = classification_report(yt, yp, target_names=class_names, output_dict=True, zero_division=0)
        return {
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(yt, yp).tolist(),
            "per_class": {
                cls: {
                    "precision": round(float(rep[cls]["precision"]), 4),
                    "recall": round(float(rep[cls]["recall"]), 4),
                    "f1": round(float(rep[cls]["f1-score"]), 4),
                }
                for cls in class_names
            },
        }

    eval_data = {
        "class_names": class_names,
        "feature_dim_hog_raw": int(X_tr_hog.shape[1]),
        "feature_dim_color": int(X_tr_color.shape[1]),
        "feature_dim_comb": int(X_tr_comb.shape[1]),
        "splits": {"train": len(y_train), "val": len(y_val), "test": len(y_test)},
        "models": {
            "Logistic Regression": {**_eval_cls(y_test, lr_pred), "hyperparams": best_lr_cfg},
            "KNN Classifier": {**_eval_cls(y_test, knn_pred), "hyperparams": best_knn_cfg},
            "K-Means": {
                **_eval_cls(y_test, km_pred),
                "silhouette_score": round(sil_test, 4),
                "cluster_to_label": {str(k): class_names[v] for k, v in cluster_to_idx.items()},
            },
        },
    }

    joblib.dump(best_lr, out_dir / "best_logreg_model.joblib")
    joblib.dump(best_knn, out_dir / "best_knn_model.joblib")
    joblib.dump(kmeans, out_dir / "best_kmeans_model.joblib")
    joblib.dump(cluster_to_idx, out_dir / "kmeans_cluster_to_label.joblib")
    joblib.dump(
        {
            "hog_scaler": hog_scaler,
            "pca": hog_pca,
            "norm_hog": norm_hog,
            "norm_color": norm_color,
            "norm_comb": norm_comb,
        },
        out_dir / "feature_pipeline.joblib",
    )
    joblib.dump(le, out_dir / "label_encoder.joblib")
    (out_dir / "part_b_eval.json").write_text(json.dumps(eval_data, indent=2), encoding="utf-8")

    print(
        f"[Part B] Saved models in {time.time() - t0:.1f}s | "
        f"LR acc={eval_data['models']['Logistic Regression']['accuracy']}, "
        f"KNN acc={eval_data['models']['KNN Classifier']['accuracy']}, "
        f"KMeans acc={eval_data['models']['K-Means']['accuracy']}"
    )


def build_part_c_models() -> None:
    """Train, tune on val, refit on train+val, evaluate on test, and save Part C models."""
    t0 = time.time()
    out_dir = MODELS_ROOT / "part_c"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PROJECT_ROOT / "part_c_text" / "IMDB Dataset.csv")
    df["clean_review"] = df["review"].map(clean_imdb_text)
    df_cleaned = df.drop_duplicates(subset=["clean_review"]).reset_index(drop=True)
    df_cleaned["label"] = (df_cleaned["sentiment"] == "positive").astype(int)

    X_train, X_temp, y_train, y_temp = train_test_split(
        df_cleaned["clean_review"],
        df_cleaned["label"],
        test_size=0.30,
        stratify=df_cleaned["label"],
        random_state=42,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    val_vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        token_pattern=r"(?u)\b\w+(?:'\w+)?\b",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        max_features=100000,
        sublinear_tf=True,
        stop_words=None,
    )
    X_tr_vec = val_vectorizer.fit_transform(X_train)
    X_va_vec = val_vectorizer.transform(X_val)

    c_values = [0.01, 0.1, 1.0, 10.0, 100.0]
    best_lr_c, best_lr_score = 10.0, (-1.0, -1.0)
    for c_val in c_values:
        m = LogisticRegression(C=c_val, max_iter=1000, random_state=42)
        m.fit(X_tr_vec, y_train)
        vp = m.predict(X_va_vec)
        score = (float(f1_score(y_val, vp, average="macro")), float(accuracy_score(y_val, vp)))
        if score > best_lr_score:
            best_lr_score = score
            best_lr_c = c_val

    best_svm_c, best_svm_score = 1.0, (-1.0, -1.0)
    for c_val in c_values:
        m = LinearSVC(C=c_val, max_iter=10000, random_state=42)
        m.fit(X_tr_vec, y_train)
        vp = m.predict(X_va_vec)
        score = (float(f1_score(y_val, vp, average="macro")), float(accuracy_score(y_val, vp)))
        if score > best_svm_score:
            best_svm_score = score
            best_svm_c = c_val

    # Refit final vectorizer + all 3 models (LogReg, Linear SVM, Hard Voting Ensemble) on train+val
    X_train_final = pd.concat([X_train, X_val])
    y_train_final = pd.concat([y_train, y_val])

    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        token_pattern=r"(?u)\b\w+(?:'\w+)?\b",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        max_features=100000,
        sublinear_tf=True,
        stop_words=None,
    )
    X_tr_final_vec = vectorizer.fit_transform(X_train_final)
    X_te_vec = vectorizer.transform(X_test)
    vocab_size = len(vectorizer.get_feature_names_out())

    final_lr = LogisticRegression(C=best_lr_c, max_iter=1000, random_state=42)
    final_lr.fit(X_tr_final_vec, y_train_final)

    final_svm = LinearSVC(C=best_svm_c, max_iter=10000, random_state=42)
    final_svm.fit(X_tr_final_vec, y_train_final)

    ensemble = VotingClassifier(
        estimators=[
            ("logistic_regression", LogisticRegression(C=best_lr_c, max_iter=1000, random_state=42)),
            ("linear_svm", LinearSVC(C=best_svm_c, max_iter=10000, random_state=42)),
        ],
        voting="hard",
    )
    ensemble.fit(X_tr_final_vec, y_train_final)

    words = np.array(vectorizer.get_feature_names_out())

    def _eval_text(model, best_c, has_coef=True):
        y_pred = model.predict(X_te_vec)
        rep = classification_report(
            y_test, y_pred, target_names=["negative", "positive"], output_dict=True, zero_division=0
        )
        res = {
            "best_C": best_c,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "per_class": {
                cls: {
                    "precision": round(float(rep[cls]["precision"]), 4),
                    "recall": round(float(rep[cls]["recall"]), 4),
                    "f1": round(float(rep[cls]["f1-score"]), 4),
                }
                for cls in ("negative", "positive")
            },
        }
        if has_coef:
            coef = model.coef_[0]
            order = np.argsort(coef)
            res["top_pos"] = [{"word": str(words[i]), "coef": round(float(coef[i]), 3)} for i in order[-15:][::-1]]
            res["top_neg"] = [{"word": str(words[i]), "coef": round(float(coef[i]), 3)} for i in order[:15]]
        return res

    eval_data = {
        "vocab_size": int(vocab_size),
        "splits": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "models": {
            "Logistic Regression": _eval_text(final_lr, best_lr_c, has_coef=True),
            "Linear SVM": _eval_text(final_svm, best_svm_c, has_coef=True),
            "Hard Voting Ensemble": _eval_text(ensemble, f"LR({best_lr_c})+SVM({best_svm_c})", has_coef=False),
        },
    }

    joblib.dump(final_lr, out_dir / "lr_sentiment_model.joblib")
    joblib.dump(final_svm, out_dir / "svm_sentiment_model.joblib")
    joblib.dump(ensemble, out_dir / "ensemble_sentiment_model.joblib")
    joblib.dump(vectorizer, out_dir / "tfidf_vectorizer.joblib")
    (out_dir / "part_c_eval.json").write_text(json.dumps(eval_data, indent=2), encoding="utf-8")

    # Refresh Part C real test samples to match exact 49,578 split
    samples_c = [
        {"review": txt[:600], "real_sentiment": "POSITIVE" if lbl == 1 else "NEGATIVE"}
        for txt, lbl in list(zip(X_test.tolist(), y_test.tolist()))[:25]
    ]
    (out_dir / "part_c_real_samples.json").write_text(json.dumps(samples_c, indent=2), encoding="utf-8")

    print(
        f"[Part C] Saved models (vocab={vocab_size:,}) in {time.time() - t0:.1f}s | "
        f"LR acc={eval_data['models']['Logistic Regression']['accuracy']}, "
        f"SVM acc={eval_data['models']['Linear SVM']['accuracy']}, "
        f"Ensemble acc={eval_data['models']['Hard Voting Ensemble']['accuracy']}"
    )


if __name__ == "__main__":
    build_part_a_models()
    build_part_b_models()
    build_part_c_models()
    print("All saved models and test evaluations built successfully!")
