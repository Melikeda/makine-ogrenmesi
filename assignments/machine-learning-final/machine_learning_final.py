"""
Makine Öğrenmesi Final Projesi — Uçtan Uca Müşteri Ayrılma Tahmini

Amaç:
    Sentetik müşteri verisi üzerinde uçtan uca bir makine öğrenmesi projesi
    uygulamak. Veri inceleme, aykırı değer analizi, öznitelik mühendisliği,
    öznitelik seçimi, model karşılaştırması, çapraz doğrulama, hiperparametre
    ayarlama, test değerlendirmesi ve açıklanabilirlik adımlarını içerir.

Problem türü:
    İkili sınıflandırma (churn = 0 kalır, churn = 1 ayrılır)

Kullanılan temel kütüphaneler:
    pandas, numpy, scikit-learn, matplotlib, seaborn

Nasıl çalıştırılır:
    python assignments/machine-learning-final/machine_learning_final.py

Üretilen çıktı dosyaları:
    outputs/confusion_matrix.png
    outputs/feature_importance.png
    outputs/model_comparison.png
    outputs/correlation_matrix.png

Not:
    Veri seti eğitim amaçlı sentetik olarak üretilmiştir; gerçek müşteri
    verisi değildir ve sonuçlar gerçek hayata doğrudan genellenemez.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Sabitler
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "customer_churn_data.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

TRAIN_RATIO = 0.60
VAL_RATIO = 0.20
TEST_RATIO = 0.20

TARGET = "churn"
RAW_NUMERIC = ["yas", "gelir", "abonelik_suresi", "destek_talebi_sayisi"]
RAW_CATEGORICAL = ["sehir", "uyelik_tipi"]
ENGINEERED_NUMERIC = [
    "abonelik_yili",
    "destek_talebi_var_mi",
    "gelir_abonelik_orani",
    "yuksek_destek_riski",
]
ENGINEERED_CATEGORICAL = ["gelir_grubu", "sadakat_segmenti"]

CITIES = ["Ankara", "Istanbul", "Izmir", "Bursa", "Antalya"]
MEMBERSHIP_TYPES = ["Basic", "Standard", "Premium"]


def generate_synthetic_dataset(n_samples: int = 200, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Eğitim amaçlı sentetik müşteri ayrılma veri seti üretir."""
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 76, size=n_samples)
    income = rng.integers(8_000, 120_000, size=n_samples)
    subscription_months = rng.integers(1, 72, size=n_samples)
    support_requests = rng.integers(0, 15, size=n_samples)
    city = rng.choice(CITIES, size=n_samples)
    membership = rng.choice(MEMBERSHIP_TYPES, size=n_samples, p=[0.40, 0.35, 0.25])

    membership_effect = {"Basic": 0.9, "Standard": 0.3, "Premium": -0.5}
    membership_score = np.array([membership_effect[m] for m in membership])

    logit = (
        -1.2
        + 0.015 * (35 - age)
        + 0.000012 * (30_000 - income)
        + 0.025 * (12 - subscription_months)
        + 0.18 * support_requests
        + membership_score
        + rng.normal(0, 0.35, size=n_samples)
    )
    churn_probability = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, churn_probability)

    df = pd.DataFrame(
        {
            "yas": age,
            "gelir": income,
            "abonelik_suresi": subscription_months,
            "destek_talebi_sayisi": support_requests,
            "sehir": city,
            "uyelik_tipi": membership,
            "churn": churn,
        }
    )

    missing_income = rng.choice(n_samples, size=int(n_samples * 0.03), replace=False)
    missing_subscription = rng.choice(n_samples, size=int(n_samples * 0.02), replace=False)
    missing_city = rng.choice(n_samples, size=int(n_samples * 0.02), replace=False)

    df.loc[missing_income, "gelir"] = np.nan
    df.loc[missing_subscription, "abonelik_suresi"] = np.nan
    df.loc[missing_city, "sehir"] = np.nan

    return df


def load_or_create_data() -> pd.DataFrame:
    """Veri setini okur; yoksa sentetik veri üretir ve kaydeder."""
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        print(f"Veri seti okundu: {DATA_PATH}")
    else:
        df = generate_synthetic_dataset()
        df.to_csv(DATA_PATH, index=False)
        print(f"Sentetik veri seti olusturuldu: {DATA_PATH}")

    print("NOT: Bu veri seti sentetiktir; gercek musteri davranisini temsil etmez.")
    return df


def inspect_data(df: pd.DataFrame) -> None:
    """Temel veri inceleme çıktılarını konsola yazdırır."""
    print("\n" + "=" * 70)
    print("VERI INCELEME")
    print("=" * 70)

    print("\nIlk 5 satir:")
    print(df.head())

    print(f"\nSatir sayisi: {df.shape[0]}")
    print(f"Sutun sayisi: {df.shape[1]}")
    print(f"\nSutun adlari: {list(df.columns)}")

    print("\nVeri tipleri:")
    print(df.dtypes)

    print("\nTemel istatistikler (sayisal):")
    print(df.describe().round(2))

    print("\nEksik deger sayilari:")
    print(df.isnull().sum())

    print(f"\nTekrarlanan satir sayisi: {df.duplicated().sum()}")

    print("\nHedef degisken dagilimi (churn):")
    print(df[TARGET].value_counts().sort_index())

    print("\nHedef sinif oranlari:")
    print(df[TARGET].value_counts(normalize=True).sort_index().round(4))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Yeni öznitelikler üretir.

    - abonelik_yili: sadakat sinyali
    - destek_talebi_var_mi: destek ihtiyacı göstergesi
    - gelir_abonelik_orani: gelirin abonelik süresine göre normalize edilmesi
    - yuksek_destek_riski: yüksek destek talebi risk göstergesi
    - gelir_grubu: gelir segmentasyonu
    - sadakat_segmenti: abonelik süresi ve üyelik tipi birleşimi
    """
    result = df.copy()
    result["abonelik_yili"] = result["abonelik_suresi"] / 12
    result["destek_talebi_var_mi"] = (result["destek_talebi_sayisi"] > 0).astype(int)
    result["gelir_abonelik_orani"] = result["gelir"] / (result["abonelik_suresi"].fillna(1) + 1)
    result["yuksek_destek_riski"] = (result["destek_talebi_sayisi"] >= 8).astype(int)

    def income_group(value: float) -> str:
        if pd.isna(value):
            return "Bilinmiyor"
        if value < 25_000:
            return "Dusuk"
        if value < 50_000:
            return "Orta"
        return "Yuksek"

    def loyalty_segment(row: pd.Series) -> str:
        years = row["abonelik_yili"]
        if pd.isna(years):
            return "Bilinmiyor"
        if years >= 3 and row["uyelik_tipi"] == "Premium":
            return "Sadik_Premium"
        if years >= 2:
            return "Orta_Sadakat"
        return "Yeni_Musteri"

    result["gelir_grubu"] = result["gelir"].apply(income_group)
    result["sadakat_segmenti"] = result.apply(loyalty_segment, axis=1)
    return result


def analyze_outliers(
    df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, tuple[float, float]]]:
    """
    IQR yöntemiyle aykırı değer analizi yapar.

    Aykırı değerler silinmez; train setinden hesaplanan sınırlar clip için döndürülür.
    """
    if numeric_cols is None:
        numeric_cols = RAW_NUMERIC + ENGINEERED_NUMERIC

    records = []
    clip_bounds: dict[str, tuple[float, float]] = {}

    for col in numeric_cols:
        if col not in df.columns:
            continue
        series = df[col].dropna()
        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = ((series < lower) | (series > upper)).sum()
        outlier_ratio = outlier_count / len(series)

        records.append(
            {
                "Sutun": col,
                "Q1": round(q1, 2),
                "Q3": round(q3, 2),
                "IQR": round(iqr, 2),
                "Alt_Sinir": round(lower, 2),
                "Ust_Sinir": round(upper, 2),
                "Aykir_Deger_Sayisi": int(outlier_count),
                "Aykir_Deger_Orani": round(outlier_ratio, 4),
            }
        )
        clip_bounds[col] = (lower, upper)

    report = pd.DataFrame(records)

    print("\n" + "=" * 70)
    print("AYKIRI DEGER ANALIZI (IQR)")
    print("=" * 70)
    print(report.to_string(index=False))
    print(
        "\nYaklasim: Aykiri degerler silinmeyecek; dusuk oranli sutunlarda "
        "IQR sinirlarina gore clip (sinirlandirma) uygulanacak."
    )
    return report, clip_bounds


def clean_data(
    df: pd.DataFrame,
    clip_bounds: dict[str, tuple[float, float]],
    clip_threshold: float = 0.05,
) -> pd.DataFrame:
    """
    Aykırı değer oranı düşük sütunlarda IQR tabanlı clip uygular.

    Oranı yüksek sütunlarda yalnızca yorumlama yapılır; değerler korunur.
    """
    result = df.copy()

    for col, (lower, upper) in clip_bounds.items():
        if col not in result.columns:
            continue
        series = result[col].dropna()
        if series.empty:
            continue

        outlier_ratio = ((series < lower) | (series > upper)).sum() / len(series)
        if outlier_ratio <= clip_threshold:
            result[col] = result[col].clip(lower=lower, upper=upper)
            print(f"Clip uygulandi: {col} (aykiri oran: {outlier_ratio:.2%})")
        else:
            print(
                f"Clip uygulanmadi: {col} (aykiri oran: {outlier_ratio:.2%} > "
                f"{clip_threshold:.0%} esik)"
            )

    return result


def get_feature_columns() -> tuple[list[str], list[str]]:
    """Sayısal ve kategorik özellik listelerini döndürür."""
    numeric_features = RAW_NUMERIC + ENGINEERED_NUMERIC
    categorical_features = RAW_CATEGORICAL + ENGINEERED_CATEGORICAL
    return numeric_features, categorical_features


def build_preprocessor() -> ColumnTransformer:
    """Sayısal ve kategorik sütunlar için ColumnTransformer oluşturur."""
    numeric_features, categorical_features = get_feature_columns()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


def build_model_pipeline(classifier: Any, k_best: int = 12) -> Pipeline:
    """Ön işleme, öznitelik seçimi ve sınıflandırıcı içeren pipeline oluşturur."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("variance", VarianceThreshold(threshold=0.0)),
            (
                "selector",
                SelectKBest(score_func=mutual_info_classif, k=k_best),
            ),
            ("classifier", classifier),
        ]
    )


def split_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Veriyi train (%60), validation (%20) ve test (%20) olarak böler."""
    numeric_features, categorical_features = get_feature_columns()
    feature_columns = numeric_features + categorical_features

    X = df[feature_columns]
    y = df[TARGET]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=(VAL_RATIO + TEST_RATIO),
        random_state=RANDOM_STATE,
        stratify=y,
    )

    relative_test_size = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test_size,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    print("\n" + "=" * 70)
    print("VERI BOLME")
    print("=" * 70)
    for name, labels in [
        ("Train", y_train),
        ("Validation", y_val),
        ("Test", y_test),
    ]:
        print(f"\n{name} boyutu: {len(labels)}")
        print(labels.value_counts(normalize=True).sort_index().round(4))

    return X_train, X_val, X_test, y_train, y_val, y_test


def get_model_definitions() -> dict[str, Pipeline]:
    """Eğitilecek modelleri tanımlar."""
    return {
        "Logistic Regression": build_model_pipeline(
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
        ),
        "K-Nearest Neighbors": build_model_pipeline(KNeighborsClassifier()),
        "Decision Tree": build_model_pipeline(
            DecisionTreeClassifier(random_state=RANDOM_STATE)
        ),
        "Random Forest": build_model_pipeline(
            RandomForestClassifier(random_state=RANDOM_STATE)
        ),
    }


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray | None = None) -> dict[str, float]:
    """Sınıflandırma metriklerini hesaplar."""
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-score": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_proba is not None:
        metrics["ROC-AUC"] = roc_auc_score(y_true, y_proba)
    return metrics


def train_models(
    models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, Pipeline]:
    """Modelleri train setinde eğitir."""
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted[name] = model
        print(f"Egitildi: {name}")
    return fitted


def compare_models(
    fitted_models: dict[str, Pipeline],
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> pd.DataFrame:
    """Validation setinde model karşılaştırması yapar."""
    results = []

    for name, model in fitted_models.items():
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]
        metrics = evaluate_predictions(y_val, y_pred, y_proba)
        metrics["Model"] = name
        results.append(metrics)

    comparison_df = pd.DataFrame(results).set_index("Model")
    comparison_df = comparison_df[
        ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    ]
    comparison_df = comparison_df.sort_values("F1-score", ascending=False)

    print("\n" + "=" * 70)
    print("VALIDATION MODEL KARSILASTIRMASI")
    print("=" * 70)
    print(comparison_df.round(4))

    return comparison_df


def cross_validate_models(
    models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> pd.DataFrame:
    """Train setinde stratified cross-validation uygular."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    records = []

    for name, model in models.items():
        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="f1",
            return_train_score=False,
        )
        records.append(
            {
                "Model": name,
                "CV_F1_Mean": scores["test_score"].mean(),
                "CV_F1_Std": scores["test_score"].std(),
            }
        )

    cv_df = pd.DataFrame(records).set_index("Model")

    print("\n" + "=" * 70)
    print("CROSS-VALIDATION (Train, 5-Fold Stratified, F1)")
    print("=" * 70)
    print(cv_df.round(4))

    return cv_df


def select_best_model(
    val_comparison: pd.DataFrame,
    cv_comparison: pd.DataFrame,
    fitted_models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[str, Pipeline, str]:
    """CV, validation ve overfitting riskine göre en iyi modeli seçer."""
    combined = val_comparison.join(cv_comparison, how="inner")
    combined["Train_F1"] = [
        f1_score(y_train, fitted_models[name].predict(X_train))
        for name in combined.index
    ]
    combined["Overfit_Gap"] = combined["Train_F1"] - combined["F1-score"]

    combined = combined.sort_values(
        by=["CV_F1_Mean", "F1-score", "Recall", "Overfit_Gap"],
        ascending=[False, False, False, True],
    )

    best_name = combined.index[0]
    reason = (
        f"Secim kriterleri: (1) CV ortalama F1, (2) Validation F1, "
        f"(3) Validation Recall, (4) Dusuk overfitting riski.\n"
        f"Secilen model: {best_name}\n"
        f"  CV F1: {combined.loc[best_name, 'CV_F1_Mean']:.4f} "
        f"(+/- {combined.loc[best_name, 'CV_F1_Std']:.4f})\n"
        f"  Validation F1: {combined.loc[best_name, 'F1-score']:.4f}\n"
        f"  Validation Recall: {combined.loc[best_name, 'Recall']:.4f}\n"
        f"  Overfit Gap (Train-Val F1): {combined.loc[best_name, 'Overfit_Gap']:.4f}"
    )

    print("\n" + "=" * 70)
    print("MODEL SECIMI")
    print("=" * 70)
    print(reason)

    return best_name, fitted_models[best_name], reason


def get_param_grid(model_name: str) -> dict[str, list[Any]]:
    """Model adına göre hiperparametre arama uzayını döndürür."""
    grids = {
        "Logistic Regression": {
            "classifier__C": [0.01, 0.1, 1, 10],
            "classifier__penalty": ["l2"],
            "classifier__solver": ["lbfgs", "liblinear"],
        },
        "K-Nearest Neighbors": {
            "classifier__n_neighbors": [3, 5, 7, 9, 11],
            "classifier__weights": ["uniform", "distance"],
            "classifier__metric": ["euclidean", "manhattan"],
        },
        "Decision Tree": {
            "classifier__max_depth": [3, 5, 7, None],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4],
            "classifier__criterion": ["gini", "entropy"],
        },
        "Random Forest": {
            "classifier__n_estimators": [50, 100, 200],
            "classifier__max_depth": [3, 5, 7, None],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4],
            "classifier__max_features": ["sqrt", "log2"],
        },
    }
    return grids[model_name]


def tune_best_model(
    model_name: str,
    base_pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Pipeline:
    """Seçilen model için hiperparametre ayarlama yapar."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    param_grid = get_param_grid(model_name)

    print("\n" + "=" * 70)
    print(f"HIPERPARAMETRE AYARLAMA — {model_name}")
    print("=" * 70)

    if model_name == "Random Forest":
        search = RandomizedSearchCV(
            estimator=clone(base_pipeline),
            param_distributions=param_grid,
            n_iter=20,
            scoring="f1",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    else:
        search = GridSearchCV(
            estimator=clone(base_pipeline),
            param_grid=param_grid,
            scoring="f1",
            cv=cv,
            n_jobs=-1,
        )

    search.fit(X_train, y_train)

    print(f"En iyi CV F1: {search.best_score_:.4f}")
    print(f"En iyi parametreler: {search.best_params_}")

    return search.best_estimator_


def get_feature_names(pipeline: Pipeline) -> list[str]:
    """Pipeline sonrası özellik adlarını döndürür."""
    preprocessor = pipeline.named_steps["preprocessor"]
    numeric_features, categorical_features = get_feature_columns()
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    cat_names = list(cat_encoder.get_feature_names_out(categorical_features))
    return numeric_features + cat_names


def evaluate_test_set(
    model: Pipeline,
    model_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Hiperparametre ayarlı modeli test setinde değerlendirir."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = evaluate_predictions(y_test, y_pred, y_proba)
    cm = confusion_matrix(y_test, y_pred)

    print("\n" + "=" * 70)
    print("TEST SETI DEGERLENDIRMESI")
    print("=" * 70)
    print(f"Model: {model_name}")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Kalir (0)", "Ayrilir (1)"],
            zero_division=0,
        )
    )

    return metrics, cm, y_proba


def explain_model(
    model: Pipeline,
    model_name: str,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> pd.DataFrame:
    """
    Model açıklanabilirliği analizi.

    feature_importances_ veya coef_ kullanır; mümkün değilse permutation importance.
    """
    feature_names = get_feature_names(model)
    classifier = model.named_steps["classifier"]

    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
        method = "feature_importances_"
    elif hasattr(classifier, "coef_"):
        importances = np.abs(classifier.coef_).ravel()
        method = "coef_ (mutlak deger)"
    else:
        result = permutation_importance(
            model,
            X_val,
            y_val,
            scoring="f1",
            random_state=RANDOM_STATE,
            n_repeats=10,
        )
        importances = result.importances_mean
        method = "permutation_importance"

    selector = model.named_steps["selector"]
    selected_mask = selector.get_support()
    selected_names = [name for name, keep in zip(feature_names, selected_mask) if keep]

    if len(selected_names) != len(importances):
        selected_names = [f"feature_{i}" for i in range(len(importances))]

    importance_df = (
        pd.DataFrame({"Ozellik": selected_names, "Onem": importances})
        .sort_values("Onem", ascending=False)
        .head(10)
    )

    print("\n" + "=" * 70)
    print(f"ACIKLANABILIRLIK ({method})")
    print("=" * 70)
    print(importance_df.round(4).to_string(index=False))
    print(
        "\nNOT: Bu yorumlar istatistiksel iliskiyi gosterir; "
        "nedensellik kaniti degildir."
    )

    return importance_df


def save_correlation_matrix(df: pd.DataFrame, output_path: Path) -> None:
    """Sayısal sütunlar için korelasyon matrisi kaydeder."""
    numeric_cols = [
        col
        for col in RAW_NUMERIC + ENGINEERED_NUMERIC + [TARGET]
        if col in df.columns
    ]
    corr = df[numeric_cols].corr(numeric_only=True)

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
    plt.title("Sayisal Degiskenler Korelasyon Matrisi")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_model_comparison(comparison_df: pd.DataFrame, output_path: Path) -> None:
    """Validation F1-score karşılaştırma grafiği kaydeder."""
    plot_df = comparison_df.sort_values("F1-score", ascending=True)

    plt.figure(figsize=(8, 5))
    plt.barh(plot_df.index, plot_df["F1-score"], color="steelblue")
    plt.xlabel("F1-score")
    plt.title("Validation Model Karsilastirmasi (F1-score)")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_confusion_matrix(cm: np.ndarray, output_path: Path) -> None:
    """Confusion matrix grafiğini Türkçe etiketlerle kaydeder."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)

    labels = ["Kalir (0)", "Ayrilir (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Tahmin Edilen Sinif",
        ylabel="Gercek Sinif",
        title="Musteri Ayrilma Tahmini — Confusion Matrix",
    )

    threshold = cm.max() / 2 if cm.max() > 0 else 0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_feature_importance(importance_df: pd.DataFrame, output_path: Path) -> None:
    """En önemli 10 özellik grafiğini kaydeder."""
    plot_df = importance_df.sort_values("Onem", ascending=True)

    plt.figure(figsize=(8, 6))
    plt.barh(plot_df["Ozellik"], plot_df["Onem"], color="darkorange")
    plt.xlabel("Onem Degeri")
    plt.title("En Onemli 10 Ozellik")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_outputs(
    correlation_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    cm: np.ndarray,
    importance_df: pd.DataFrame,
) -> None:
    """Tüm grafik çıktılarını kaydeder."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    save_correlation_matrix(correlation_df, OUTPUT_DIR / "correlation_matrix.png")
    save_model_comparison(comparison_df, OUTPUT_DIR / "model_comparison.png")
    save_confusion_matrix(cm, OUTPUT_DIR / "confusion_matrix.png")
    save_feature_importance(importance_df, OUTPUT_DIR / "feature_importance.png")

    print("\nGrafikler kaydedildi:")
    for file in sorted(OUTPUT_DIR.glob("*.png")):
        print(f"  - {file.name}")


def print_conclusion(
    model_name: str,
    selection_reason: str,
    val_comparison: pd.DataFrame,
    cv_comparison: pd.DataFrame,
    test_metrics: dict[str, float],
    importance_df: pd.DataFrame,
) -> None:
    """Dinamik sonuç yorumu yazdırır."""
    val_f1 = val_comparison.loc[model_name, "F1-score"]
    cv_f1 = cv_comparison.loc[model_name, "CV_F1_Mean"]
    top_features = ", ".join(importance_df["Ozellik"].head(3).tolist())

    print("\n" + "=" * 70)
    print("SONUC YORUMU")
    print("=" * 70)
    print(f"En iyi model: {model_name}")
    print(f"Cross-validation ortalama F1: {cv_f1:.4f}")
    print(f"Validation F1: {val_f1:.4f}")
    print(
        f"Test performansi — Accuracy: {test_metrics['Accuracy']:.4f}, "
        f"F1: {test_metrics['F1-score']:.4f}, "
        f"ROC-AUC: {test_metrics['ROC-AUC']:.4f}"
    )
    print(f"En onemli ozellikler: {top_features}")

    print(
        "\nModel; yuksek destek talebi, dusuk abonelik suresi, dusuk gelir ve "
        "Basic uyelik gibi ozelliklere sahip musterilerde daha yuksek ayrilma "
        "riski gosterebilir."
    )
    print(
        "\nSinirliliklar: Veri sentetiktir ve gercek musteri davranisini "
        "yansitmaz. Sonuclar dogrudan is kararina donusturulmemelidir. "
        "Nedensellik iddiasi yapilmamalidir."
    )


def main() -> None:
    """Ana makine öğrenmesi akışını çalıştırır."""
    np.random.seed(RANDOM_STATE)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Veri yükleme
    df_raw = load_or_create_data()

    # 2. Veri inceleme
    inspect_data(df_raw)

    # 3. Öznitelik mühendisliği
    df = engineer_features(df_raw)

    # 4. Korelasyon matrisi için referans (EDA)
    correlation_source = df.copy()

    # 5. Veri bölme (clean öncesi — clip sınırları train'den hesaplanacak)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    train_idx = X_train.index
    val_idx = X_val.index
    test_idx = X_test.index

    # 6. Aykırı değer analizi (train üzerinde sınır hesaplama)
    train_df = df.loc[train_idx].copy()
    _, clip_bounds = analyze_outliers(train_df)

    # 7. Clip uygulama (train sınırları tüm setlere)
    df_clean = clean_data(df, clip_bounds)
    X_train = df_clean.loc[train_idx, X_train.columns]
    X_val = df_clean.loc[val_idx, X_val.columns]
    X_test = df_clean.loc[test_idx, X_test.columns]

    # 8. Model tanımları ve eğitim
    models = get_model_definitions()
    fitted_models = train_models(models, X_train, y_train)

    # 9. Validation karşılaştırması
    val_comparison = compare_models(fitted_models, X_val, y_val)

    # 10. Cross-validation (train)
    cv_comparison = cross_validate_models(models, X_train, y_train)

    # 11. Model seçimi
    best_name, best_model, selection_reason = select_best_model(
        val_comparison, cv_comparison, fitted_models, X_train, y_train
    )

    # 12. Hiperparametre ayarlama
    tuned_model = tune_best_model(best_name, best_model, X_train, y_train)

    # 13. Test değerlendirmesi
    test_metrics, cm, _ = evaluate_test_set(tuned_model, best_name, X_test, y_test)

    # 14. Açıklanabilirlik
    importance_df = explain_model(tuned_model, best_name, X_val, y_val)

    # 15. Grafikler
    save_outputs(correlation_source, val_comparison, cm, importance_df)

    # 16. Sonuç yorumu
    print_conclusion(
        best_name,
        selection_reason,
        val_comparison,
        cv_comparison,
        test_metrics,
        importance_df,
    )


if __name__ == "__main__":
    main()
