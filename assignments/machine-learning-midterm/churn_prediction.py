"""
Müşteri Ayrılma Tahmini - Makine Öğrenmesi Ara Ödevi

Türkiye Yapay Zeka Akademisi — Makine Öğrenmesi Ara Ödevi
Konu: Müşteri Ayrılma Tahmini ile Temel Makine Öğrenmesi Akışı

Amaç:
    Derste işlenen temel makine öğrenmesi akışını müşteri ayrılma (churn)
    sınıflandırma problemi üzerinde uygulamak. Veri okuma, ön işleme,
    öznitelik üretme, train-validation-test bölme, model eğitimi ve
    sınıflandırma metrikleriyle değerlendirme adımlarını tek dosyada
    gerçekleştirmek.

Kullanılan temel kütüphaneler:
    - pandas: veri okuma ve manipülasyon
    - numpy: sayısal işlemler
    - scikit-learn: ön işleme, modelleme ve metrik hesaplama
    - matplotlib: confusion matrix görselleştirme

Çalıştırma adımları:
    1. Gerekli kütüphaneleri yükleyin: pip install -r requirements.txt
    2. Scripti çalıştırın: python churn_prediction.py
    3. Konsolda veri inceleme, model karşılaştırması ve test sonuçlarını inceleyin
    4. confusion_matrix.png dosyası otomatik oluşturulur

Oluşturulan çıktılar:
    - Konsol: veri özeti, validation karşılaştırması, test metrikleri, sonuç yorumu
    - Dosya: confusion_matrix.png

Not:
    Veri seti eğitim amaçlı sentetik olarak üretilmiştir; gerçek müşteri
    verisi değildir. Hedef: churn (0 = kalır, 1 = ayrılır).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

# ---------------------------------------------------------------------------
# Sabitler
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "customer_churn_data.csv"
CONFUSION_MATRIX_PATH = BASE_DIR / "confusion_matrix.png"

TRAIN_RATIO = 0.60
VAL_RATIO = 0.20
TEST_RATIO = 0.20

NUMERIC_FEATURES = [
    "yas",
    "gelir",
    "abonelik_suresi",
    "destek_talebi_sayisi",
    "abonelik_yili",
    "destek_talebi_var_mi",
]
CATEGORICAL_FEATURES = ["sehir", "uyelik_tipi", "gelir_grubu"]
TARGET = "churn"

CITIES = ["Ankara", "Istanbul", "Izmir", "Bursa", "Antalya"]
MEMBERSHIP_TYPES = ["Basic", "Standard", "Premium"]
N_SAMPLES = 200


def generate_synthetic_dataset(n_samples: int = N_SAMPLES, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """
    Eğitim amaçlı sentetik müşteri ayrılma veri seti üretir.

    Churn olasılığı; kısa abonelik, yüksek destek talebi, düşük gelir ve
    Basic üyelik gibi faktörlerle mantıklı bir ilişki kurularak hesaplanır.
    """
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

    # Eksik değer simülasyonu (~%5)
    missing_indices_income = rng.choice(n_samples, size=int(n_samples * 0.03), replace=False)
    missing_indices_subscription = rng.choice(n_samples, size=int(n_samples * 0.02), replace=False)
    missing_indices_city = rng.choice(n_samples, size=int(n_samples * 0.02), replace=False)

    df.loc[missing_indices_income, "gelir"] = np.nan
    df.loc[missing_indices_subscription, "abonelik_suresi"] = np.nan
    df.loc[missing_indices_city, "sehir"] = np.nan

    return df


def load_or_create_dataset() -> pd.DataFrame:
    """Veri setini okur; yoksa sentetik veri üretir ve kaydeder."""
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        print(f"Veri seti dosyadan okundu: {DATA_PATH.name}")
    else:
        df = generate_synthetic_dataset()
        df.to_csv(DATA_PATH, index=False)
        print(f"Sentetik veri seti oluşturuldu ve kaydedildi: {DATA_PATH.name}")

    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Yeni öznitelikler üretir.

    - abonelik_yili: uzun süreli müşterilerin sadakat sinyali vermesi beklenir.
    - destek_talebi_var_mi: destek ihtiyacı churn riskiyle ilişkili olabilir.
    - gelir_grubu: gelir segmentasyonu modelin ayrım gücünü artırabilir.
    """
    result = df.copy()
    result["abonelik_yili"] = result["abonelik_suresi"] / 12
    result["destek_talebi_var_mi"] = (result["destek_talebi_sayisi"] > 0).astype(int)

    def income_group(value: float) -> str:
        if pd.isna(value):
            return "Bilinmiyor"
        if value < 25_000:
            return "Dusuk"
        if value < 50_000:
            return "Orta"
        return "Yuksek"

    result["gelir_grubu"] = result["gelir"].apply(income_group)
    return result


def explore_data(df: pd.DataFrame) -> None:
    """Temel veri inceleme çıktılarını konsola yazdırır."""
    print("\n" + "=" * 60)
    print("VERİ İNCELEME")
    print("=" * 60)

    print("\nİlk 5 satır:")
    print(df.head())

    print(f"\nSatır sayısı: {df.shape[0]}")
    print(f"Sütun sayısı: {df.shape[1]}")

    print("\nVeri tipleri:")
    print(df.dtypes)

    print("\nEksik değer sayıları:")
    missing = df.isnull().sum()
    print(missing)

    duplicate_count = df.duplicated().sum()
    print(f"\nTekrarlanan satır sayısı: {duplicate_count}")

    print("\nChurn sınıf dağılımı:")
    print(df[TARGET].value_counts().sort_index())

    print("\nChurn sınıf oranları:")
    print(df[TARGET].value_counts(normalize=True).sort_index().round(4))


def build_preprocessor() -> ColumnTransformer:
    """Sayısal ve kategorik sütunlar için ColumnTransformer oluşturur."""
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
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def split_data(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Veriyi train (%60), validation (%20) ve test (%20) olarak böler."""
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

    print("\n" + "=" * 60)
    print("VERİ BÖLME")
    print("=" * 60)
    print(f"Train boyutu: {X_train.shape[0]} (%{TRAIN_RATIO * 100:.0f})")
    print(f"Validation boyutu: {X_val.shape[0]} (%{VAL_RATIO * 100:.0f})")
    print(f"Test boyutu: {X_test.shape[0]} (%{TEST_RATIO * 100:.0f})")

    return X_train, X_val, X_test, y_train, y_val, y_test


def build_models(preprocessor: ColumnTransformer) -> dict[str, Pipeline]:
    """Eğitilecek modelleri sklearn Pipeline ile tanımlar."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                ),
            ]
        ),
        "K-Nearest Neighbors": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
                ),
            ]
        ),
    }


def evaluate_model(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict[str, float]:
    """Model tahminlerinden sınıflandırma metriklerini hesaplar."""
    y_pred = model.predict(X)
    return {
        "Accuracy": accuracy_score(y, y_pred),
        "Precision": precision_score(y, y_pred, zero_division=0),
        "Recall": recall_score(y, y_pred, zero_division=0),
        "F1-score": f1_score(y, y_pred, zero_division=0),
    }


def compare_models_on_validation(
    models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[pd.DataFrame, str, Pipeline]:
    """Modelleri eğitir, validation metriklerini karşılaştırır ve en iyiyi seçer."""
    results = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_val, y_val)
        metrics["Model"] = name
        results.append(metrics)

    comparison_df = pd.DataFrame(results).set_index("Model")
    comparison_df = comparison_df[["Accuracy", "Precision", "Recall", "F1-score"]]
    comparison_df = comparison_df.sort_values(
        by=["F1-score", "Recall", "Accuracy"],
        ascending=False,
    )

    print("\n" + "=" * 60)
    print("VALIDATION MODEL KARŞILAŞTIRMASI")
    print("=" * 60)
    print(comparison_df.round(4))

    best_model_name = comparison_df.index[0]
    best_model = models[best_model_name]

    print("\nModel seçim kriteri:")
    print("  1. Birincil: en yüksek validation F1-score")
    print("  2. Eşitlik: en yüksek validation Recall")
    print("  3. Eşitlik: en yüksek validation Accuracy")
    print(f"\nSeçilen model: {best_model_name}")

    return comparison_df, best_model_name, best_model


def evaluate_on_test(
    model: Pipeline,
    model_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict[str, float], np.ndarray]:
    """Seçilen modeli test setinde değerlendirir."""
    y_pred = model.predict(X_test)
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-score": f1_score(y_test, y_pred, zero_division=0),
    }
    cm = confusion_matrix(y_test, y_pred)

    print("\n" + "=" * 60)
    print("TEST SETİ DEĞERLENDİRMESİ")
    print("=" * 60)
    print(f"Seçilen model: {model_name}")
    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.4f}")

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

    return metrics, cm


def plot_confusion_matrix(cm: np.ndarray, output_path: Path) -> None:
    """Confusion matrix grafiğini Türkçe etiketlerle kaydeder."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    class_labels = ["Kalır (0)", "Ayrılır (1)"]
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_labels,
        yticklabels=class_labels,
        xlabel="Tahmin Edilen Sınıf",
        ylabel="Gerçek Sınıf",
        title="Müşteri Ayrılma Tahmini - Confusion Matrix",
    )

    threshold = cm.max() / 2 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"\nConfusion matrix kaydedildi: {output_path.name}")


def print_conclusion(
    comparison_df: pd.DataFrame,
    best_model_name: str,
    test_metrics: dict[str, float],
) -> None:
    """Gerçek metrik değerlerine dayalı kısa sonuç yorumu yazdırır."""
    validation_f1 = comparison_df.loc[best_model_name, "F1-score"]
    runner_up_name = comparison_df.index[1] if len(comparison_df.index) > 1 else best_model_name
    runner_up_f1 = comparison_df.loc[runner_up_name, "F1-score"]

    print("\n" + "=" * 60)
    print("KISA SONUC YORUMU")
    print("=" * 60)
    print(
        f"Validation asamasinda en iyi model '{best_model_name}' oldu "
        f"(F1-score: {validation_f1:.4f})."
    )
    if runner_up_name != best_model_name:
        print(
            f"Ikinci en iyi model '{runner_up_name}' "
            f"(F1-score: {runner_up_f1:.4f}) geride kaldi."
        )
    print("Model secimi birincil olarak validation F1-score degerine gore yapildi.")

    print(
        f"\nTest setinde {best_model_name} modeli "
        f"Accuracy={test_metrics['Accuracy']:.4f}, "
        f"Precision={test_metrics['Precision']:.4f}, "
        f"Recall={test_metrics['Recall']:.4f}, "
        f"F1-score={test_metrics['F1-score']:.4f} degerlerini uretti."
    )

    if test_metrics["Recall"] >= test_metrics["Precision"]:
        print(
            "Model ayrilan musterileri yakalamada (recall) biraz daha basarili gorunuyor; "
            "bu, churn tespiti acisindan degerli olabilir."
        )
    else:
        print(
            "Model ayrilma tahminlerinde precision recall'dan biraz daha yuksek; "
            "yanlis alarm orani dusuk olabilir."
        )

    print(
        f"\n{best_model_name} modelinin one cikmasinin olasi nedenleri: "
        "veri setindeki churn iliskileri ile model varsayimlarinin uyumu ve "
        "on isleme pipeline'inin tutarli uygulanmasi. Sonuclar sentetik veriye "
        "dayali oldugundan yorumlar temkinli degerlendirilmelidir."
    )


def main() -> None:
    """Ana makine öğrenmesi akışını çalıştırır."""
    np.random.seed(RANDOM_STATE)

    # 3. Veri setinin okunması veya oluşturulması
    df = load_or_create_dataset()

    # 4. Temel veri inceleme
    explore_data(df)

    # 5. Eksik değer kontrolü
    print("\n" + "=" * 60)
    print("EKSİK DEĞER KONTROLÜ")
    print("=" * 60)
    if df.isnull().sum().sum() == 0:
        print("Veri setinde eksik deger bulunmuyor.")
    else:
        print("Eksik degerler tespit edildi.")
        print("Doldurma islemleri sklearn Pipeline icinde uygulanacak (median / most_frequent).")

    # 6. Öznitelik üretimi
    df = create_features(df)

    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_columns]
    y = df[TARGET]

    # 7. Train-validation-test bölme
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    # 8. Ön işleme pipeline'ı
    preprocessor = build_preprocessor()

    # 9-11. Modellerin eğitilmesi, karşılaştırılması ve seçimi
    models = build_models(preprocessor)
    comparison_df, best_model_name, best_model = compare_models_on_validation(
        models, X_train, y_train, X_val, y_val
    )

    # 12-13. Test değerlendirmesi ve confusion matrix
    test_metrics, cm = evaluate_on_test(best_model, best_model_name, X_test, y_test)
    plot_confusion_matrix(cm, CONFUSION_MATRIX_PATH)

    # 14. Kısa sonuç yorumu
    print_conclusion(comparison_df, best_model_name, test_metrics)


if __name__ == "__main__":
    main()
