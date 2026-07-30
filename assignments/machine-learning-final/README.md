# Makine Öğrenmesi Final Projesi — Uçtan Uca Müşteri Ayrılma Tahmini

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Melikeda/makine-ogrenmesi/blob/main/assignments/machine-learning-final/machine_learning_final.ipynb)

**Türkiye Yapay Zeka Akademisi — Makine Öğrenmesi Final Ödevi**

Bu proje, Türkiye Yapay Zeka Akademisi Makine Öğrenmesi dersi kapsamında hazırlanmış **final ödev** çalışmasıdır.

---

## Projenin Amacı

Sentetik müşteri verisi üzerinde uçtan uca bir makine öğrenmesi projesi uygulamak: veri inceleme, aykırı değer analizi, öznitelik mühendisliği, öznitelik seçimi, model karşılaştırması, çapraz doğrulama, hiperparametre ayarlama, test değerlendirmesi ve açıklanabilirlik.

## Problem Tanımı

| Özellik | Açıklama |
|---------|----------|
| **Problem türü** | İkili sınıflandırma |
| **Hedef değişken** | `churn` |
| **churn = 0** | Müşteri kalır |
| **churn = 1** | Müşteri ayrılır |
| **İş amacı** | Ayrılma riski yüksek müşterileri erken tespit ederek proaktif müdahale planlamak |

Model, abonelik hizmeti kullanan müşterilerin hizmetten ayrılıp ayrılmayacağını tahmin etmeyi amaçlar.

## Veri Seti

| Özellik | Değer |
|---------|-------|
| **Kaynak** | Ara ödev ile aynı sentetik veri (`data/customer_churn_data.csv`) |
| **Satır sayısı** | 200 |
| **Churn oranı** | %35 (70 ayrılır / 130 kalır) |
| **Eksik değer** | `gelir` (6), `abonelik_suresi` (4), `sehir` (4) |
| **Gerçek veri mi?** | **Hayır** — eğitim amaçlı sentetik veri |

Veri gerçek müşteri kaydı değildir. Sonuçlar gerçek müşteri davranışı gibi yorumlanmamalıdır.

## Hedef Değişken

- **Sınıf 0:** Kalır (%65)
- **Sınıf 1:** Ayrılır (%35)

## Kullanılan Özellikler

**Ham özellikler:** `yas`, `gelir`, `abonelik_suresi`, `destek_talebi_sayisi`, `sehir`, `uyelik_tipi`

**Üretilen özellikler:**

| Özellik | Tanım | Olası Fayda |
|---------|-------|-------------|
| `abonelik_yili` | abonelik_suresi / 12 | Sadakat sinyali |
| `destek_talebi_var_mi` | destek > 0 → 1 | Destek ihtiyacı göstergesi |
| `gelir_abonelik_orani` | gelir / (abonelik_suresi + 1) | Gelirin süreye normalize edilmesi |
| `yuksek_destek_riski` | destek ≥ 8 → 1 | Yüksek destek riski |
| `gelir_grubu` | Düşük / Orta / Yüksek | Gelir segmentasyonu |
| `sadakat_segmenti` | Abonelik + üyelik birleşimi | Sadakat segmentasyonu |

## Veri Ön İşleme

- Sayısal: `SimpleImputer(median)` + `StandardScaler`
- Kategorik: `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")`
- Tüm adımlar `ColumnTransformer` + `Pipeline` içinde; fit yalnızca train setinde

## Aykırı Değer Yaklaşımı

- **Yöntem:** IQR (Q1 − 1.5×IQR, Q3 + 1.5×IQR)
- **Silme:** Yapılmadı
- **Clip:** Aykırı oranı ≤ %5 olan sütunlarda IQR sınırlarına göre sınırlama
- **Clip uygulanmayan:** `gelir_abonelik_orani` (%14.95 aykırı oran > %5 eşik)

## Öznitelik Seçimi

Train setinde fit edilen iki aşamalı seçim:

1. `VarianceThreshold(threshold=0.0)` — düşük varyanslı özellikleri eleme
2. `SelectKBest(mutual_info_classif, k=12)` — mutual information ile en iyi 12 özellik

## Train-Validation-Test Yapısı

| Küme | Oran | Boyut |
|------|------|-------|
| Train | %60 | 120 |
| Validation | %20 | 40 |
| Test | %20 | 40 |

`stratify=churn`, `random_state=42`

## Kullanılan Modeller

1. Logistic Regression
2. K-Nearest Neighbors
3. Decision Tree Classifier
4. Random Forest Classifier

## Çapraz Doğrulama

- `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- Yalnızca train setinde
- Scoring: `f1`

| Model | CV F1 Ort. | CV F1 Std |
|-------|------------|-----------|
| Decision Tree | 0.5489 | 0.0926 |
| Logistic Regression | 0.4427 | 0.0841 |
| Random Forest | 0.4256 | 0.0977 |
| K-Nearest Neighbors | 0.3576 | 0.2230 |

## Hiperparametre Ayarlama

**Seçilen model:** Decision Tree (`GridSearchCV`, 5-fold stratified, scoring=f1)

**En iyi parametreler:**

```python
{'classifier__criterion': 'gini',
 'classifier__max_depth': None,
 'classifier__min_samples_leaf': 1,
 'classifier__min_samples_split': 5}
```

**En iyi CV F1:** 0.5535

## Değerlendirme Metrikleri

Accuracy, Precision, Recall, F1-score, ROC-AUC (`zero_division=0`)

**Model seçim kriteri:** (1) CV F1 → (2) Validation F1 → (3) Validation Recall → (4) Overfitting riski

## Sonuçlar

### Validation Karşılaştırması

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|-----|---------|
| Logistic Regression | 0.7500 | 0.7000 | 0.5000 | 0.5833 | 0.7637 |
| Random Forest | 0.6250 | 0.4545 | 0.3571 | 0.4000 | 0.6085 |
| Decision Tree | 0.6500 | 0.5000 | 0.2857 | 0.3636 | 0.5659 |
| K-Nearest Neighbors | 0.6250 | 0.4286 | 0.2143 | 0.2857 | 0.5962 |

### Test Seti (Decision Tree — tuned)

| Metrik | Değer |
|--------|-------|
| Accuracy | 0.6000 |
| Precision | 0.4500 |
| Recall | 0.6429 |
| F1-score | 0.5294 |
| ROC-AUC | 0.7074 |

**Confusion Matrix:** `[[15, 11], [5, 9]]`

## Önemli Özellikler

| Sıra | Özellik | Önem |
|------|---------|------|
| 1 | abonelik_yili | 0.3615 |
| 2 | destek_talebi_var_mi | 0.2004 |
| 3 | destek_talebi_sayisi | 0.1447 |
| 4 | uyelik_tipi_Basic | 0.0840 |
| 5 | sehir_Istanbul | 0.0749 |

**Olası yorum (nedensellik değil):** Kısa abonelik süresi, destek talebi varlığı ve yüksek destek sayısı ayrılma riski ile istatistiksel olarak ilişkili görünebilir.

## Model Sınırlılıkları

- Veri **sentetiktir**; gerçek müşteri davranışını yansıtmaz
- Decision Tree validation F1 (0.36) ile test F1 (0.53) arasında fark var; küçük test seti (40) nedeniyle metrikler değişken olabilir
- Özellik önem değerleri nedensellik kanıtı değildir
- Sonuçlar doğrudan iş kararına dönüştürülmemelidir

## Dosya Yapısı

```
assignments/machine-learning-final/
├── machine_learning_final.py
├── data/
│   └── customer_churn_data.csv
├── outputs/
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── model_comparison.png
│   └── correlation_matrix.png
├── README.md
└── requirements.txt
```

## Kurulum

```bash
python -m venv venv
```

**Windows:**

```bash
venv\Scripts\activate
```

```bash
pip install -r assignments/machine-learning-final/requirements.txt
```

## Çalıştırma

**Google Colab:**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Melikeda/makine-ogrenmesi/blob/main/assignments/machine-learning-final/machine_learning_final.ipynb)

**Yerel:**

Proje kök dizininden:

```bash
python assignments/machine-learning-final/machine_learning_final.py
```

## Üretilen Grafikler

| Dosya | İçerik |
|-------|--------|
| `outputs/confusion_matrix.png` | Test confusion matrix |
| `outputs/model_comparison.png` | Validation F1 karşılaştırması |
| `outputs/feature_importance.png` | Top-10 özellik önemi |
| `outputs/correlation_matrix.png` | Sayısal değişken korelasyonları |

## Kaynak ve Eğitim Bilgisi

- **Kurum:** Türkiye Yapay Zeka Akademisi
- **Ders:** Makine Öğrenmesi
- **Ödev:** Final Ödev — Uçtan Uca Makine Öğrenmesi Projesi
- **Repository:** [Melikeda/makine-ogrenmesi](https://github.com/Melikeda/makine-ogrenmesi)
