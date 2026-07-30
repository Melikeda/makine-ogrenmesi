# Makine Öğrenmesi — Kişisel Öğrenme Deposu

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![pandas](https://img.shields.io/badge/pandas-3.0-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-2.4-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.11-11557C)](https://matplotlib.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-0.13-4C72B0)](https://seaborn.pydata.org/)
[![Last Commit](https://img.shields.io/github/last-commit/Melikeda/makine-ogrenmesi)](https://github.com/Melikeda/makine-ogrenmesi/commits/main)

> Türkiye Yapay Zeka Akademisi Makine Öğrenmesi eğitim sürecindeki uygulamalarımı, notlarımı ve projelerimi belgelediğim kişisel çalışma deposu.

---

## Proje Hakkında

Bu repository, [Türkiye Yapay Zeka Akademisi Makine Öğrenmesi](https://github.com/turkiyeyapayzekaakademisi/makine-ogrenmesi) eğitim repository'sinden **fork** edilmiştir. Kaynak eğitim materyalleri korunurken; kişisel notlar, ödevler, projeler ve deneyler ayrı klasörlerde geliştirilmektedir.

**Bu repository, Türkiye Yapay Zeka Akademisi Makine Öğrenmesi eğitim repository'sinden fork edilmiştir. Kişisel çalışmalarım, notlarım ve uygulamalarım bu repository üzerinde geliştirilmektedir.**

## Amaç

- Makine öğrenmesi kavramlarını modül modül uygulayarak pekiştirmek
- Eğitim içeriğini bozmadan kişisel çalışmaları düzenli biçimde arşivlemek
- Portföyde sergilenebilir, okunabilir ve sürdürülebilir bir yapı oluşturmak
- Öğrenme ilerlemesini dokümante etmek

## Öğrenme Yolculuğu

Eğitim içeriği 8 ana modülden oluşur. Her modül, bir sonraki adım için temel oluşturacak şekilde sıralanmıştır:

1. **Veri Ön İşleme** — Eksik değer, aykırı değer, encoding, scaling
2. **Öznitelik Mühendisliği** — Yeni özellik üretimi, korelasyon tabanlı seçim
3. **Denetimli Öğrenme** — Sınıflandırma ve regresyon algoritmaları
4. **Denetimsiz Öğrenme** — Kümeleme yöntemleri
5. **Boyut İndirgeme** — PCA ve t-SNE
6. **Çapraz Doğrulama** — Model değerlendirme stratejileri
7. **Hiperparametre Ayarlama** — Grid Search ve Random Search
8. **Açıklanabilirlik** — LIME ve SHAP ile model yorumlama

## Eğitim İçeriği

| Modül | Klasör | Konu | Dosyalar |
|-------|--------|------|----------|
| 1 | [`1_data_preprocessing/`](1_data_preprocessing/) | Veri ön işleme | `data_preprocessing.py` |
| 2 | [`2_feature_engineering/`](2_feature_engineering/) | Öznitelik mühendisliği | `feature_engineering.py` |
| 3 | [`3_supervised_learning/`](3_supervised_learning/) | Denetimli öğrenme | `knn.py`, `logistic_regression.py`, `svm.py`, `decision_tree_random_forest.py`, `linear_polynomial_lasso_ridge.py` |
| 4 | [`4_unsupervised_learning/`](4_unsupervised_learning/) | Kümeleme | `clustering.py` |
| 5 | [`5_dimension_reduction/`](5_dimension_reduction/) | Boyut indirgeme | `pca_tsne.py` |
| 6 | [`6_cross_validation/`](6_cross_validation/) | Çapraz doğrulama | `capraz_dogrulama.py` |
| 7 | [`7_hyperparameter_tuning/`](7_hyperparameter_tuning/) | Hiperparametre ayarlama | `hiperparametre_ayarlama.py` |
| 8 | [`8_aciklanabilirlik/`](8_aciklanabilirlik/) | Model açıklanabilirliği | `aciklanabilirlik.py` |

## Repository Yapısı

```
makine-ogrenmesi/
│
├── 1_data_preprocessing/       # Kaynak eğitim — Veri ön işleme
├── 2_feature_engineering/      # Kaynak eğitim — Öznitelik mühendisliği
├── 3_supervised_learning/      # Kaynak eğitim — Denetimli öğrenme
├── 4_unsupervised_learning/    # Kaynak eğitim — Denetimsiz öğrenme
├── 5_dimension_reduction/      # Kaynak eğitim — Boyut indirgeme
├── 6_cross_validation/         # Kaynak eğitim — Çapraz doğrulama
├── 7_hyperparameter_tuning/    # Kaynak eğitim — Hiperparametre ayarlama
├── 8_aciklanabilirlik/         # Kaynak eğitim — Açıklanabilirlik
│
├── notes/                      # Kişisel ders notları
├── assignments/                # Ödevler
│   ├── machine-learning-midterm/   # Ara ödev — churn tahmini
│   └── machine-learning-final/     # Final ödev — uçtan uca ML projesi
├── projects/                   # Bağımsız projeler
├── experiments/                # Hızlı denemeler
├── docs/                       # Dokümantasyon
├── assets/                     # Görseller ve diyagramlar
│
├── README.md
└── CONTRIBUTING.md
```

## Kullanılan Teknolojiler

| Kategori | Araçlar |
|----------|---------|
| Dil | Python 3.11+ |
| Veri işleme | pandas, NumPy |
| Makine öğrenmesi | scikit-learn |
| Görselleştirme | Matplotlib, Seaborn |
| Açıklanabilirlik | LIME, SHAP |
| Veri kaynakları | UCI ML Repository, sklearn built-in datasets |

## Makine Öğrenmesi Konuları

- Veri temizleme ve ön işleme (imputation, encoding, scaling)
- Öznitelik mühendisliği ve özellik seçimi
- Sınıflandırma: Logistic Regression, KNN, SVM, Decision Tree, Random Forest
- Regresyon: Linear, Polynomial, Lasso, Ridge
- Kümeleme: K-Means, Agglomerative Clustering
- Boyut indirgeme: PCA, t-SNE
- Model değerlendirme: Cross-validation, classification metrics
- Hiperparametre optimizasyonu: Grid Search, Random Search
- Model açıklanabilirliği: LIME, SHAP

## Öne Çıkan Çalışmalar

| Çalışma | Açıklama | Colab | Bağlantı |
|---------|----------|-------|----------|
| Ara Ödev | Temel ML pipeline — churn tahmini | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Melikeda/makine-ogrenmesi/blob/main/assignments/machine-learning-midterm/churn_prediction.ipynb) | [`machine-learning-midterm/`](assignments/machine-learning-midterm/) |
| Final Ödev | CV, hiperparametre tuning, açıklanabilirlik | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Melikeda/makine-ogrenmesi/blob/main/assignments/machine-learning-final/machine_learning_final.ipynb) | [`machine-learning-final/`](assignments/machine-learning-final/) |
| Öğrenme Yol Haritası | Konu bazlı ilerleme planı | [`docs/learning-roadmap.md`](docs/learning-roadmap.md) |
| İlerleme Takibi | Tamamlanan modüller ve ödevler | [`docs/progress.md`](docs/progress.md) |

## Ödevler

| Ödev | Klasör | Durum |
|------|--------|-------|
| Makine Öğrenmesi Ara Ödev — Müşteri Ayrılma Tahmini | [`assignments/machine-learning-midterm/`](assignments/machine-learning-midterm/) | Tamamlandı |
| Makine Öğrenmesi Final Ödev — Uçtan Uca ML Projesi | [`assignments/machine-learning-final/`](assignments/machine-learning-final/) | Tamamlandı |

Ara ödev; sentetik müşteri verisi üzerinde temel ML pipeline (ön işleme, model karşılaştırması, test değerlendirmesi) içerir.

## Final Ödevi

**Konu:** Uçtan Uca Müşteri Ayrılma Tahmini (İkili Sınıflandırma)

| Özellik | Detay |
|---------|-------|
| **Problem** | Müşteri ayrılma (`churn`) tahmini |
| **Modeller** | Logistic Regression, KNN, Decision Tree, Random Forest |
| **Kapsam** | Aykırı değer analizi, öznitelik seçimi, çapraz doğrulama, hiperparametre ayarlama, açıklanabilirlik |
| **Klasör** | [`assignments/machine-learning-final/`](assignments/machine-learning-final/) |

```bash
pip install -r assignments/machine-learning-final/requirements.txt
python assignments/machine-learning-final/machine_learning_final.py
```

## Projeler

Bağımsız makine öğrenmesi projeleri [`projects/`](projects/) klasöründe geliştirilecektir. Henüz proje eklenmemiştir.

## Kurulum

```bash
git clone https://github.com/Melikeda/makine-ogrenmesi.git
cd makine-ogrenmesi
python -m venv venv
```

**Windows:**

```bash
venv\Scripts\activate
```

Modül bağımlılıklarını yüklemek için ilgili klasördeki `requirements.txt` dosyasını kullanın:

```bash
pip install -r 1_data_preprocessing/requirements.txt
```

## Kullanım

Her modül bağımsız bir Python scriptidir. İlgili klasöre gidip scripti çalıştırın:

```bash
cd 3_supervised_learning
python knn.py
```

Ödev çalıştırma:

```bash
pip install -r assignments/machine-learning-midterm/requirements.txt
python assignments/machine-learning-midterm/churn_prediction.py
```

> **Not:** Bazı scriptler harici veri setleri (UCI) indirir; internet bağlantısı gerekebilir.

## Öğrenme Yol Haritası

Detaylı ilerleme planı için [`docs/learning-roadmap.md`](docs/learning-roadmap.md) dosyasına bakın.

Tamamlanan çalışmaların takibi için [`docs/progress.md`](docs/progress.md), yararlı kaynaklar için [`docs/resources.md`](docs/resources.md) dosyalarını inceleyin.

## Kaynak

- **Upstream repository:** [turkiyeyapayzekaakademisi/makine-ogrenmesi](https://github.com/turkiyeyapayzekaakademisi/makine-ogrenmesi)
- **Kurum:** [Türkiye Yapay Zeka Akademisi](https://github.com/turkiyeyapayzekaakademisi)

Bu repository, Türkiye Yapay Zeka Akademisi Makine Öğrenmesi eğitim repository'sinden fork edilmiştir. Kişisel çalışmalarım, notlarım ve uygulamalarım bu repository üzerinde geliştirilmektedir.

## Teşekkür

Bu öğrenme yolculuğunda emeği geçen **Türkiye Yapay Zeka Akademisi** eğitmenlerine ve içerik ekibine teşekkür ederim.

## Lisans

Kaynak eğitim repository'sinin lisans koşulları geçerlidir. Bu fork üzerindeki kişisel çalışmalar, upstream repository'nin lisansına tabidir. Detaylar için [upstream repository](https://github.com/turkiyeyapayzekaakademisi/makine-ogrenmesi) sayfasına bakın.
