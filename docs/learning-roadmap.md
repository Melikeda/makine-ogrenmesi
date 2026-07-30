# Öğrenme Yol Haritası

Bu doküman, Türkiye Yapay Zeka Akademisi Makine Öğrenmesi eğitim sürecindeki konuların ilerleme sırasını tanımlar.

## Faz 1 — Temel Altyapı

- [x] Python ve veri bilimi kütüphanelerine giriş (pandas, NumPy)
- [x] Veri seti okuma, inceleme ve temel analiz
- [x] Eksik değer tespiti ve doldurma
- [x] Aykırı değer analizi (IQR)
- [x] Kategorik encoding (Label, One-Hot)
- [x] Veri ölçeklendirme (StandardScaler, MinMaxScaler)
- [x] Train / validation / test bölme

**Modül:** [`1_data_preprocessing/`](../1_data_preprocessing/)

## Faz 2 — Öznitelik Mühendisliği

- [x] Mevcut sütunlardan yeni öznitelik üretimi
- [x] Korelasyon analizi
- [x] Korelasyon tabanlı özellik seçimi
- [ ] Domain-specific feature engineering uygulamaları

**Modül:** [`2_feature_engineering/`](../2_feature_engineering/)

## Faz 3 — Denetimli Öğrenme

- [x] K-Nearest Neighbors (KNN)
- [x] Logistic Regression
- [x] Support Vector Machine (SVM)
- [x] Decision Tree ve Random Forest
- [x] Linear / Polynomial / Lasso / Ridge Regresyon
- [ ] Ensemble yöntemleri (XGBoost, Gradient Boosting)
- [ ] Pipeline ve ColumnTransformer ile uçtan uca akış

**Modül:** [`3_supervised_learning/`](../3_supervised_learning/)

## Faz 4 — Denetimsiz Öğrenme

- [x] K-Means kümeleme
- [x] Agglomerative Clustering
- [x] Dendrogram görselleştirme
- [ ] DBSCAN
- [ ] Kümeleme metrikleri (Silhouette Score)

**Modül:** [`4_unsupervised_learning/`](../4_unsupervised_learning/)

## Faz 5 — Boyut İndirgeme

- [x] PCA (Principal Component Analysis)
- [x] t-SNE
- [ ] LDA (Linear Discriminant Analysis)

**Modül:** [`5_dimension_reduction/`](../5_dimension_reduction/)

## Faz 6 — Model Değerlendirme

- [x] K-Fold Cross Validation
- [x] Stratified K-Fold
- [x] Leave-One-Out (LOO)
- [ ] Precision-Recall eğrisi
- [ ] ROC-AUC analizi

**Modül:** [`6_cross_validation/`](../6_cross_validation/)

## Faz 7 — Hiperparametre Optimizasyonu

- [x] Grid Search
- [x] Random Search
- [ ] Bayesian Optimization
- [ ] Optuna ile otomatik arama

**Modül:** [`7_hyperparameter_tuning/`](../7_hyperparameter_tuning/)

## Faz 8 — Model Açıklanabilirliği

- [x] LIME ile tek tahmin açıklaması
- [x] SHAP ile özellik katkı analizi
- [ ] Permutation Importance
- [ ] Partial Dependence Plot

**Modül:** [`8_aciklanabilirlik/`](../8_aciklanabilirlik/)

## Faz 9 — Ödevler ve Projeler

- [x] Ara Ödev: Müşteri Ayrılma Tahmini ([`assignments/machine-learning-midterm/`](../assignments/machine-learning-midterm/))
- [x] Final Ödev: Uçtan Uca ML Projesi ([`assignments/machine-learning-final/`](../assignments/machine-learning-final/))
- [ ] Bağımsız portföy projesi (`projects/`)

## Faz 10 — İleri Konular (Planlanan)

- [ ] Derin öğrenmeye giriş
- [ ] Zaman serisi analizi
- [ ] NLP temelleri
- [ ] Model deployment (Streamlit / FastAPI)
- [ ] MLOps temelleri

---

> İlerleme durumunun güncel özeti için [`progress.md`](progress.md) dosyasına bakın.
