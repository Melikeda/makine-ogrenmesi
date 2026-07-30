# İlerleme Takibi

Bu dosya, eğitim sürecindeki tamamlanan ve planlanan çalışmaların kontrol listesidir.

Son güncelleme: 2026-07-30

---

## Eğitim Modülleri

### 1 — Veri Ön İşleme

- [x] Eksik değer analizi ve doldurma
- [x] IQR ile aykırı değer tespiti
- [x] Label encoding ve one-hot encoding
- [x] Standardization ve normalization
- [x] Train / validation / test bölme

### 2 — Öznitelik Mühendisliği

- [x] Yeni öznitelik üretimi
- [x] Korelasyon analizi
- [x] Özellik seçimi (korelasyon tabanlı)

### 3 — Denetimli Öğrenme

- [x] KNN — Breast Cancer sınıflandırma
- [x] Logistic Regression — Heart Disease
- [x] SVM — Digits çok sınıflı sınıflandırma
- [x] Decision Tree / Random Forest — Iris
- [x] Linear / Polynomial / Lasso / Ridge regresyon

### 4 — Denetimsiz Öğrenme

- [x] K-Means kümeleme
- [x] Agglomerative Clustering
- [x] Dendrogram görselleştirme

### 5 — Boyut İndirgeme

- [x] PCA — Iris 4D → 2D
- [x] t-SNE — Iris 4D → 2D

### 6 — Çapraz Doğrulama

- [x] K-Fold CV
- [x] Stratified K-Fold CV
- [x] Leave-One-Out CV

### 7 — Hiperparametre Ayarlama

- [x] Grid Search (KNN, Decision Tree, Logistic Regression)
- [x] Random Search karşılaştırması

### 8 — Açıklanabilirlik

- [x] LIME ile tek tahmin açıklaması
- [x] SHAP ile özellik katkı analizi

---

## Ödevler

- [x] **Ara Ödev:** Müşteri Ayrılma Tahmini
  - Klasör: [`assignments/machine-learning-midterm/`](../assignments/machine-learning-midterm/)
  - Modeller: Logistic Regression, KNN, Decision Tree
  - Test F1-score: 0.5926 (Logistic Regression)

- [x] **Final Ödev:** Uçtan Uca Müşteri Ayrılma Tahmini
  - Klasör: [`assignments/machine-learning-final/`](../assignments/machine-learning-final/)
  - Modeller: Logistic Regression, KNN, Decision Tree, Random Forest
  - Seçilen model: Decision Tree (GridSearchCV)
  - Test F1-score: 0.5294, ROC-AUC: 0.7074

---

## Projeler

- [ ] Bağımsız proje #1 (planlanıyor)

---

## Repository Düzenleme

- [x] Profesyonel README
- [x] Klasör yapısı (notes, assignments, projects, experiments, docs, assets)
- [x] Öğrenme yol haritası
- [x] Katkı rehberi (CONTRIBUTING.md)
- [x] .gitignore
- [ ] Upstream remote yapılandırması
- [ ] GitHub Topics ekleme

---

## Notlar

- [ ] Modül 1 notları
- [ ] Modül 3 notları (denetimli öğrenme özeti)

---

> Detaylı konu listesi için [`learning-roadmap.md`](learning-roadmap.md) dosyasına bakın.
