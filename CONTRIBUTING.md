# Katkı Rehberi

Bu repository kişisel bir öğrenme deposudur. Katkılar düzenli branch kullanımı ve Conventional Commits standardına uygun yapılmalıdır.

## Branch Kullanımı

| Branch türü | Örnek | Kullanım |
|-------------|-------|----------|
| `main` | — | Kararlı sürüm; doğrudan commit yapılmaz |
| `feature/` | `feature/yeni-proje` | Yeni özellik, proje veya ödev |
| `docs/` | `docs/repository-improvements` | Dokümantasyon güncellemeleri |
| `fix/` | `fix/script-hatasi` | Hata düzeltmeleri |
| `chore/` | `chore/bagimlilik-guncelleme` | Bakım ve yapılandırma |

**Kural:** `main` branch üzerinde doğrudan çalışma yapılmaz. Değişiklikler feature/docs branch'lerinde yapılır ve Pull Request ile birleştirilir.

## Commit Standardı — Conventional Commits

Commit mesajları şu formatta yazılır:

```
<type>: <kısa açıklama>
```

### Commit türleri

| Tür | Açıklama |
|-----|----------|
| `feat` | Yeni özellik, proje veya ödev |
| `docs` | Dokümantasyon değişikliği |
| `fix` | Hata düzeltmesi |
| `chore` | Bakım, yapılandırma, bağımlılık |
| `refactor` | Davranış değiştirmeyen kod düzenlemesi |
| `test` | Test ekleme veya güncelleme |

### Örnekler

```
feat: complete machine learning midterm assignment
docs: improve repository documentation
docs: add learning roadmap
chore: organize repository structure
chore: add Python gitignore
fix: correct data path in preprocessing script
```

## Kaynak Dosyaların Korunması

Aşağıdaki kurallara uyulmalıdır:

- `1_data_preprocessing/` … `8_aciklanabilirlik/` klasörlerindeki **kaynak eğitim dosyaları silinmez**
- Kaynak klasör yapısı ve numaralandırma **değiştirilmez**
- Kaynak scriptler taşınmaz; kişisel çalışmalar ayrı klasörlere eklenir
- Upstream repository ile fork ilişkisi korunur

## Yeni Çalışmaların Ekleneceği Klasörler

| İçerik türü | Klasör | Örnek |
|-------------|--------|-------|
| Ders notları, özetler | `notes/` | `notes/03-supervised-learning.md` |
| Ödevler | `assignments/` | `assignments/machine-learning-midterm/` |
| Bağımsız projeler | `projects/` | `projects/house-price-prediction/` |
| Hızlı denemeler, POC | `experiments/` | `experiments/knn-hyperparameter-test/` |
| Dokümantasyon | `docs/` | `docs/learning-roadmap.md` |
| Görseller, diyagramlar | `assets/` | `assets/ml-pipeline-diagram.png` |

Her yeni klasör veya proje için kısa bir `README.md` eklenmesi önerilir.

## Upstream Senkronizasyonu

Kaynak repository'den güncellemeleri almak için:

```bash
git remote add upstream https://github.com/turkiyeyapayzekaakademisi/makine-ogrenmesi.git
git fetch upstream
git checkout main
git merge upstream/main
```

Kişisel çalışmalarınızı kaybetmemek için merge öncesi branch'inizi yedekleyin.
