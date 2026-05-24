# Data Science Project 32 — Pima Indians Diabetes Diagnosis (KNN + Threshold Tuning)

**Modül**: ML-03 (Sınıflandırma 1) • **Süre**: 3-4 saat

## 🎯 Proje Senaryosu

Bir sağlık merkezinde **data scientist** olarak çalışıyorsun. Doktorlar hastalardan basit medikal ölçümler alıyor (kan şekeri, kan basıncı, BMI, yaş vb.) ve senden bu ölçümlere bakarak hastanın **diyabet riski** taşıyıp taşımadığını tahmin eden bir model istiyorlar.

Ama bu klasik bir classification problemi değil — **medikal**:
- Yanlış pozitif (FP) → ek test, biraz para kaybı. Kötü ama yaşanır.
- **Yanlış negatif (FN) → "hasta ama 'sağlıklı' dedik" → hasta tedavi olmadan döner. ÇOK KÖTÜ.**

Yani bu projede `accuracy` değil **`recall` (duyarlılık)** kritik. Model emin değilse bile temkinli olmalı.

Bu projede ML-03 dersinde öğrendiklerini birleştirip uygulayacaksın:
- ✅ **KNN** algoritması ve mesafe mantığı
- ✅ **Eksik veri tespiti** (sentinel `0` değerleri)
- ✅ **StandardScaler** (KNN mesafe tabanlı → ZORUNLU)
- ✅ **Pipeline** ile data leakage'i önleme
- ✅ **Cross-validation** ile K seçimi
- ✅ **Threshold tuning** — yüksek recall için karar eşiğini düşürme
- ✅ **Confusion matrix** yorumlama (FN'ye odak)
- ✅ **predict_proba** — KNN olasılık çıktısı

## 📦 Proje Kurulumu

```bash
# Fork + clone
git clone <your-fork-url>
cd data-science-project-32

# Virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
# venv\Scripts\activate          # Windows

# Dependencies
pip install -r requirements.txt

# Auto test runner (dosya değişince çalışır)
python watch.py

# Manuel test
pytest tests/test_question.py -v
```

## 🔑 Kaizu Bağlantısı — `kaizu_config.py`

Skorunun Kaizu hesabına yazılması için **`kaizu_config.py`** dosyasını aç ve **`USER_ID`** alanını kendi user_id'nle değiştir:

```python
USER_ID = 0      # ← Kaizu profilinden alıp buraya yaz
PROJECT_ID = 712 # ← Bu projeye ait, dokunma
```

User_id'ni Kaizu profilinden bulabilirsin (Profile → Settings → User ID).

Skor göndermek için tüm testleri toplu çalıştırmalısın:

```bash
python tests/test_question.py
```

Bu komut tüm testleri çalıştırır, **passed/total oranını otomatik Kaizu'ya gönderir**. Geliştirme sırasında `pytest -v` kullanmaya devam edebilirsin (skor göndermez).

## 📊 Veri Seti

**Kaynak**: UCI Machine Learning Repository — *Pima Indians Diabetes Database* (1990, National Institute of Diabetes and Digestive and Kidney Diseases)

**Dosya**: `data/diabetes.csv` (repo içinde, indirmen gerekmez)

**Boyut**: 768 satır × 9 sütun
**Hedef dağılımı**: 500 sağlıklı (Outcome=0) / 268 diyabetik (Outcome=1) → ~%34.9 diyabet oranı

### Feature Dictionary

| # | Sütun | Ne ölçer? | Tip | Aralık |
|---|-------|-----------|-----|--------|
| 1 | `Pregnancies` | Toplam hamilelik sayısı | int | 0-17 |
| 2 | `Glucose` | Plazma glikoz konsantrasyonu (2 saatlik OGTT) | int | 0-199 |
| 3 | `BloodPressure` | Diyastolik kan basıncı (mm Hg) | int | 0-122 |
| 4 | `SkinThickness` | Triceps cilt kıvrım kalınlığı (mm) | int | 0-99 |
| 5 | `Insulin` | 2 saatlik serum insülin (mu U/ml) | int | 0-846 |
| 6 | `BMI` | Vücut kitle indeksi (kg/m²) | float | 0-67.1 |
| 7 | `DiabetesPedigreeFunction` | Diyabet soy ağacı fonksiyonu (genetik risk skoru) | float | 0.078-2.42 |
| 8 | `Age` | Yaş (yıl) | int | 21-81 |
| 9 | `Outcome` | **Hedef** — 1: diyabetik, 0: sağlıklı | int | 0/1 |

### Örnek Satırlar

```
Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age,Outcome
6,148,72,35,0,33.6,0.627,50,1
1,85,66,29,0,26.6,0.351,31,0
8,183,64,0,0,23.3,0.672,32,1
```

### Domain Notu

Pima Indians, ABD Arizona'da yaşayan yerel bir Amerikan topluluğudur ve dünyada en yüksek tip 2 diyabet oranlarından birine sahiptir (genetik + diyet faktörleri). Veri seti **sadece 21 yaş üstü kadınlardan** toplanmıştır. Bu nedenle bu model erkeklere veya çocuklara doğrudan generalize edilemez. Yine de medikal ML için klasik bir benchmark veri setidir.

### ⚠️ Veri Kalitesi Uyarısı

Veri setinde bazı sütunlarda `0` değerleri bulunur — ama **biyolojik olarak `0` imkansızdır**:
- `Glucose = 0` → ölü insan demek (mümkün değil)
- `BloodPressure = 0` → kalp durmuş demek
- `SkinThickness = 0`, `Insulin = 0`, `BMI = 0` → ölçüm yok / eksik kayıt

Bu değerler aslında **eksik veriyi gizli tutmak için kullanılmış sentinel (yer tutucu) `0`'lar**. Görevin: bunları tespit edip `NaN`'a çevirmek, sonra median ile doldurmak. `Pregnancies = 0` doğal olabilir (hiç hamile kalmamış), karıştırma.

## 📋 Görevler (`tasks/task_manager.py`)

`task_manager.py` dosyasındaki **15 fonksiyonu** sırayla doldur. Her task altta testler pass olana kadar düzenlenmeli.

1. **`load_diabetes_data(path)`** — `data/diabetes.csv` dosyasını pandas ile yükle
2. **`explore_data(df)`** — shape, class dağılımı, zero sayıları (sentinel tespiti)
3. **`clean_sentinel_zeros(df)`** — `0`'ları `NaN`'a çevir (5 medikal sütun)
4. **`impute_missing(df)`** — `NaN`'ları **median** ile doldur
5. **`split_data(df)`** — train/test böl (stratify, random_state=42)
6. **`build_knn_pipeline(k)`** — `StandardScaler` + `KNeighborsClassifier` Pipeline
7. **`train_model(pipeline, X_train, y_train)`** — fit et
8. **`evaluate_model(pipeline, X_test, y_test)`** — accuracy, precision, recall, f1, confusion matrix
9. **`find_best_k(X_train, y_train, k_values, cv)`** — cross-validation ile en iyi k
10. **`find_threshold_for_recall(pipeline, X_test, y_test, target_recall)`** — istenen recall'u sağlayan eşik
11. **`evaluate_at_threshold(pipeline, X_test, y_test, threshold)`** — özel eşikte metrikler
12. **`compare_thresholds(pipeline, X_test, y_test, thresholds)`** — birden fazla eşiği kıyasla
13. **`predict_patient(pipeline, patient_features, threshold)`** — tek hasta tahmini + risk seviyesi
14. **`cross_validate_model(pipeline, X, y, cv)`** — CV ile recall ölçümü
15. **`run_pipeline()`** — yukarıdaki tüm akışı uçtan uca çalıştır

## 🎓 Öğrenme Hedefleri

Bu projeyi bitirdiğinde:
- [x] KNN'in nasıl çalıştığını (öklid mesafesi, oy çoğunluğu) anlayacaksın
- [x] Mesafe tabanlı modellerin **scaling** olmadan çalışmayacağını göreceksin
- [x] Veri setlerinde gizli `0`'ların (sentinel) eksik veri olabileceğini fark edeceksin
- [x] Pipeline'larla data leakage'i nasıl engelleyeceğini öğreneceksin
- [x] Cross-validation ile hiperparametre seçimi yapacaksın
- [x] `predict_proba` ile **karar eşiği (threshold)** kavramını anlayacaksın
- [x] Medikal/finansal problemlerde **recall optimizasyonu**nun neden kritik olduğunu göreceksin
- [x] Confusion matrix'ten FN, FP, TP, TN okumayı pratik yapacaksın

## 🧪 Testler

Test dosyası: `tests/test_question.py` (17+ test)

Tümü pass olmalı:
- Veri yükleme + shape doğrulama
- Class dağılımı (500/268)
- Zero counts doğru tespit ediliyor mu
- `clean_sentinel_zeros` NaN üretiyor mu
- `impute_missing` NaN bırakmıyor mu
- Stratify çalışıyor (test'te ~%34.9 pozitif oran)
- Pipeline doğru tip
- Default threshold'da recall makul (>0.5)
- Threshold tuning recall'u **arttırıyor**
- `predict_patient` risk seviyesi mantıklı

## 📊 Beklenen Sonuçlar

```
Train: 614 örnek, Test: 154 örnek (stratify ile ~107/47)
Zero counts (sentinel): Insulin=374, SkinThickness=227, ...
Default threshold (0.5) test recall: ~0.55-0.65
Best k (CV ile): genellikle 11-21 arası
Threshold tuning (target_recall=0.85):
  → Yeni threshold ~0.30-0.40 civarı
  → Recall: 0.85+, precision biraz düşer (~0.55)
  → FN sayısı önemli ölçüde azalır
```

## 💡 İpuçları

- KNN mesafe tabanlı → **scaling unutursan model çöp olur**
- Pipeline kullan → `fit_transform` / `transform` farkını otomatik halleder
- `predict_proba(X)[:, 1]` → pozitif sınıf olasılığı
- `precision_recall_curve` → tüm threshold'lar için P/R verir
- target_recall'a ulaşan **en yüksek precision'a sahip threshold**'u seç
- K tek sayı (3, 5, 7, 9, 11, 15, 21) — tie kırma için
- `random_state=42` her yerde — tekrarlanabilirlik

## 🚫 Dikkat

- `tests/test_question.py` dosyasını **değiştirme**
- `random_state=42` değerini değiştirme (testler fail olur)
- `_solution/` klasörü yok (DB'de saklanır, dersin haftası geçince açılır)
- Dokunabileceğin **2 dosya**: `tasks/task_manager.py` (kodu yaz) + `kaizu_config.py` (sadece USER_ID)
