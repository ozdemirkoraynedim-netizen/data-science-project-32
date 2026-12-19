"""
DS-32 — Pima Indians Diabetes Diagnosis (KNN + Threshold Tuning)

Bir sağlık merkezinde data scientist olarak çalışıyorsun. Hastalardan
toplanmış medikal ölçümlere bakarak diyabet riski tahmin eden bir model
kuracaksın. Yanlış negatif (hasta olduğu halde "sağlıklı" demek) çok
tehlikeli — bu yüzden sadece accuracy değil **recall** de kritik.

Her fonksiyonun pass kısmını doldur. Testleri çalıştır, hepsi geçene kadar
iterate et: `python watch.py` veya `pytest tests/test_question.py -v`
"""
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve
)

# 1. Veri setini yükle
def load_diabetes_data(path='data/diabetes.csv'):
    """
    data/diabetes.csv dosyasını pandas DataFrame olarak yükle.

    Args:
        path: csv dosyasının yolu (default: 'data/diabetes.csv')

    Returns:
        pd.DataFrame: 768 satır × 9 sütun
            Sütunlar: Pregnancies, Glucose, BloodPressure, SkinThickness,
                      Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome

    İpucu: pd.read_csv(path) yeterli.
    """
    return pd.read_csv(path)# load file/dosya yükle

# 2. Veriyi keşfet
def explore_data(df):
    """
    Veri seti hakkında özet istatistikler hesapla.

    Args:
        df: load_diabetes_data'dan dönen DataFrame

    Returns:
        dict: {
            'shape': (768, 9),
            'class_distribution': {0: 500, 1: 268},
            'diabetes_rate': float (0.349... gibi — pozitif sınıf oranı),
            'zero_counts': {
                'Glucose': int,
                'BloodPressure': int,
                'SkinThickness': int,
                'Insulin': int,
                'BMI': int,
            }
        }

    İpucu:
    - df['Outcome'].value_counts().to_dict() → sınıf dağılımı
    - (df[col] == 0).sum() → her sütundaki sıfır sayısı
    - diabetes_rate = pozitif / toplam
    """

    columns = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']  # Select columns / Sütunları belirle

    outcome = df['Outcome']  # Extract target / Hedef değişkeni al

    class_distribution = outcome.value_counts().to_dict()  # Count classes / Sınıfları say

    diabetes_rate = float(outcome.mean())  # Calculate positive rate / Pozitif sınıf oranını hesapla

    zero_mask = df[columns] == 0  # Detect zeros / Sıfırları tespit et

    zero_counts = zero_mask.sum(axis=0).to_dict()  # Count zeros / Sıfırları say

    return {  # Return statistics / İstatistikleri döndür
        'shape': df.shape,  # Dimensions / Boyut
        'class_distribution': class_distribution,  # Class counts / Sınıf sayıları
        'diabetes_rate': diabetes_rate,  # Positive rate / Pozitif oran
        'zero_counts': zero_counts  # Zero counts / Sıfır sayıları
    }


# 3. Sentinel 0'ları NaN'a çevir
def clean_sentinel_zeros(df):
    """
    Glucose, BloodPressure, SkinThickness, Insulin, BMI sütunlarında
    0 değerleri biyolojik olarak imkansızdır — bunlar aslında EKSİK
    veridir. 0'ları NaN'a çevir.

    Pregnancies = 0 doğal olabilir (hiç hamile kalmamış kadın),
    DOKUNMA. Outcome = 0 hedef sınıf (sağlıklı), DOKUNMA.

    Args:
        df: orijinal DataFrame

    Returns:
        pd.DataFrame: 0'ları NaN'a çevrilmiş yeni bir DataFrame
                     (orijinali değiştirme — df.copy() kullan!)

    İpucu:
    - df_clean = df.copy()
    - sentinel_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    - df_clean[sentinel_cols] = df_clean[sentinel_cols].replace(0, np.nan)
    """

    df_clean = df.copy()  # Copy data / Veriyi kopyala

    sentinel_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']  # Define columns / Sütunları belirle

    df_clean[sentinel_cols] = df_clean[sentinel_cols].replace(0, np.nan)  # Replace zeros / Sıfırları NaN yap

    return df_clean  # Return cleaned data / Temizlenmiş veriyi döndür


# 4. Eksik değerleri median ile doldur
def impute_missing(df):
    """
    DataFrame'deki NaN değerleri o sütunun median değeri ile doldur.

    Median'ı seçmenin sebebi: medikal veride outlier'lar olabilir
    (örn. çok yüksek Insulin) ve mean bunlardan etkilenir, median
    etkilenmez (robust).

    Args:
        df: clean_sentinel_zeros'tan dönen NaN'lı DataFrame

    Returns:
        pd.DataFrame: NaN içermeyen DataFrame

    İpucu: df.fillna(df.median()) — her sütunun kendi median'ı kullanılır.
    """

    medians = df.median()  # Calculate column medians / Sütun medyanlarını hesapla

    df_imputed = df.fillna(medians)  # Fill missing values / Eksik değerleri doldur

    return df_imputed  # Return imputed data / Doldurulmuş veriyi döndür


# 5. Train / test böl
def split_data(df):
    """
    DataFrame'i feature (X) ve target (y) olarak ayır, sonra train/test
    böl.

    - y = df['Outcome']
    - X = diğer 8 sütun
    - test_size = 0.2 (≈154 örnek test'e gider)
    - stratify = y (sınıf oranı korunsun)
    - random_state = 42

    Args:
        df: temizlenmiş + impute edilmiş DataFrame

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """

    X = df.drop(columns=['Outcome'])  # Extract features / Özellikleri ayır

    y = df['Outcome']  # Extract target / Hedefi ayır

    return train_test_split(  # Split data / Veriyi böl
        X, y,               # Features and target / Özellikler ve hedef
        test_size=0.2,      # Test proportion / Test oranı
        stratify=y,         # Preserve class ratios / Sınıf oranlarını koru
        random_state=42     # Ensure reproducibility / Tekrarlanabilirliği sağla
    )




# 6. KNN Pipeline kur
def build_knn_pipeline(k=5):
    """
    StandardScaler + KNeighborsClassifier'ı tek bir Pipeline içinde birleştir.

    KNN mesafe tabanlı olduğu için scaling ZORUNLU. Pipeline kullanmamız,
    fit/transform sırasında data leakage olmamasını otomatik garanti eder.

    Args:
        k: komşu sayısı (default 5)

    Returns:
        sklearn.pipeline.Pipeline: adımlar
            [('scaler', StandardScaler()), ('knn', KNeighborsClassifier(n_neighbors=k))]
    """

    pipeline = Pipeline([  # Combine steps / Adımları birleştir
        ('scaler', StandardScaler()),  # Standardize / Standardize et
        ('knn', KNeighborsClassifier(n_neighbors=k))  # Classify / Sınıflandır
    ])

    return pipeline  # Return pipeline / Pipeline'ı döndür


# 7. Modeli eğit
def train_model(pipeline, X_train, y_train):
    """
    Pipeline'ı train datasıyla fit et.

    Returns:
        sklearn.pipeline.Pipeline: eğitilmiş pipeline
    """
    return pipeline.fit(X_train, y_train)  # Fit and return / Eğit ve döndür


# 8. Modeli değerlendir (default threshold = 0.5)
def evaluate_model(pipeline, X_test, y_test):
    """
    Test seti üzerinde tahmin yap ve metrikleri hesapla.

    Returns:
        dict: {
            'accuracy': float,
            'precision': float,
            'recall': float,
            'f1': float,
            'confusion_matrix': np.array (shape (2, 2)),
        }

    İpucu:
    - from sklearn.metrics import accuracy_score, precision_score,
      recall_score, f1_score, confusion_matrix
    - y_pred = pipeline.predict(X_test)
    """

    y_pred = pipeline.predict(X_test)  # Predict classes / Sınıfları tahmin et

    return {  # Return metrics / Metrikleri döndür
        'accuracy': accuracy_score(y_test, y_pred),  # Overall accuracy / Genel doğruluk
        'precision': precision_score(y_test, y_pred),  # Positive precision / Pozitif kesinlik
        'recall': recall_score(y_test, y_pred),  # Sensitivity / Duyarlılık
        'f1': f1_score(y_test, y_pred),  # Harmonic mean / Harmonik ortalama
        'confusion_matrix': confusion_matrix(y_test, y_pred, labels=[0, 1])  # Class counts / Sınıflandırma sayıları
    }


# 9. Cross-validation ile en iyi k'yı bul
def find_best_k(X_train, y_train, k_values=[3, 5, 7, 9, 11, 15, 21], cv=5):
    """
    Her k değeri için yeni bir pipeline kur, cross_val_score ile
    accuracy'sini ölç, en iyi k'yı dön.

    NOT: Pipeline kullandığımız için scaling CV içinde otomatik doğru
    şekilde yapılır (her fold'da scaler'ı sadece train kısmıyla fit eder).

    Args:
        X_train, y_train: training verileri
        k_values: denenecek k listesi
        cv: kaç fold (default 5)

    Returns:
        dict: {
            'best_k': int,
            'best_cv_score': float (en iyi k'nın ortalama CV skoru),
            'all_scores': {k: cv_mean_score, ...}
        }

    İpucu:
    - from sklearn.model_selection import cross_val_score
    - cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='accuracy').mean()
    """

    all_scores = {}  # Initialize scores / Skor sözlüğünü oluştur

    for k in k_values:  # Iterate over candidates / Aday k değerlerini dolaş

        pipeline = build_knn_pipeline(k)  # Build model / Modeli oluştur

        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='accuracy')  # Cross-validate / Çapraz doğrula

        all_scores[k] = float(scores.mean())  # Store mean score / Ortalama skoru kaydet

    best_k = max(all_scores, key=all_scores.get)  # Find optimal k / Optimal k'yı bul

    return {  # Return results / Sonuçları döndür
        'best_k': best_k,  # Optimal k / En iyi k
        'best_cv_score': all_scores[best_k],  # Maximum score / Maksimum skor
        'all_scores': all_scores  # All mean scores / Tüm ortalama skorlar
    }


# 10. Hedef recall'a ulaşan threshold'u bul
def find_threshold_for_recall(pipeline, X_test, y_test, target_recall=0.85):
    """
    Modelin predict_proba çıktısı üzerinden, en az `target_recall` değerini
    sağlayan AMA mümkün olduğunca yüksek precision'a sahip threshold'u bul.

    Args:
        pipeline: eğitilmiş pipeline
        X_test, y_test: test seti
        target_recall: hedef minimum recall (default 0.85)

    Returns:
        dict: {
            'threshold': float (seçilen eşik),
            'recall_achieved': float (>= target_recall),
            'precision_at_threshold': float
        }



    İpucu:
    - from sklearn.metrics import precision_recall_curve
    - y_scores = pipeline.predict_proba(X_test)[:, 1]
    - precision, recall, thresholds = precision_recall_curve(y_test, y_scores)
    - Önemli: precision_recall_curve, recall artan threshold ile DÜŞER
      şeklinde sırasız döner. recall >= target_recall şartını sağlayan
      indeksler arasından precision'ı en yüksek olanı seç.
    - thresholds dizisi precision/recall'dan 1 eleman kısa olur (son
      eleman threshold=∞ için, recall=0, precision=1) — dikkat et.
    """

    y_scores = pipeline.predict_proba(X_test)[:, 1]  # Get probabilities / Olasılıkları al

    precision, recall, thresholds = precision_recall_curve(y_test, y_scores)  # Compute metrics / Metrikleri hesapla

    df = pd.DataFrame({  # Create table / Tablo oluştur
        'threshold': thresholds,  # Thresholds / Eşikler
        'precision': precision[:-1],  # Trim precision / Son precision'ı çıkar
        'recall': recall[:-1]  # Trim recall / Son recall'u çıkar
    })

    valid_df = df[df['recall'] >= target_recall]  # Filter feasible rows / Uygun satırları seç

    best_row = valid_df.loc[valid_df['precision'].idxmax()]  # Find optimum / Optimal satırı bul

    return {  # Return results / Sonuçları döndür
        'threshold': float(best_row['threshold']),
        'recall_achieved': float(best_row['recall']),
        'precision_at_threshold': float(best_row['precision'])
    }


# 11. Özel threshold'da değerlendirme
def evaluate_at_threshold(pipeline, X_test, y_test, threshold):
    """
    Default 0.5 yerine kendi seçtiğin threshold ile metrikleri hesapla.

    Args:
        pipeline: eğitilmiş pipeline
        X_test, y_test: test seti
        threshold: kullanılacak karar eşiği

    Returns:
        dict: {
            'accuracy', 'precision', 'recall', 'f1', 'confusion_matrix'
        }

    İpucu:
    - y_proba = pipeline.predict_proba(X_test)[:, 1]
    - y_pred = (y_proba >= threshold).astype(int)
    """

    y_proba = pipeline.predict_proba(X_test)[:, 1]  # Get probabilities / Olasılıkları al

    y_pred = (y_proba >= threshold).astype(int)  # Apply threshold / Karar eşiğini uygula

    return {  # Return metrics / Metrikleri döndür
        'accuracy': accuracy_score(y_test, y_pred),  # Accuracy / Doğruluk
        'precision': precision_score(y_test, y_pred),  # Precision / Kesinlik
        'recall': recall_score(y_test, y_pred),  # Recall / Duyarlılık
        'f1': f1_score(y_test, y_pred),  # F1 score / F1 skoru
        'confusion_matrix': confusion_matrix(y_test, y_pred, labels=[0, 1])  # Confusion matrix / Hata matrisi
    }


# 12. Farklı threshold'ları karşılaştır
def compare_thresholds(pipeline, X_test, y_test, thresholds=[0.3, 0.4, 0.5, 0.6, 0.7]):
    """
    Verilen her threshold için precision/recall/f1 hesapla.

    Returns:
        list of dict: her eleman:
            {
                'threshold': float,
                'precision': float,
                'recall': float,
                'f1': float,
            }
        Sıralama: thresholds parametresindeki sırada.

    İpucu: evaluate_at_threshold'u her threshold için çağırabilirsin.
    """

    results = []  # Initialize results / Sonuç listesini oluştur

    for threshold in thresholds:  # Iterate over thresholds / Eşikleri dolaş

        metrics = evaluate_at_threshold(pipeline, X_test, y_test, threshold)  # Evaluate model / Modeli değerlendir

        results.append({  # Append result / Sonucu listeye ekle
            'threshold': threshold,  # Decision threshold / Karar eşiği
            'precision': metrics['precision'],  # Precision / Kesinlik
            'recall': metrics['recall'],  # Recall / Duyarlılık
            'f1': metrics['f1']  # F1 score / F1 skoru
        })

    return results  # Return results / Sonuçları döndür

# 13. Tek hasta için tahmin + risk seviyesi
def predict_patient(pipeline, patient_features, threshold=0.5):
    """
    Tek bir hasta için tahmin yap ve risk seviyesini sınıflandır.

    Args:
        pipeline: eğitilmiş pipeline
        patient_features: tek hasta verisi (dict {col: val} VEYA 1D array/list,
                          8 feature — Outcome dışındaki sütunlar sıralı)
        threshold: karar eşiği (default 0.5)

    Returns:
        dict: {
            'predicted': 0 veya 1 (int),
            'probability': float (pozitif sınıf olasılığı),
            'risk_level': str ('low' / 'medium' / 'high')
        }
        Risk seviyeleri:
            - probability < 0.3 → 'low'
            - 0.3 <= probability < 0.6 → 'medium'
            - probability >= 0.6 → 'high'

    İpucu:
    - patient_features dict ise → pd.DataFrame([patient_features])
    - list/array ise → np.array(patient_features).reshape(1, -1)
    - proba = pipeline.predict_proba(X_new)[0, 1]
    """

    columns = pipeline.feature_names_in_  # Get feature names / Özellik isimlerini al

    X_new = pd.DataFrame([patient_features], columns=columns)  # Create patient row / Hasta satırını oluştur

    probability = float(pipeline.predict_proba(X_new)[0, 1])  # Estimate probability / Olasılığı tahmin et

    predicted = int(probability >= threshold)  # Predict class / Sınıfı tahmin et

    if probability < 0.3:  # Check low risk / Düşük riski kontrol et
        risk_level = 'low'  # Assign low risk / Düşük risk ata
    elif probability < 0.6:  # Check medium risk / Orta riski kontrol et
        risk_level = 'medium'  # Assign medium risk / Orta risk ata
    else:  # Otherwise / Aksi halde
        risk_level = 'high'  # Assign high risk / Yüksek risk ata

    return {  # Return prediction / Tahmini döndür
        'predicted': predicted,  # Predicted class / Tahmin edilen sınıf
        'probability': probability,  # Probability / Olasılık
        'risk_level': risk_level  # Risk category / Risk kategorisi
    }


# 14. Cross-validation — recall odaklı
def cross_validate_model(pipeline, X, y, cv=5):
    """
    Pipeline'ı cross-validation ile değerlendir — accuracy değil, RECALL
    kullan (medikal problem için kritik metrik).

    Returns:
        dict: {
            'mean_recall': float,
            'std_recall': float,
            'scores': list (her fold'un recall skoru)
        }

    İpucu:
    - from sklearn.model_selection import cross_val_score
    - scores = cross_val_score(pipeline, X, y, cv=cv, scoring='recall')
    - mean = scores.mean(), std = scores.std()
    - scores.tolist() ile listeye çevir
    """

    scores = cross_val_score(pipeline, X, y, cv=cv, scoring='recall')  # Compute CV recall / CV recall hesapla

    return {  # Return statistics / İstatistikleri döndür
        'mean_recall': float(scores.mean()),  # Calculate mean / Ortalamayı hesapla
        'std_recall': float(scores.std()),  # Calculate standard deviation / Standart sapmayı hesapla
        'scores': scores.tolist()  # Convert to list / Listeye dönüştür
    }


# 15. Tüm pipeline'ı uçtan uca çalıştır
def run_pipeline():
    """
    Yukarıdaki fonksiyonları birleştirip tam akışı çalıştır:
    1. Veri yükle
    2. Sentinel 0'ları temizle + median ile doldur
    3. Train/test böl
    4. find_best_k ile en iyi k'yı bul
    5. En iyi k ile pipeline kur, eğit
    6. Default threshold'da değerlendir
    7. find_threshold_for_recall ile recall=0.85 için eşik bul
    8. O eşikte yeniden değerlendir
    9. Örnek bir hasta için predict_patient çağır

    Returns:
        dict: {
            'best_k': int,
            'test_accuracy_default': float (threshold=0.5'te),
            'test_recall_default': float (threshold=0.5'te),
            'test_recall_optimized': float (yeni threshold'da, >= 0.85),
            'optimized_threshold': float,
            'sample_prediction': dict (predict_patient çıktısı),
        }
    """
    # Load and clean data / Veriyi yükle ve temizle
    df = load_diabetes_data()
    df = clean_sentinel_zeros(df)
    df = impute_missing(df)

    # Split data / Veriyi böl
    X_train, X_test, y_train, y_test = split_data(df)

    # Find optimal k / Optimal k'yı bul
    best_k = find_best_k(X_train, y_train)['best_k']

    # Build pipeline / Pipeline oluştur
    pipeline = build_knn_pipeline(k=best_k)

    # Train model / Modeli eğit
    pipeline = train_model(pipeline, X_train, y_train)

    # Evaluate default threshold / Standart eşiği değerlendir
    default_metrics = evaluate_model(pipeline, X_test, y_test)

    # Find optimal threshold / Optimal eşiği bul
    threshold = find_threshold_for_recall(
        pipeline, X_test, y_test, target_recall=0.85
    )['threshold']

    # Evaluate optimal threshold / Optimal eşiği değerlendir
    optimized_metrics = evaluate_at_threshold(
        pipeline, X_test, y_test, threshold
    )

    # Select sample patient / Örnek hasta seç
    patient = X_test.iloc[0].to_dict()

    # Predict patient / Hasta tahminini yap
    sample_prediction = predict_patient(pipeline, patient, threshold)

    # Return results / Sonuçları döndür
    return {
        'best_k': best_k,
        'test_accuracy_default': default_metrics['accuracy'],
        'test_recall_default': default_metrics['recall'],
        'test_recall_optimized': optimized_metrics['recall'],
        'optimized_threshold': threshold,
        'sample_prediction': sample_prediction
    }


if __name__ == "__main__":
    result = run_pipeline()
    print("📊 Pipeline Sonuçları:")
    print(f"  Best k             : {result['best_k']}")
    print(f"  Accuracy (default) : {result['test_accuracy_default']:.2%}")
    print(f"  Recall (default)   : {result['test_recall_default']:.2%}")
    print(f"  Recall (optimized) : {result['test_recall_optimized']:.2%}")
    print(f"  Threshold          : {result['optimized_threshold']:.3f}")
    print(f"  Sample prediction  : {result['sample_prediction']}")
