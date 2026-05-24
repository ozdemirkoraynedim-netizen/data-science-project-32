import pytest
import sys
import os
import numpy as np
import pandas as pd
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tasks.task_manager import (
    load_diabetes_data, explore_data, clean_sentinel_zeros, impute_missing,
    split_data, build_knn_pipeline, train_model, evaluate_model,
    find_best_k, find_threshold_for_recall, evaluate_at_threshold,
    compare_thresholds, predict_patient, cross_validate_model, run_pipeline,
)


# Yardımcı — eğitilmiş pipeline oluştur (testler için)
def _build_trained_pipeline(k=11):
    df = load_diabetes_data()
    df = clean_sentinel_zeros(df)
    df = impute_missing(df)
    X_train, X_test, y_train, y_test = split_data(df)
    pipe = build_knn_pipeline(k=k)
    train_model(pipe, X_train, y_train)
    return pipe, X_train, X_test, y_train, y_test


# 1. load_diabetes_data
def test_load_diabetes_data_shape():
    df = load_diabetes_data()
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (768, 9)


def test_load_diabetes_data_columns():
    df = load_diabetes_data()
    expected = {'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'}
    assert set(df.columns) == expected


# 2. explore_data
def test_explore_data_structure():
    df = load_diabetes_data()
    info = explore_data(df)
    assert info['shape'] == (768, 9)
    assert info['class_distribution'][0] == 500
    assert info['class_distribution'][1] == 268
    assert 0.34 < info['diabetes_rate'] < 0.36
    # Insulin'de en çok 0 olmalı (gerçek veriden)
    assert info['zero_counts']['Insulin'] == 374
    assert info['zero_counts']['SkinThickness'] == 227


# 3. clean_sentinel_zeros
def test_clean_sentinel_zeros_creates_nan():
    df = load_diabetes_data()
    df_clean = clean_sentinel_zeros(df)
    # Insulin'de 374 NaN olmalı
    assert df_clean['Insulin'].isna().sum() == 374
    # Pregnancies dokunulmamış olmalı (0 NaN'a çevrilmemiş)
    assert df_clean['Pregnancies'].isna().sum() == 0
    # Outcome dokunulmamış olmalı
    assert df_clean['Outcome'].isna().sum() == 0


def test_clean_sentinel_zeros_does_not_mutate():
    df = load_diabetes_data()
    original_zeros = (df['Insulin'] == 0).sum()
    _ = clean_sentinel_zeros(df)
    assert (df['Insulin'] == 0).sum() == original_zeros  # orijinal değişmemiş


# 4. impute_missing
def test_impute_missing_no_nans():
    df = load_diabetes_data()
    df = clean_sentinel_zeros(df)
    df_imp = impute_missing(df)
    assert df_imp.isna().sum().sum() == 0
    assert df_imp.shape == (768, 9)


# 5. split_data
def test_split_data_sizes():
    df = load_diabetes_data()
    df = clean_sentinel_zeros(df)
    df = impute_missing(df)
    X_train, X_test, y_train, y_test = split_data(df)
    assert X_train.shape[0] == 614
    assert X_test.shape[0] == 154
    # 8 feature (Outcome çıkarıldı)
    assert X_train.shape[1] == 8


def test_split_data_stratified():
    df = load_diabetes_data()
    df = clean_sentinel_zeros(df)
    df = impute_missing(df)
    _, _, _, y_test = split_data(df)
    # Test setinde diyabet oranı ~%34.9 olmalı
    rate = (y_test == 1).mean()
    assert 0.33 < rate < 0.37


# 6. build_knn_pipeline
def test_build_knn_pipeline_steps():
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import KNeighborsClassifier
    pipe = build_knn_pipeline(k=7)
    assert isinstance(pipe, Pipeline)
    assert isinstance(pipe.named_steps['scaler'], StandardScaler)
    assert isinstance(pipe.named_steps['knn'], KNeighborsClassifier)
    assert pipe.named_steps['knn'].n_neighbors == 7


# 7-8. train_model + evaluate_model
def test_evaluate_model_returns_dict():
    pipe, _, X_test, _, y_test = _build_trained_pipeline()
    result = evaluate_model(pipe, X_test, y_test)
    for key in ['accuracy', 'precision', 'recall', 'f1', 'confusion_matrix']:
        assert key in result
    assert result['confusion_matrix'].shape == (2, 2)
    # Reasonable performance bekliyoruz
    assert result['accuracy'] > 0.65


# 9. find_best_k
def test_find_best_k_structure():
    df = load_diabetes_data()
    df = clean_sentinel_zeros(df)
    df = impute_missing(df)
    X_train, _, y_train, _ = split_data(df)
    result = find_best_k(X_train, y_train, k_values=[3, 5, 7, 11], cv=3)
    assert set(result.keys()) == {'best_k', 'best_cv_score', 'all_scores'}
    assert result['best_k'] in [3, 5, 7, 11]
    assert len(result['all_scores']) == 4
    assert 0 < result['best_cv_score'] < 1


# 10. find_threshold_for_recall
def test_find_threshold_for_recall():
    pipe, _, X_test, _, y_test = _build_trained_pipeline()
    result = find_threshold_for_recall(pipe, X_test, y_test, target_recall=0.85)
    assert 'threshold' in result
    assert 'recall_achieved' in result
    assert 'precision_at_threshold' in result
    # Hedef recall'a ulaşılmalı
    assert result['recall_achieved'] >= 0.85
    # Threshold default 0.5'ten düşük olmalı (recall artırmak için)
    assert result['threshold'] < 0.5


# 11. evaluate_at_threshold
def test_evaluate_at_threshold_lower_increases_recall():
    pipe, _, X_test, _, y_test = _build_trained_pipeline()
    default = evaluate_at_threshold(pipe, X_test, y_test, 0.5)
    low = evaluate_at_threshold(pipe, X_test, y_test, 0.2)
    # Daha düşük threshold → daha yüksek recall
    assert low['recall'] >= default['recall']


# 12. compare_thresholds
def test_compare_thresholds_returns_list():
    pipe, _, X_test, _, y_test = _build_trained_pipeline()
    results = compare_thresholds(pipe, X_test, y_test, thresholds=[0.3, 0.5, 0.7])
    assert len(results) == 3
    assert all('threshold' in r and 'recall' in r for r in results)
    # Threshold düştükçe recall artar (monoton)
    assert results[0]['recall'] >= results[1]['recall'] >= results[2]['recall']


# 13. predict_patient
def test_predict_patient_structure():
    pipe, _, _, _, _ = _build_trained_pipeline()
    # Yüksek riskli hasta görünümlü
    sample = [6, 180, 80, 35, 200, 38.0, 0.7, 55]
    result = predict_patient(pipe, sample, threshold=0.5)
    assert 'predicted' in result
    assert 'probability' in result
    assert 'risk_level' in result
    assert result['predicted'] in [0, 1]
    assert 0 <= result['probability'] <= 1
    assert result['risk_level'] in ['low', 'medium', 'high']


def test_predict_patient_accepts_dict():
    pipe, _, _, _, _ = _build_trained_pipeline()
    patient = {
        'Pregnancies': 1, 'Glucose': 85, 'BloodPressure': 66,
        'SkinThickness': 29, 'Insulin': 94, 'BMI': 26.6,
        'DiabetesPedigreeFunction': 0.351, 'Age': 31,
    }
    result = predict_patient(pipe, patient)
    assert 'predicted' in result


# 14. cross_validate_model
def test_cross_validate_model():
    df = load_diabetes_data()
    df = clean_sentinel_zeros(df)
    df = impute_missing(df)
    y = df['Outcome']
    X = df.drop(columns=['Outcome'])
    pipe = build_knn_pipeline(k=11)
    result = cross_validate_model(pipe, X, y, cv=3)
    assert 'mean_recall' in result
    assert 'std_recall' in result
    assert len(result['scores']) == 3
    assert 0 < result['mean_recall'] < 1


# 15. run_pipeline
def test_run_pipeline_full():
    result = run_pipeline()
    for key in ['best_k', 'test_accuracy_default', 'test_recall_default',
                'test_recall_optimized', 'optimized_threshold', 'sample_prediction']:
        assert key in result
    # Threshold tuning recall'u arttırmalı (sıkı sıkıya)
    assert result['test_recall_optimized'] > result['test_recall_default']
    # Optimized recall hedefe ulaşmalı
    assert result['test_recall_optimized'] >= 0.85


# ──────────────────────────────────────────────────────
# Kaizu skor gönderimi — bu kısma DOKUNMA
# ──────────────────────────────────────────────────────

import requests


def _send_score(user_score):
    """Kaizu API'sine skor gönder. user_id ve project_id kaizu_config'ten gelir."""
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    try:
        from kaizu_config import USER_ID, PROJECT_ID
    except ImportError:
        print("⚠️  kaizu_config.py bulunamadı — skor gönderilmeyecek.")
        return

    if USER_ID == 0:
        print("⚠️  kaizu_config.py'de USER_ID=0 — kendi ID'ni yazmadın, skor gönderilmeyecek.")
        return

    url = "https://kaizu-api-8cd10af40cb3.herokuapp.com/projectLog"
    payload = {
        "user_id": USER_ID,
        "project_id": PROJECT_ID,
        "user_score": user_score,
        "is_auto": True,
    }
    try:
        r = requests.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=10)
        if r.status_code in (200, 201):
            print(f"✅ Skor gönderildi: {user_score}")
        else:
            print(f"⚠️  Skor gönderilemedi (HTTP {r.status_code})")
    except Exception as e:
        print(f"⚠️  Skor gönderilirken hata: {e}")


class _ResultCollector:
    def __init__(self):
        self.passed = 0
        self.failed = 0

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            if report.passed:
                self.passed += 1
            elif report.failed:
                self.failed += 1


def run_tests():
    """Tüm testleri çalıştır + skoru Kaizu'ya gönder."""
    collector = _ResultCollector()
    pytest.main([os.path.dirname(__file__), "-q"], plugins=[collector])
    total = collector.passed + collector.failed
    if total == 0:
        print("Hiç test çalışmadı.")
        return
    user_score = round((collector.passed / total) * 100, 2)
    print(f"\n📊 Toplam başarılı : {collector.passed}/{total}")
    print(f"📊 Skor            : {user_score}")
    _send_score(user_score)


if __name__ == "__main__":
    run_tests()
