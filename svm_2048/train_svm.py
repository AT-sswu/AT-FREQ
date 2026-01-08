import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import joblib
from pathlib import Path
from data_processing import create_classification_dataset_fixed
from config import DATA_DIR, OUTPUT_DIR, MODEL_DIR, SVM_CONFIG

def train_svm_model():
    """SVM 모델 학습 및 튜닝 파이프라인"""
    print("데이터셋 생성 중...")
    X_train, y_train, X_test, y_test = create_classification_dataset_fixed(
        data_dir=DATA_DIR, output_dir=OUTPUT_DIR
    )
    print(f"훈련 데이터: {X_train.shape}, 테스트 데이터: {X_test.shape}")

    # 데이터 정규화 (선택: raw 데이터 사용 시 주석 처리)
    # scaler = StandardScaler()
    # X_train_scaled = scaler.fit_transform(X_train)
    # X_test_scaled = scaler.transform(X_test)
    
    # Raw 데이터 사용
    X_train_scaled = X_train
    X_test_scaled = X_test


    # SVM 모델 및 하이퍼파라미터 튜닝 (강한 클래스 균형 가중치)
    svm = SVC(class_weight={0: 1, 1: 30, 2: 20})  # 클래스 1에 더 강한 페널티
    param_grid = {
        'C': [0.1, 1, 10],
        'gamma': ['scale']
    }
    grid_search = GridSearchCV(svm, param_grid, cv=5, scoring='accuracy', verbose=1)
    print("하이퍼파라미터 튜닝 중...")
    grid_search.fit(X_train_scaled, y_train)

    # 최적 모델
    best_model = grid_search.best_estimator_
    print(f"최적 파라미터: {grid_search.best_params_}")
    print(f"최적 CV 정확도: {grid_search.best_score_:.4f}")

    # 테스트 평가
    y_pred = best_model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"테스트 정확도: {accuracy:.4f}")
    print("분류 보고서:")
    print(classification_report(y_test, y_pred))

    # 모델 및 전처리기 저장
    model_path = Path(MODEL_DIR) / "svm_model.pkl"
    scaler_path = Path(MODEL_DIR) / "scaler.pkl"
    joblib.dump(best_model, model_path)
    # Raw 데이터 사용 시 scaler 저장 생략
    # joblib.dump(scaler, scaler_path)
    print(f"모델 저장: {model_path}")

    # 결과 저장
    results_path = Path(OUTPUT_DIR) / "training_results.txt"
    with open(results_path, 'w', encoding='utf-8') as f:
        f.write(f"최적 파라미터: {grid_search.best_params_}\n")
        f.write(f"CV 정확도: {grid_search.best_score_:.4f}\n")
        f.write(f"테스트 정확도: {accuracy:.4f}\n")
        f.write("분류 보고서:\n")
        f.write(classification_report(y_test, y_pred))
    print(f"결과 저장: {results_path}")

if __name__ == "__main__":
    train_svm_model()