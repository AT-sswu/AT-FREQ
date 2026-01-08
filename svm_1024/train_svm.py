import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import joblib
from pathlib import Path
from data_processing import create_classification_dataset_fixed
from config import DATA_DIR, OUTPUT_DIR, MODEL_DIR, SVM_CONFIG
from visualization import calculate_snr_performance, plot_snr_performance, plot_confusion_matrix, plot_class_performance, plot_combined_performance

def train_svm_model():
    """SVM 모델 학습 및 튜닝 파이프라인"""
    print("데이터셋 생성 중...")
    X_train, y_train, X_test, y_test, snr_train, snr_test = create_classification_dataset_fixed(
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

    # SVM 모델 (자동 균형 가중치)
    class_weight = 'balanced'
    print(f"\n=== 클래스 가중치: {class_weight} ===\n")
    
    svm = SVC(C=10, gamma='scale', class_weight=class_weight)
    print("모델 학습 중...")
    svm.fit(X_train_scaled, y_train)

    # 모델 평가
    print(f"훈련 정확도: {svm.score(X_train_scaled, y_train):.4f}")

    # 테스트 평가
    y_pred = svm.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"테스트 정확도: {accuracy:.4f}")
    print("분류 보고서:")
    print(classification_report(y_test, y_pred))

    # SNR별 성능 계산
    print("\n=== SNR별 성능 ===")
    snr_performance = calculate_snr_performance(y_test, y_pred, snr_test)
    plot_snr_performance(snr_performance, OUTPUT_DIR)
    
    # 클래스별 성능 시각화
    print("\n=== 클래스 성능 시각화 ===")
    plot_confusion_matrix(y_test, y_pred, OUTPUT_DIR)
    plot_class_performance(y_test, y_pred, OUTPUT_DIR)
    plot_combined_performance(y_test, y_pred, OUTPUT_DIR)

    # 모델 저장
    model_path = Path(MODEL_DIR) / "svm_model.pkl"
    joblib.dump(svm, model_path)
    print(f"모델 저장: {model_path}")

    # 결과 저장
    results_path = Path(OUTPUT_DIR) / "training_results.txt"
    with open(results_path, 'w', encoding='utf-8') as f:
        f.write(f"파라미터: C=10, gamma='scale', class_weight={str(class_weight)}\n")
        f.write(f"훈련 정확도: {svm.score(X_train_scaled, y_train):.4f}\n")
        f.write(f"테스트 정확도: {accuracy:.4f}\n")
        f.write("분류 보고서:\n")
        f.write(classification_report(y_test, y_pred))
    print(f"결과 저장: {results_path}")

if __name__ == "__main__":
    train_svm_model()