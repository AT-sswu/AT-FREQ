import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
import seaborn as sns


def calculate_snr_performance(y_test, y_pred, snr_test):
    """SNR별 정확도 계산"""
    snr_values = sorted(list(set(snr_test[snr_test != None])))
    
    snr_performance = {}
    
    for snr in snr_values:
        mask = snr_test == snr
        if mask.sum() > 0:
            accuracy = accuracy_score(y_test[mask], y_pred[mask])
            snr_performance[snr] = accuracy
            print(f"SNR {snr} dB: {accuracy:.4f} ({mask.sum()} samples)")
    
    # 원본 데이터 (SNR=None 또는 INF) 처리
    mask = snr_test == None
    if mask.sum() > 0:
        accuracy = accuracy_score(y_test[mask], y_pred[mask])
        snr_performance['INF'] = accuracy
        print(f"SNR INF (원본): {accuracy:.4f} ({mask.sum()} samples)")
    
    return snr_performance


def plot_snr_performance(snr_performance, output_dir):
    """SNR별 성능을 그래프로 시각화"""
    # 데이터 정렬
    snr_labels = []
    accuracies = []
    
    # INF부터 시작
    if 'INF' in snr_performance:
        snr_labels.append('INF')
        accuracies.append(snr_performance['INF'] * 100)
    
    # 나머지 SNR값들 정렬
    sorted_snrs = sorted([s for s in snr_performance.keys() if s != 'INF'], reverse=True)
    for snr in sorted_snrs:
        snr_labels.append(str(int(snr)))
        accuracies.append(snr_performance[snr] * 100)
    
    # 그래프 그리기
    plt.figure(figsize=(10, 6))
    bars = plt.bar(range(len(snr_labels)), accuracies, color='steelblue')
    
    # 정확도 값을 바 위에 표시
    for i, (bar, acc) in enumerate(zip(bars, accuracies)):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{acc:.2f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.xlabel('SNR (dB)', fontsize=12)
    plt.ylabel('Precision (%)', fontsize=12)
    plt.title('Performances Détection selon SNR', fontsize=14, fontweight='bold')
    plt.xticks(range(len(snr_labels)), snr_labels)
    plt.ylim(0, 105)
    plt.grid(axis='y', alpha=0.3)
    
    # 그래프 저장
    output_path = Path(output_dir) / "snr_performance.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"그래프 저장: {output_path}")
    plt.close()


def plot_confusion_matrix(y_test, y_pred, output_dir):
    """Confusion Matrix 시각화"""
    cm = confusion_matrix(y_test, y_pred)
    
    # 클래스 레이블 (40Hz, 50Hz, 60Hz)
    class_labels = ['40Hz', '50Hz', '60Hz']
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_labels, yticklabels=class_labels,
                cbar_kws={'label': 'Count'})
    
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    plt.title('Confusion Matrix - Harvester Frequency Classification', fontsize=14, fontweight='bold')
    
    # 그래프 저장
    output_path = Path(output_dir) / "confusion_matrix.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Confusion Matrix 저장: {output_path}")
    plt.close()


def plot_class_performance(y_test, y_pred, output_dir):
    """클래스별 성능 지표 (Precision, Recall, F1-Score) 시각화"""
    class_labels = ['40Hz', '50Hz', '60Hz']
    
    # 각 클래스별 지표 계산
    precisions = precision_score(y_test, y_pred, average=None)
    recalls = recall_score(y_test, y_pred, average=None)
    f1_scores = f1_score(y_test, y_pred, average=None)
    
    # 그래프 설정
    x = np.arange(len(class_labels))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 막대 그래프 그리기
    bars1 = ax.bar(x - width, precisions * 100, width, label='Precision', color='#3498db')
    bars2 = ax.bar(x, recalls * 100, width, label='Recall', color='#e74c3c')
    bars3 = ax.bar(x + width, f1_scores * 100, width, label='F1-Score', color='#2ecc71')
    
    # 값 표시
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # 라벨 및 제목
    ax.set_xlabel('Resonance Frequency', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score (%)', fontsize=12, fontweight='bold')
    ax.set_title('Class-wise Performance Metrics for Energy Harvester Detection', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(class_labels)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 110)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 그래프 저장
    output_path = Path(output_dir) / "class_performance.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"클래스별 성능 그래프 저장: {output_path}")
    plt.close()
    
    # 콘솔에 상세 정보 출력
    print("\n=== 클래스별 성능 지표 ===")
    for i, label in enumerate(class_labels):
        print(f"{label}:")
        print(f"  Precision: {precisions[i]:.4f}")
        print(f"  Recall: {recalls[i]:.4f}")
        print(f"  F1-Score: {f1_scores[i]:.4f}")


def plot_combined_performance(y_test, y_pred, output_dir):
    """Confusion Matrix와 클래스 성능을 함께 표시"""
    fig = plt.figure(figsize=(14, 5))
    
    # 1. Confusion Matrix (왼쪽)
    ax1 = plt.subplot(1, 2, 1)
    cm = confusion_matrix(y_test, y_pred)
    class_labels = ['40Hz', '50Hz', '60Hz']
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_labels, yticklabels=class_labels,
                cbar_kws={'label': 'Count'}, ax=ax1)
    ax1.set_xlabel('Predicted', fontsize=11, fontweight='bold')
    ax1.set_ylabel('True', fontsize=11, fontweight='bold')
    ax1.set_title('Confusion Matrix', fontsize=12, fontweight='bold')
    
    # 2. 클래스별 성능 (오른쪽)
    ax2 = plt.subplot(1, 2, 2)
    precisions = precision_score(y_test, y_pred, average=None) * 100
    recalls = recall_score(y_test, y_pred, average=None) * 100
    f1_scores = f1_score(y_test, y_pred, average=None) * 100
    
    x = np.arange(len(class_labels))
    width = 0.25
    
    ax2.bar(x - width, precisions, width, label='Precision', color='#3498db')
    ax2.bar(x, recalls, width, label='Recall', color='#e74c3c')
    ax2.bar(x + width, f1_scores, width, label='F1-Score', color='#2ecc71')
    
    ax2.set_xlabel('Resonance Frequency', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Score (%)', fontsize=11, fontweight='bold')
    ax2.set_title('Class-wise Performance Metrics', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(class_labels)
    ax2.legend(fontsize=10)
    ax2.set_ylim(0, 110)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.suptitle('Energy Harvester Frequency Classification Results', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    # 그래프 저장
    output_path = Path(output_dir) / "combined_performance.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"통합 성능 그래프 저장: {output_path}")
    plt.close()
