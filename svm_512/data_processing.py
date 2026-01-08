import pandas as pd
import numpy as np
from pathlib import Path
from scipy.fft import fft, fftfreq
from sklearn.model_selection import train_test_split
from config import DATA_DIR, OUTPUT_DIR, RESONANCE_FREQS, WINDOW_SIZE, STRIDE, TEST_SIZE, RANDOM_STATE, AUGMENTATION_SNR_DB, ENABLE_AUGMENTATION

def add_gaussian_noise_with_snr(signal, snr_db):
    """SNR(dB)을 기준으로 가우시안 노이즈를 추가하여 신호 증강"""
    # 신호 전력 계산
    signal_power = np.mean(signal ** 2)
    
    # SNR을 선형으로 변환
    snr_linear = 10 ** (snr_db / 10)
    
    # 노이즈 전력 계산
    noise_power = signal_power / snr_linear
    
    # 노이즈 표준편차
    noise_std = np.sqrt(noise_power)
    
    # 가우시안 노이즈 생성
    noise = np.random.normal(0, noise_std, len(signal))
    
    # 노이즈 추가
    augmented_signal = signal + noise
    
    return augmented_signal

def calculate_sample_rate(df, time_column='Time_us'):
    """데이터 기반 샘플링 주파수 계산: 센서 데이터의 실제 수집 간격을 파악함"""
    if time_column not in df.columns:
        time_column = df.columns[0]
    time_data = df[time_column].dropna().values  # 시간 데이터에서 결측치 제거 후 추출
    time_diffs = np.diff(time_data)  # 인접한 샘플 사이의 시간 간격(dt)들을 계산
    avg_time_diff_us = np.mean(time_diffs)  # 개별 샘플링 오차를 줄이기 위해 전체 간격의 평균을 사용
    sample_rate = 1 / (avg_time_diff_us / 1_000_000)  # 마이크로초(us) 단위를 초(s)로 환산하여 1초당 샘플 수(Hz) 도출
    return sample_rate


def extract_frequency_features(signal, sample_rate, target_bands=RESONANCE_FREQS):
    """FFT 기반 주파수 특징 추출 + 논문 공식 기반 전력 계산"""
    n = len(signal)
    fft_vals = fft(signal)
    freqs = fftfreq(n, 1 / sample_rate)
    
    positive_mask = freqs > 0
    freqs = freqs[positive_mask]
    fft_vals = np.abs(fft_vals[positive_mask])
    
    features = []
    
    # 1. 전체 FFT에서 가장 큰 피크 주파수 찾기 (전체 스펙트럼)
    peak_idx = np.argmax(fft_vals)
    peak_frequency = freqs[peak_idx]  # 실제 입력 주파수
    peak_magnitude = fft_vals[peak_idx]
    acceleration_amplitude = (2 * peak_magnitude / n)
    
    # 2. FFT 에너지 추출 (기존 방식 유지)
    for target_freq in target_bands:
        band_mask = (freqs >= target_freq - 5) & (freqs <= target_freq + 5)
        band_energy = np.sum(fft_vals[band_mask] ** 2)
        features.append(band_energy)
    
    # 3. 피크 주파수를 3개의 공진 하베스터(40, 50, 60Hz)에 각각 입력하여 전력 비교
    powers = []
    for resonance_freq in RESONANCE_FREQS:
        power = calculate_theoretical_power(
            acceleration_amplitude=acceleration_amplitude,
            frequency=peak_frequency,  # 실제 입력 주파수
            resonance_freq=resonance_freq  # 고정된 공진 하베스터
        )
        powers.append(power)
    
    return np.array(features), np.array(powers)


def calculate_theoretical_power(acceleration_amplitude, frequency, 
                                 resonance_freq,  # 필수 매개변수
                                 mass=0.001,  # 1g 기본값 (kg)
                                 zeta_e=0.01,  # 전기적 감쇠비 (논문 기본값)
                                 zeta_m=0.01,  # 기계적 감쇠비 (논문 기본값)
                                 scale_factor=1e6):  # μW 단위 변환
    """
    논문 Equation (5) 기반 이론적 전력 계산 (공진 주파수 응답 포함)
    
    P = (m·ζe·A²·ω²) / (4·ωn·ζT²·[(ωn² - ω²)² + (2·ζT·ωn·ω)²])
    
    공진 시 (ω ≈ ωn): 전력이 최대
    
    Parameters:
    -----------
    acceleration_amplitude : float
        가속도 진폭 A (m/s²)
    frequency : float
        입력 주파수 f (Hz) - 센서에서 측정된 실제 주파수
    resonance_freq : float
        하베스터의 공진 주파수 fn (Hz) - 40, 50, 60 중 하나
    mass : float
        하베스터 질량 m (kg), 기본값 1g
    zeta_e : float
        전기적 감쇠비 ζe (무차원), 논문 권장 = ζm
    zeta_m : float
        기계적 감쇠비 ζm (무차원), 논문 측정값 0.01
    scale_factor : float
        출력 단위 변환 (1e6: μW, 1e3: mW, 1: W)
    
    Returns:
    --------
    power : float
        예상 출력 전력 (μW)
    """
    omega = 2 * np.pi * frequency  # 입력 각주파수 (rad/s)
    omega_n = 2 * np.pi * resonance_freq  # 공진 각주파수 (rad/s)
    zeta_T = zeta_e + zeta_m  # 총 감쇠비
    
    if omega_n == 0 or zeta_T == 0:
        return 0.0
    
    # 주파수 응답 함수 (공진에서 최대)
    freq_response_denominator = (omega_n**2 - omega**2)**2 + (2 * zeta_T * omega_n * omega)**2
    
    if freq_response_denominator == 0:
        return 0.0
    
    # 전력 공식: 입력 주파수가 공진 주파수에 가까울수록 전력 증가
    power = (mass * zeta_e * acceleration_amplitude**2 * omega**2) / \
            (4 * omega_n * zeta_T**2 * freq_response_denominator)
    
    return power * scale_factor  # μW 변환

def energy_to_power(energies, efficiency_factors=[0.8, 0.9, 0.85]):
    """FFT 에너지를 하베스터 전력으로 전역 근사 변환 (간단한 계수 곱)"""
    # efficiency_factors: 40Hz, 50Hz, 60Hz 대역의 효율 계수 (예시 값, 실제 측정으로 조정)
    powers = [e * f for e, f in zip(energies, efficiency_factors)]
    return np.array(powers)

def assign_label(powers):
    """전력 비교 기반 레이블 할당: 40Hz, 50Hz, 60Hz 대역 전력을 비교해 가장 큰 쪽으로 분류"""
    if len(powers) < 3:
        return 0  # 기본값
    max_idx = np.argmax(powers)  # 가장 큰 전력의 인덱스
    
    # 디버깅: 처음 5개 샘플의 전력 분포 출력
    if not hasattr(assign_label, 'count'):
        assign_label.count = 0
    if assign_label.count < 5:
        print(f"샘플 {assign_label.count}: 40Hz={powers[0]:.2e}, 50Hz={powers[1]:.2e}, 60Hz={powers[2]:.2e}, 최대={max_idx}")
        assign_label.count += 1
    
    return max_idx  # 0: 40Hz, 1: 50Hz, 2: 60Hz

def sliding_window_split(signal, window_size=512, stride=256):
    """연속 신호를 분석 단위인 윈도우로 분할: Stride를 작게 주어 윈도우 간 Overlap(중첩) 발생 가능"""
    windows = [] 
    # 신호의 시작부터 끝까지 지정된 보폭(Stride)만큼 건너뛰며 데이터를 슬라이싱함
    for start in range(0, len(signal) - window_size + 1, stride):
        window = signal[start:start + window_size]
        windows.append(window)
    return windows

def process_single_signal(signal, sample_rate, window_size, stride, file_name, snr_db=None):
    """단일 파일에서 읽어온 신호 전처리 및 특징 추출 파이프라인 수행"""
    windows = sliding_window_split(signal, window_size=window_size, stride=stride)

    X_list, y_list = [], []
    powers_list = []  # 전력 통계 수집
    snr_list = []  # SNR 메타데이터 추적

    for window in windows:
        features, powers = extract_frequency_features(window, sample_rate)  # 튜플 언패킹
        label = assign_label(powers)  # powers를 직접 assign_label에 전달

        X_list.append(features)  # features만 저장 (3차원)
        y_list.append(label)
        powers_list.append(powers)  # 전력 데이터 저장
        snr_list.append(snr_db)  # SNR 정보 추적

    return X_list, y_list, powers_list, snr_list

def load_all_signals(data_dir):
    """지정된 경로의 모든 CSV 파일을 읽어와 물리적 의미가 있는 신호 객체로 변환"""
    data_path = Path(data_dir)
    csv_files = sorted(list(data_path.glob("*.csv")))

    signals = []

    for idx, file_path in enumerate(csv_files):
        try:
            df = pd.read_csv(file_path)
            if 'Accel_Z' not in df.columns: continue

            sample_rate = calculate_sample_rate(df)
            signal = df['Accel_Z'].dropna().values

            # 원본 신호 추가
            signals.append({
                'signal': signal,
                'sample_rate': sample_rate,
                'file_name': file_path.name,
                'signal_id': idx,  # 파일 단위 분할을 위해 고유 ID 부여
                'is_augmented': False,
                'snr_db': None
            })

            # 데이터 증강 적용 (SNR 기반 가우시안 노이즈)
            if ENABLE_AUGMENTATION:
                for snr_db in AUGMENTATION_SNR_DB:
                    augmented_signal = add_gaussian_noise_with_snr(signal, snr_db)
                    signals.append({
                        'signal': augmented_signal,
                        'sample_rate': sample_rate,
                        'file_name': f"{file_path.name}_aug_SNR{snr_db}dB",
                        'signal_id': idx,  # 동일 파일 그룹으로 유지 (데이터 누수 방지)
                        'is_augmented': True,
                        'snr_db': snr_db
                    })
        except Exception:
            continue
    return signals

def create_classification_dataset_fixed(data_dir, output_dir, window_size=WINDOW_SIZE,
                                        stride=STRIDE, test_size=TEST_SIZE, random_state=RANDOM_STATE):
                                        
    """[핵심 로직] 데이터 누수 방지를 고려한 학습/테스트 데이터셋 통합 생성 함수"""
    signals = load_all_signals(data_dir)

    # 데이터 누수(Data Leakage) 방지: 윈도우 단위로 섞으면 동일 파일의 파편이 Train/Test에 동시에 들어감
    # 이를 막기 위해 파일(Signal ID) 자체를 먼저 분리한 후, 분리된 그룹 내에서만 윈도우를 추출함
    signal_indices = np.arange(len(signals))
    train_indices, test_indices = train_test_split(
        signal_indices, test_size=test_size, random_state=random_state
    )

    X_train_all, y_train_all = [], []
    powers_train_all = []  # 훈련 데이터 전력 수집
    snr_train_all = []  # 훈련 데이터 SNR 메타데이터
    for idx in train_indices:
        signal_data = signals[idx]
        X_list, y_list, powers_list, snr_list = process_single_signal(
            signal_data['signal'], signal_data['sample_rate'], window_size, stride, signal_data['file_name'], signal_data['snr_db']
        )
        X_train_all.extend(X_list); y_train_all.extend(y_list)
        powers_train_all.extend(powers_list)
        snr_train_all.extend(snr_list)

    X_test_all, y_test_all = [], []
    powers_test_all = []  # 테스트 데이터 전력 수집
    snr_test_all = []  # 테스트 데이터 SNR 메타데이터
    for idx in test_indices:
        signal_data = signals[idx]

        # 테스트 셋은 학습 셋에서 보지 못한 독립적인 파일(신호)들로 구성됨
        X_list, y_list, powers_list, snr_list = process_single_signal(
            signal_data['signal'], signal_data['sample_rate'], window_size, stride, signal_data['file_name'], signal_data['snr_db']
        )
        X_test_all.extend(X_list); y_test_all.extend(y_list)
        powers_test_all.extend(powers_list)
        snr_test_all.extend(snr_list)

    # 머신러닝 모델의 입력을 위해 최종 데이터를 넘파이 행렬 형태로 변환
    X_train, y_train = np.array(X_train_all), np.array(y_train_all)
    X_train = X_train.reshape(X_train.shape[0], -1)  # 2D로 강제 변환
    X_test, y_test = np.array(X_test_all), np.array(y_test_all)
    X_test = X_test.reshape(X_test.shape[0], -1)  # 2D로 강제 변환
    
    # SNR 메타데이터도 배열로 변환
    snr_train = np.array(snr_train_all)
    snr_test = np.array(snr_test_all)
    
    # 레이블 분포 확인 (디버깅용)
    print(f"훈련 레이블 분포: {np.bincount(y_train)}")
    print(f"테스트 레이블 분포: {np.bincount(y_test)}")
    
    # 하베스터 예상 전력 통계 출력
    powers_train_array = np.array(powers_train_all)  # shape: (n_samples, 3)
    powers_test_array = np.array(powers_test_all)
    
    print("\n=== 에너지 하베스터 예상 전력 (μW) ===")
    print(f"훈련 데이터:")
    print(f"  40Hz - 평균: {np.mean(powers_train_array[:, 0]):.2e}, 최대: {np.max(powers_train_array[:, 0]):.2e}, 최소: {np.min(powers_train_array[:, 0]):.2e}")
    print(f"  50Hz - 평균: {np.mean(powers_train_array[:, 1]):.2e}, 최대: {np.max(powers_train_array[:, 1]):.2e}, 최소: {np.min(powers_train_array[:, 1]):.2e}")
    print(f"  60Hz - 평균: {np.mean(powers_train_array[:, 2]):.2e}, 최대: {np.max(powers_train_array[:, 2]):.2e}, 최소: {np.min(powers_train_array[:, 2]):.2e}")
    print(f"\n테스트 데이터:")
    print(f"  40Hz - 평균: {np.mean(powers_test_array[:, 0]):.2e}, 최대: {np.max(powers_test_array[:, 0]):.2e}, 최소: {np.min(powers_test_array[:, 0]):.2e}")
    print(f"  50Hz - 평균: {np.mean(powers_test_array[:, 1]):.2e}, 최대: {np.max(powers_test_array[:, 1]):.2e}, 최소: {np.min(powers_test_array[:, 1]):.2e}")
    print(f"  60Hz - 평균: {np.mean(powers_test_array[:, 2]):.2e}, 최대: {np.max(powers_test_array[:, 2]):.2e}, 최소: {np.min(powers_test_array[:, 2]):.2e}")
    
    # 샘플 예시 출력
    print(f"\n첫 5개 샘플의 예상 전력 (μW):")
    for i in range(min(5, len(powers_train_array))):
        print(f"  샘플 {i}: 40Hz={powers_train_array[i, 0]:.2e}, 50Hz={powers_train_array[i, 1]:.2e}, 60Hz={powers_train_array[i, 2]:.2e}, 레이블={y_train[i]}")
    
    return X_train, y_train, X_test, y_test, snr_train, snr_test

