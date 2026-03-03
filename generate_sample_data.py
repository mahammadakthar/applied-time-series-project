import neurokit2 as nk
import pandas as pd
import numpy as np
import os

def generate_synthetic_data(duration_sec=7200, sampling_rate=250, output_path='data/synthetic_ecg.csv'):
    """
    Generate a 5-minute synthetic ECG signal with some baseline wander and noise.
    """
    print(f"Generating {duration_sec} seconds of synthetic ECG data at {sampling_rate} Hz...")
    
    # 1. Simulate base ECG
    # nk.ecg_simulate can take an array of heart rates if we want to simulate HRV
    # Let's create a varying heart rate to make HRV metrics interesting
    time = np.arange(duration_sec * sampling_rate) / sampling_rate
    
    # Base HR of 70, with slow oscillations (representing respiratory sinus arrhythmia and slow waves)
    hr_varying = 70 + 5 * np.sin(2 * np.pi * 0.05 * time) + 2 * np.sin(2 * np.pi * 0.2 * time)
    
    try:
        # Some versions of neurokit2 support passing an array to heart_rate
        ecg = nk.ecg_simulate(duration=duration_sec, sampling_rate=sampling_rate, heart_rate=hr_varying)
    except:
        # Fallback if array is not supported
        ecg = nk.ecg_simulate(duration=duration_sec, sampling_rate=sampling_rate, heart_rate=70)

    # 2. Add realistic noise (powerline, muscle artifacts, baseline wander)
    noise = nk.signal_noise(duration_sec, sampling_rate=sampling_rate, beta=-1.5) * 0.05 # pink noise
    baseline = nk.signal_simulate(duration_sec, sampling_rate=sampling_rate, frequency=0.05) * 0.2 # baseline wander
    
    final_ecg = ecg + noise + baseline

    # Create directory if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    df = pd.DataFrame({'ECG': final_ecg})
    df.to_csv(output_path, index=False)
    print(f"Successfully saved to {output_path}")

if __name__ == "__main__":
    generate_synthetic_data()
