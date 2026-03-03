import neurokit2 as nk
import pandas as pd
import numpy as np

def clean_signal(signal, sampling_rate, method='neurokit'):
    """
    Apply bandpass filtering, noise removal, and baseline correction
    using neurokit2
    """
    try:
        # nk.ecg_clean handles bandpass filtering and baseline wander removal
        # Highpass at 0.5 Hz (baseline), lowpass at 50 Hz or powerline interference handling
        cleaned = nk.ecg_clean(signal, sampling_rate=sampling_rate, method=method)
        return cleaned
    except Exception as e:
        return np.array(signal)

def find_peaks(cleaned_signal, sampling_rate):
    """
    Find R-peaks computationally and extract RR intervals
    """
    try:
        # Find R-peaks
        _, info = nk.ecg_peaks(cleaned_signal, sampling_rate=sampling_rate)
        rpeaks = info["ECG_R_Peaks"]
        
        # Calculate RR intervals in milliseconds
        rr_intervals = np.diff(rpeaks) / sampling_rate * 1000 
        
        return rpeaks, rr_intervals
    except Exception as e:
        return [], []

def process_ecg_pipeline(signal, sampling_rate):
    """
    Full pipeline to output clean signal and rr intervals from raw signal
    """
    cleaned = clean_signal(signal, sampling_rate)
    rpeaks, rr_intervals = find_peaks(cleaned, sampling_rate)
    
    return {
        'cleaned_signal': cleaned,
        'rpeaks': rpeaks,
        'rr_intervals': rr_intervals
    }
