import pandas as pd
import numpy as np
import mne
import os
from utils.ecg_digitizer import process_ecg_image

def load_data(uploaded_file, file_type):
    """
    Load data from uploaded CSV or EDF file
    """
    if file_type == 'csv':
        try:
            df = pd.read_csv(uploaded_file)
            return df
        except Exception as e:
            raise ValueError(f"Error reading CSV: {str(e)}")
    elif file_type == 'edf':
        try:
            # mne requires a physical file path
            with open("temp.edf", "wb") as f:
                f.write(uploaded_file.getbuffer())
            raw = mne.io.read_raw_edf("temp.edf", preload=True, verbose=False)
            data = raw.get_data().T
            channels = raw.ch_names
            df = pd.DataFrame(data, columns=channels)
            os.remove("temp.edf")
            return df, raw.info['sfreq']
        except Exception as e:
            raise ValueError(f"Error reading EDF: {str(e)}")
    elif file_type.lower() in ['png', 'jpg', 'jpeg']:
        try:
            df = process_ecg_image(uploaded_file)
            return df
        except Exception as e:
            raise ValueError(f"Error digitizing ECG Image: {str(e)}")
    else:
        raise ValueError("Unsupported file type")

def segment_data(data, window_size_sec, sampling_rate):
    """
    Segment data into fixed windows (e.g., 30s or 60s)
    """
    window_size_samples = int(window_size_sec * sampling_rate)
    segments = []
    
    for start in range(0, len(data), window_size_samples):
        end = start + window_size_samples
        if end <= len(data):
            segments.append(data[start:end])
            
    return segments

def validate_sampling_rate(sfreq, min_freq=50, max_freq=1000):
    """
    Validate if sampling rate is within acceptable range
    """
    if sfreq < min_freq or sfreq > max_freq:
        return False, f"Sampling rate {sfreq}Hz is outside recommended range ({min_freq}-{max_freq}Hz)"
    return True, f"Sampling rate {sfreq}Hz is optimal"
