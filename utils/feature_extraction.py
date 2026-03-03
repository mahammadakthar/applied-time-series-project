import neurokit2 as nk
import pandas as pd
import numpy as np
import scipy.stats as stats

def extract_time_domain(rr_intervals):
    """
    Time Domain Features: RMSSD, SDNN, NN50, Mean HR, pNN50
    """
    try:
        if len(rr_intervals) < 2:
            return pd.DataFrame()
            
        hrv_time = nk.hrv_time(rr_intervals, sampling_rate=1000, show=False)
        return hrv_time[['HRV_RMSSD', 'HRV_SDNN', 'HRV_NN50', 'HRV_pNN50', 'HRV_MeanNN']]
    except Exception as e:
        return pd.DataFrame()

def extract_frequency_domain(rr_intervals):
    """
    Frequency Domain Features: LF, HF, LF/HF ratio
    """
    try:
        if len(rr_intervals) < 20: # Needs enough samples for freq domain
            return pd.DataFrame()
            
        hrv_freq = nk.hrv_frequency(rr_intervals, sampling_rate=1000, show=False)
        return hrv_freq[['HRV_LF', 'HRV_HF', 'HRV_LFHF']]
    except Exception as e:
        return pd.DataFrame()
        
def extract_nonlinear(rr_intervals):
    """
    Optional Advanced Features: Sample entropy, Spectral entropy bounds
    using neurokit2
    """
    try:
        if len(rr_intervals) < 50:
            return pd.DataFrame()
        hrv_non = nk.hrv_nonlinear(rr_intervals, show=False)
        return hrv_non[['HRV_SampEn']]
    except:
        return pd.DataFrame()

def extract_all_features(rr_intervals):
    """
    Combine all domains into single dataframe
    """
    df_time = extract_time_domain(rr_intervals)
    df_freq = extract_frequency_domain(rr_intervals)
    df_non = extract_nonlinear(rr_intervals)
    
    # Concatenate all features
    features = pd.concat([df_time, df_freq, df_non], axis=1)
    
    # Calculate Mean HR directly
    if len(rr_intervals) > 0:
        mean_hr = 60000 / np.mean(rr_intervals)
        features['Mean_HR'] = mean_hr
    else:
        features['Mean_HR'] = 0
        
    return features

def batch_extract(segments_rr):
    """
    Extract features for all segments
    """
    all_features = []
    
    for i, rr in enumerate(segments_rr):
        feat = extract_all_features(rr)
        feat['segment_id'] = i
        all_features.append(feat)
        
    if all_features:
        final_df = pd.concat(all_features, ignore_index=True)
        return final_df
    return pd.DataFrame()
