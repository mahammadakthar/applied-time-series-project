# AI-Based HRV Monitoring System for Stress & Sleep Detection 🫀

This repository contains the end-to-end Machine Learning web application designed to analyze ECG/PPG time-series data for Heart Rate Variability (HRV) metrics, short-term forecasting, and Stress/Sleep Stage classification.

## ✨ Features
- **Data Ingestion:** Upload CSV or EDF datasets seamlessly.
- **Signal Processing Pipeline:** Automated noise removal, bandpass filtering, and R-Peak detection using NeuroKit2.
- **HRV Extraction:** Computation of robust time-domain, frequency-domain, and non-linear biomarkers.
- **Time-Series Analytics:** Moving averages, autocorrelation for sleep periodicity, and seasonal decompositions. 
- **AI Modeling Module:** 
  - **Regression:** Short-term HR forecasting (using ARIMA & Deep Learning LSTMs).
  - **Classification:** Predicting stress levels / sleep stages using scikit-learn tree ensembles (Random Forest, Logistic Regression, XGBoost).
- **Interactive UI Dashboard:** Built flawlessly on Streamlit with premium UI aesthetics.

## ⚙️ Architecture

```
├─ app.py                   # Main Streamlit Dashboard UI
├─ requirements.txt         # Project Dependencies
├─ utils/                   # System Backend Core Modules
│  ├─ data_ingestion.py     # File Upload, Validation & Segmentation
│  ├─ preprocessing.py      # Noise Cleaning & Signal extraction
│  ├─ feature_extraction.py # HRV Biomarker Mathematics
│  ├─ time_series.py        # Analytics & Plotly Visualization
│  ├─ models.py             # Time-Series Forecasting & ML Classifiers
```

## 🚀 Quickstart

1. Ensure you have Python 3.8+ installed.
2. Clone this repository or open the project folder.
3. Install the specific dependencies:

```bash
# Optional: Setup a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

4. Run the powerful Streamlit App:

```bash
streamlit run app.py
```

## 📝 Usage Guide
1. Prepare your raw ECG dataset in `.csv` or `.edf` formatting. 
2. Open the UI, open the left sidebar configurations.
3. Select your exact Sample Rate (Hz), set Window Time size for segments.
4. Upload your dataset. The system will inherently build the pipeline and render insights!
5. View real-time predictions and models converging on the data at the bottom of the page.
6. Export the computed metrics directly using the "Download" button at the bottom.

## 🔎 AI Dependencies Used:
- **Neurokit2:** Core physiologic signal processing.
- **TensorFlow Keras:** Recurrent Neural Nets (LSTM) for HR sequence predicting.
- **Statsmodels:** ARIMA formulation and Time-series Seasonal Decompositions.
- **Scikit-Learn / XGBoost:** Classification baselines for psychological state detection.
- **Plotly & Streamlit:** Premium full-stack visualization.
