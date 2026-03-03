import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
try:
    from xgboost import XGBClassifier
except ImportError:
    pass
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import plotly.graph_objects as go

class ForecasterARIMA:
    def __init__(self, order=(5, 1, 0)):
        self.order = order
        self.model = None
        self.model_fit = None

    def fit(self, train_data):
        """ Train ARIMA on historical HR data """
        self.model = ARIMA(train_data, order=self.order)
        self.model_fit = self.model.fit()
        return self

    def predict(self, steps=10):
        """ Predict future HR """
        if self.model_fit:
            forecast = self.model_fit.forecast(steps=steps)
            return forecast
        return np.array([])

    def evaluate(self, test_data):
        predictions = self.predict(steps=len(test_data))
        rmse = np.sqrt(mean_squared_error(test_data, predictions))
        mae = mean_absolute_error(test_data, predictions)
        return rmse, mae, predictions

class ForecasterLSTM:
    def __init__(self, look_back=10):
        self.look_back = look_back
        self.model = Sequential()
        self.model.add(LSTM(50, return_sequences=True, input_shape=(look_back, 1)))
        self.model.add(Dropout(0.2))
        self.model.add(LSTM(50))
        self.model.add(Dropout(0.2))
        self.model.add(Dense(1))
        self.model.compile(loss='mean_squared_error', optimizer='adam')
        self.history = None

    def create_dataset(self, dataset):
        X, Y = [], []
        for i in range(len(dataset) - self.look_back - 1):
            a = dataset[i:(i + self.look_back)]
            X.append(a)
            Y.append(dataset[i + self.look_back])
        return np.array(X), np.array(Y)

    def fit(self, train_data, epochs=20, batch_size=1):
        if len(train_data) <= self.look_back + 1:
            raise ValueError("Not enough data to train LSTM")
            
        X, Y = self.create_dataset(train_data)
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))
        
        # In a real app we would use validation split
        self.history = self.model.fit(X, Y, epochs=epochs, batch_size=batch_size, verbose=0, validation_split=0.1)
        return self

    def predict(self, last_sequence, steps=10):
        future_predictions = []
        current_seq = np.array(last_sequence).reshape(1, self.look_back, 1)

        for _ in range(steps):
            pred = self.model.predict(current_seq, verbose=0)[0][0]
            future_predictions.append(pred)
            # Update sequence
            current_seq = np.append(current_seq[:, 1:, :], [[[pred]]], axis=1)
            
        return future_predictions

    def get_loss_curve(self):
        if self.history:
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=self.history.history['loss'], mode='lines', name='Train Loss'))
            fig.add_trace(go.Scatter(y=self.history.history['val_loss'], mode='lines', name='Val Loss'))
            fig.update_layout(title="LSTM Loss Curve", xaxis_title="Epochs", yaxis_title="Loss (MSE)")
            return fig
        return go.Figure()

class StressSleepClassifier:
    def __init__(self, model_type="rf"):
        self.model_type = model_type
        if model_type == "lr":
            self.model = LogisticRegression(max_iter=1000)
        elif model_type == "xgb":
            try:
                self.model = XGBClassifier(eval_metric='mlogloss')
            except NameError:
                self.model = RandomForestClassifier(n_estimators=100)
        else:
            self.model = RandomForestClassifier(n_estimators=100)

    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X_test):
        return self.model.predict(X_test)

    def predict_proba(self, X_test):
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X_test)
        return None

    def evaluate(self, X_test, y_test):
        preds = self.predict(X_test)
        return {
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds, average='weighted', zero_division=0),
            "recall": recall_score(y_test, preds, average='weighted', zero_division=0),
            "f1": f1_score(y_test, preds, average='weighted', zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, preds)
        }
