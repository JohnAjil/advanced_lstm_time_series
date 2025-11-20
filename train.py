"""Training script with optional Optuna hyperparameter search."""
import argparse
import os
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import optuna
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from data_loader import load_series, create_sequences, scale_series
from models.lstm_model import build_lstm
from config import Config

def evaluate_model(model, X_val, y_val, scaler=None):
    preds = model.predict(X_val).flatten()
    if scaler:
        # inverse scaling if needed (scaler expects 2D)
        preds = scaler.inverse_transform(preds.reshape(-1,1)).flatten()
        y_val = scaler.inverse_transform(y_val.reshape(-1,1)).flatten()
    rmse = mean_squared_error(y_val, preds, squared=False)
    return rmse

def objective(trial, series, config):
    # hyperparameters
    units = trial.suggest_int('units', 16, 256)
    n_layers = trial.suggest_int('n_layers', 1, 3)
    dropout = trial.suggest_float('dropout', 0.0, 0.5)
    bidir = trial.suggest_categorical('bidir', [False, True])
    window = trial.suggest_int('window', 24, 120)
    # prepare data
    s, scaler = scale_series(series)
    X, y = create_sequences(s, window)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, shuffle=False)
    model = build_lstm(input_shape=X_train.shape[1:], units=units, n_layers=n_layers, dropout=dropout, bidirectional=bidir)
    es = EarlyStopping(patience=5, restore_best_weights=True)
    model.fit(X_train, y_train, validation_data=(X_val,y_val), epochs=30, batch_size=64, callbacks=[es], verbose=0)
    rmse = evaluate_model(model, X_val, y_val, scaler=scaler)
    return rmse

def run_optuna(series, config, trials=30):
    study = optuna.create_study(direction='minimize')
    study.optimize(lambda t: objective(t, series, config), n_trials=trials)
    return study

def train_final(series, best_params, config, output_path="models/final.h5"):
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    window = best_params.get('window', config.window)
    s, scaler = scale_series(series)
    X, y = create_sequences(s, window)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, shuffle=False)
    model = build_lstm(input_shape=X_train.shape[1:], units=best_params.get('units',64),
                        n_layers=best_params.get('n_layers',1), dropout=best_params.get('dropout',0.2),
                        bidirectional=best_params.get('bidir', False))
    chk = ModelCheckpoint(output_path, save_best_only=True, monitor='val_loss')
    es = EarlyStopping(patience=8, restore_best_weights=True)
    model.fit(X_train, y_train, validation_data=(X_val,y_val), epochs=config.epochs, batch_size=config.batch_size, callbacks=[chk,es])
    joblib.dump(scaler, output_path + ".scaler.pkl")
    return model

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--optimize", action='store_true')
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--output", default="models/final.h5")
    args = parser.parse_args()
    cfg = Config()
    series = load_series(args.data)
    if args.optimize:
        study = run_optuna(series, cfg, trials=args.trials)
        print('Best params:', study.best_params)
        best = study.best_params
    else:
        # use default quick params
        best = {'units':64, 'n_layers':1, 'dropout':0.2, 'bidir':False, 'window':cfg.window}
    model = train_final(series, best, cfg, output_path=args.output)
    print('Trained and saved model to', args.output)
