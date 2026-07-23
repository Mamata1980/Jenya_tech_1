"""
Experimentation Module for Model Architectures & Sequence Lengths
Runs comparative benchmarks on Baseline LSTM, Stacked LSTM, and Bidirectional LSTM architectures,
evaluating loss, validation accuracy, perplexity, and generation quality.
"""

import os
import time
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from src.preprocess import TextPreprocessor
from src.model import build_baseline_lstm, build_stacked_lstm, build_bidirectional_lstm

def run_experiments(dataset_path: str = 'lstm_text_dataset.txt', epochs: int = 15):
    print("==========================================================")
    print("   RUNNING LSTM ARCHITECTURE & HYPERPARAMETER EXPERIMENTS ")
    print("==========================================================")

    experiments = [
        {"name": "Baseline Single-Layer LSTM (Seq Len=6)", "arch": "baseline", "seq_len": 6},
        {"name": "Stacked 2-Layer LSTM (Seq Len=6)", "arch": "stacked", "seq_len": 6},
        {"name": "Bidirectional LSTM (Seq Len=6)", "arch": "bidirectional", "seq_len": 6},
        {"name": "Stacked 2-Layer LSTM (Seq Len=10)", "arch": "stacked", "seq_len": 10},
    ]

    results = []

    for exp in experiments:
        print(f"\n---> Experiment: {exp['name']}")
        preprocessor = TextPreprocessor(sequence_length=exp['seq_len'])
        X, y = preprocessor.fit_and_transform(dataset_path)
        X_train, y_train, X_val, y_val = preprocessor.split_data(X, y, val_ratio=0.2)

        vocab_size = preprocessor.vocab_size

        if exp['arch'] == 'baseline':
            model = build_baseline_lstm(vocab_size=vocab_size, embedding_dim=128, lstm_units=128)
        elif exp['arch'] == 'bidirectional':
            model = build_bidirectional_lstm(vocab_size=vocab_size, embedding_dim=128, lstm_units=128)
        else:
            model = build_stacked_lstm(vocab_size=vocab_size, embedding_dim=128, lstm_units_1=128, lstm_units_2=64)

        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True, verbose=0)
        ]

        start_time = time.time()
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=64,
            callbacks=callbacks,
            verbose=0
        )
        elapsed_time = time.time() - start_time

        train_loss = history.history['loss'][-1]
        val_loss = history.history['val_loss'][-1]
        train_acc = history.history['accuracy'][-1]
        val_acc = history.history['val_accuracy'][-1]
        perplexity = np.exp(val_loss)

        exp_metrics = {
            "name": exp['name'],
            "train_loss": round(float(train_loss), 4),
            "val_loss": round(float(val_loss), 4),
            "train_acc": round(float(train_acc), 4),
            "val_acc": round(float(val_acc), 4),
            "perplexity": round(float(perplexity), 4),
            "training_time": round(elapsed_time, 2),
            "epochs_run": len(history.history['loss'])
        }
        results.append(exp_metrics)

        print(f"    Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"    Train Acc:  {train_acc:.4f} | Val Acc:  {val_acc:.4f}")
        print(f"    Perplexity: {perplexity:.4f} | Time: {elapsed_time:.2f}s ({len(history.history['loss'])} epochs)")

    print("\n==========================================================")
    print("                EXPERIMENT COMPARISON REPORT              ")
    print("==========================================================")
    print(f"{'Experiment Name':<40} | {'Val Loss':<8} | {'Val Acc':<8} | {'Perplexity':<10} | {'Time (s)':<8}")
    print("-" * 85)
    for r in results:
        print(f"{r['name']:<40} | {r['val_loss']:<8.4f} | {r['val_acc']:<8.4f} | {r['perplexity']:<10.4f} | {r['training_time']:<8.2f}")

    return results

if __name__ == '__main__':
    run_experiments(epochs=12)
