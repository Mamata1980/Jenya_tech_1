"""
Model Training Module for LSTM Text Generation
Trains the selected LSTM model architecture on sequence pairs with Early Stopping and Checkpointing.
"""

import os
import tensorflow as tf
from src.preprocess import TextPreprocessor
from src.model import build_stacked_lstm, build_baseline_lstm, build_bidirectional_lstm

def train_model(
    dataset_path: str = 'lstm_text_dataset.txt',
    save_dir: str = 'saved_models',
    architecture: str = 'stacked',
    sequence_length: int = 6,
    epochs: int = 25,
    batch_size: int = 64
):
    os.makedirs(save_dir, exist_ok=True)
    tokenizer_path = os.path.join(save_dir, 'tokenizer.pkl')
    model_path = os.path.join(save_dir, 'best_lstm_model.keras')

    # 1. Preprocessing
    print(">>> 1. Loading and Preprocessing Dataset...")
    preprocessor = TextPreprocessor(sequence_length=sequence_length)
    X, y = preprocessor.fit_and_transform(dataset_path)
    X_train, y_train, X_val, y_val = preprocessor.split_data(X, y, val_ratio=0.2)
    preprocessor.save_tokenizer(tokenizer_path)

    # 2. Build Model
    print(f"\n>>> 2. Building {architecture.upper()} LSTM Model Architecture...")
    vocab_size = preprocessor.vocab_size

    if architecture == 'baseline':
        model = build_baseline_lstm(vocab_size=vocab_size, embedding_dim=128, lstm_units=128)
    elif architecture == 'bidirectional':
        model = build_bidirectional_lstm(vocab_size=vocab_size, embedding_dim=128, lstm_units=128)
    else:  # 'stacked' default
        model = build_stacked_lstm(vocab_size=vocab_size, embedding_dim=128, lstm_units_1=128, lstm_units_2=64)

    model.summary()

    # 3. Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
    ]

    # 4. Training
    print(f"\n>>> 3. Training {architecture} LSTM model for up to {epochs} epochs...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )

    print(f"\n>>> Training Complete! Best model saved to {model_path}")
    return model, history, preprocessor

if __name__ == '__main__':
    train_model(epochs=20)
