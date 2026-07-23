"""
Model Architecture Module for LSTM Text Generation
Defines Baseline Single-Layer, Stacked 2-Layer, and Bidirectional LSTM models using TensorFlow/Keras.
"""

import tensorflow as tf
from tensorflow.keras import layers, models

def build_baseline_lstm(vocab_size: int, embedding_dim: int = 128, lstm_units: int = 128, dropout_rate: float = 0.2) -> tf.keras.Model:
    """
    Build Baseline Single-Layer LSTM Model.
    """
    model = models.Sequential([
        layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim, name="embedding"),
        layers.LSTM(units=lstm_units, return_sequences=False, name="lstm_layer_1"),
        layers.Dropout(rate=dropout_rate, name="dropout_1"),
        layers.Dense(units=vocab_size, activation="softmax", name="output_dense")
    ], name="Baseline_LSTM")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.003),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def build_stacked_lstm(vocab_size: int, embedding_dim: int = 128, lstm_units_1: int = 128, lstm_units_2: int = 64, dropout_rate: float = 0.2) -> tf.keras.Model:
    """
    Build Stacked 2-Layer LSTM Model.
    """
    model = models.Sequential([
        layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim, name="embedding"),
        layers.LSTM(units=lstm_units_1, return_sequences=True, name="lstm_layer_1"),
        layers.Dropout(rate=dropout_rate, name="dropout_1"),
        layers.LSTM(units=lstm_units_2, return_sequences=False, name="lstm_layer_2"),
        layers.Dropout(rate=dropout_rate, name="dropout_2"),
        layers.Dense(units=vocab_size, activation="softmax", name="output_dense")
    ], name="Stacked_LSTM")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.003),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def build_bidirectional_lstm(vocab_size: int, embedding_dim: int = 128, lstm_units: int = 128, dropout_rate: float = 0.2) -> tf.keras.Model:
    """
    Build Bidirectional LSTM Model.
    """
    model = models.Sequential([
        layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim, name="embedding"),
        layers.Bidirectional(layers.LSTM(units=lstm_units, return_sequences=False), name="bidi_lstm"),
        layers.Dropout(rate=dropout_rate, name="dropout_1"),
        layers.Dense(units=vocab_size, activation="softmax", name="output_dense")
    ], name="Bidirectional_LSTM")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.003),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

if __name__ == '__main__':
    dummy_vocab = 200
    m1 = build_baseline_lstm(dummy_vocab)
    m1.summary()
