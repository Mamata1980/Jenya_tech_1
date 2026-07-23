"""
Data Preprocessing Module for LSTM Text Generation
Handles dataset loading, text cleaning, tokenization, sequence pair creation,
and train/validation splitting.
"""

import re
import pickle
import numpy as np
import tensorflow as tf
from typing import Tuple, Dict, List

class TextPreprocessor:
    def __init__(self, sequence_length: int = 6):
        """
        Initialize TextPreprocessor.
        :param sequence_length: Number of input tokens per sequence.
        """
        self.sequence_length = sequence_length
        self.tokenizer = tf.keras.preprocessing.text.Tokenizer(filters='', lower=True)
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}
        self.vocab_size: int = 0
        self.total_tokens: int = 0

    def clean_text(self, text: str) -> str:
        """
        Convert text to lowercase and remove punctuation except sentence structures.
        """
        text = text.lower()
        # Remove sample identifiers like "sample 123:" if present
        text = re.sub(r'sample\s+\d+:\s*', '', text)
        # Remove special characters / punctuation, keep standard words
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        # Replace multiple spaces with a single space
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def fit_and_transform(self, file_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load dataset, preprocess, build vocabulary, and generate input-output pairs.
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            raw_text = f.read()

        cleaned_text = self.clean_text(raw_text)
        tokens = cleaned_text.split()
        self.total_tokens = len(tokens)

        # Fit tokenizer
        self.tokenizer.fit_on_texts([cleaned_text])
        self.word2idx = self.tokenizer.word_index
        # 1-indexed to match tokenizer
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}
        # Add 1 for 0 padding / index offset
        self.vocab_size = len(self.word2idx) + 1

        # Convert token list to sequence of integer indices
        integer_sequence = self.tokenizer.texts_to_sequences([cleaned_text])[0]

        # Create input-output sequence pairs
        X_sequences = []
        y_targets = []

        for i in range(len(integer_sequence) - self.sequence_length):
            seq_in = integer_sequence[i : i + self.sequence_length]
            target_out = integer_sequence[i + self.sequence_length]
            X_sequences.append(seq_in)
            y_targets.append(target_out)

        X = np.array(X_sequences)
        y = np.array(y_targets)

        print(f"Dataset Loaded Successfully!")
        print(f"Total Words/Tokens: {self.total_tokens}")
        print(f"Vocabulary Size: {self.vocab_size}")
        print(f"Sequence Length: {self.sequence_length}")
        print(f"Total Input-Output Pairs: {len(X)}")

        return X, y

    def split_data(self, X: np.ndarray, y: np.ndarray, val_ratio: float = 0.2, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split sequence data into training and validation sets.
        """
        np.random.seed(seed)
        indices = np.arange(len(X))
        np.random.shuffle(indices)

        val_size = int(len(X) * val_ratio)
        val_idx = indices[:val_size]
        train_idx = indices[val_size:]

        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        print(f"Training Samples: {len(X_train)} | Validation Samples: {len(X_val)}")
        return X_train, y_train, X_val, y_val

    def save_tokenizer(self, save_path: str):
        """Save tokenizer and vocabulary mappings."""
        payload = {
            'tokenizer': self.tokenizer,
            'word2idx': self.word2idx,
            'idx2word': self.idx2word,
            'vocab_size': self.vocab_size,
            'sequence_length': self.sequence_length
        }
        with open(save_path, 'wb') as f:
            pickle.dump(payload, f)
        print(f"Tokenizer saved to {save_path}")

    @classmethod
    def load_tokenizer(cls, save_path: str):
        """Load tokenizer from saved pickle payload."""
        with open(save_path, 'rb') as f:
            payload = pickle.load(f)
        preprocessor = cls(sequence_length=payload['sequence_length'])
        preprocessor.tokenizer = payload['tokenizer']
        preprocessor.word2idx = payload['word2idx']
        preprocessor.idx2word = payload['idx2word']
        preprocessor.vocab_size = payload['vocab_size']
        return preprocessor


if __name__ == '__main__':
    preprocessor = TextPreprocessor(sequence_length=6)
    X, y = preprocessor.fit_and_transform('lstm_text_dataset.txt')
    X_train, y_train, X_val, y_val = preprocessor.split_data(X, y)
