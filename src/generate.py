"""
Text Generation Module for LSTM Generative AI
Generates new coherent text using trained LSTM models with Temperature Scaling and Top-K Sampling.
"""

import os
import re
import numpy as np
import tensorflow as tf
from src.preprocess import TextPreprocessor

class TextGenerator:
    def __init__(self, model_path: str = 'saved_models/best_lstm_model.keras', tokenizer_path: str = 'saved_models/tokenizer.pkl'):
        """
        Initialize generator by loading trained model and tokenizer.
        """
        if not os.path.exists(model_path) or not os.path.exists(tokenizer_path):
            raise FileNotFoundError("Trained model or tokenizer file not found. Run training script first.")

        self.model = tf.keras.models.load_model(model_path)
        self.preprocessor = TextPreprocessor.load_tokenizer(tokenizer_path)
        self.sequence_length = self.preprocessor.sequence_length
        self.word2idx = self.preprocessor.word2idx
        self.idx2word = self.preprocessor.idx2word

    def sample_next_token(self, logits: np.ndarray, temperature: float = 1.0, top_k: int = 5) -> int:
        """
        Sample the next token index given output probabilities/logits using temperature scaling and top-k filtering.
        """
        if temperature <= 0.01:
            # Deterministic greedy selection
            return int(np.argmax(logits))

        # Convert softmax probabilities back to log probabilities if needed
        logits = np.log(np.maximum(logits, 1e-10))
        scaled_logits = logits / temperature

        # Top-K filtering
        if top_k > 0 and top_k < len(scaled_logits):
            top_k_indices = np.argsort(scaled_logits)[-top_k:]
            mask = np.full_like(scaled_logits, -np.inf)
            mask[top_k_indices] = scaled_logits[top_k_indices]
            scaled_logits = mask

        exp_logits = np.exp(scaled_logits - np.max(scaled_logits))
        probs = exp_logits / np.sum(exp_logits)

        # Sample next index from probability distribution
        next_idx = np.random.choice(len(probs), p=probs)
        return int(next_idx)

    def generate(self, seed_text: str, num_words: int = 30, temperature: float = 0.7, top_k: int = 5) -> str:
        """
        Generate a text sequence iteratively starting from a seed prompt.
        """
        # Clean seed text
        cleaned_seed = self.preprocessor.clean_text(seed_text)
        seed_words = cleaned_seed.split()

        if not seed_words:
            seed_words = ["machine", "learning"]

        generated_tokens = list(seed_words)

        for _ in range(num_words):
            # Encode current sequence tokens
            current_seq = [self.word2idx.get(w, 0) for w in generated_tokens[-self.sequence_length:]]

            # Pad sequence if shorter than model sequence length
            if len(current_seq) < self.sequence_length:
                current_seq = [0] * (self.sequence_length - len(current_seq)) + current_seq

            input_arr = np.array([current_seq])
            predictions = self.model.predict(input_arr, verbose=0)[0]

            next_token_idx = self.sample_next_token(predictions, temperature=temperature, top_k=top_k)
            next_word = self.idx2word.get(next_token_idx, '<unk>')

            if next_word == '<unk>' or not next_word:
                # Fallback to most frequent index if unk
                top_indices = np.argsort(predictions)[::-1]
                for idx in top_indices:
                    if idx in self.idx2word and self.idx2word[idx] != '<unk>':
                        next_word = self.idx2word[idx]
                        break

            generated_tokens.append(next_word)

        # Capitalize initial letter and form readable sentence
        generated_sentence = " ".join(generated_tokens)
        return generated_sentence[0].upper() + generated_sentence[1:] + "."


if __name__ == '__main__':
    generator = TextGenerator()
    seed = "machine learning models"
    result = generator.generate(seed_text=seed, num_words=25, temperature=0.7)
    print(f"Seed: '{seed}'")
    print(f"Generated Output:\n{result}")
