"""
Flask Web Application for LSTM Generative AI Text Generator.
Provides interactive UI and REST API for real-time text generation.
"""

import os
import time
from flask import Flask, render_template, request, jsonify
from src.generate import TextGenerator

app = Flask(__name__)

# Initialize Generator
generator = None

def get_generator():
    global generator
    if generator is None:
        model_path = os.path.join('saved_models', 'best_lstm_model.keras')
        tokenizer_path = os.path.join('saved_models', 'tokenizer.pkl')
        generator = TextGenerator(model_path=model_path, tokenizer_path=tokenizer_path)
    return generator

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/generate', methods=['POST'])
def api_generate():
    try:
        gen = get_generator()
        data = request.json or {}

        seed_text = data.get('seed', 'machine learning models').strip()
        num_words = int(data.get('num_words', 30))
        temperature = float(data.get('temperature', 0.7))
        top_k = int(data.get('top_k', 5))

        # Enforce bounds
        num_words = max(5, min(100, num_words))
        temperature = max(0.1, min(2.0, temperature))
        top_k = max(1, min(20, top_k))

        start_time = time.time()
        output_text = gen.generate(seed_text=seed_text, num_words=num_words, temperature=temperature, top_k=top_k)
        elapsed_time = round((time.time() - start_time) * 1000, 2)  # in ms

        return jsonify({
            'status': 'success',
            'seed': seed_text,
            'generated_text': output_text,
            'num_words': num_words,
            'temperature': temperature,
            'top_k': top_k,
            'latency_ms': elapsed_time,
            'vocab_size': gen.preprocessor.vocab_size
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/api/stats', methods=['GET'])
def api_stats():
    try:
        gen = get_generator()
        return jsonify({
            'status': 'success',
            'vocab_size': gen.preprocessor.vocab_size,
            'sequence_length': gen.sequence_length,
            'total_tokens': gen.preprocessor.total_tokens,
            'architecture': 'Stacked 2-Layer LSTM (128 -> 64 units)'
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

if __name__ == '__main__':
    # Serve on port 5000
    print("Starting LSTM Text Generation Web Server on http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=False)
