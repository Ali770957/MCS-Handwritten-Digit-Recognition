from flask import Flask, render_template, request, jsonify, redirect, url_for
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os
from datetime import datetime
import sqlite3

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('models', exist_ok=True)

# Load model
model = tf.keras.models.load_model('models/digit_model.h5')

# Database setup
def init_db():
    conn = sqlite3.connect('instance/history.db')
    conn.execute('''CREATE TABLE IF NOT EXISTS predictions
                 (id INTEGER PRIMARY KEY, digit INTEGER, confidence REAL, timestamp TEXT, filename TEXT)''')
    conn.close()

init_db()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    # Process image
    img = Image.open(file).convert('L')
    img = img.resize((28, 28))
    img_array = np.array(img).reshape(1, 28, 28, 1).astype('float32') / 255.0

    # Predict
    prediction = model.predict(img_array)
    digit = int(np.argmax(prediction))
    confidence = float(np.max(prediction) * 100)

    # Save to history
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    filename = f"{timestamp.replace(' ', '_')}.png"
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    img.save(file_path)

    conn = sqlite3.connect('instance/history.db')
    conn.execute("INSERT INTO predictions (digit, confidence, timestamp, filename) VALUES (?, ?, ?, ?)",
                 (digit, confidence, timestamp, filename))
    conn.commit()
    conn.close()

    return jsonify({
        'digit': digit,
        'confidence': round(confidence, 2),
        'timestamp': timestamp
    })

@app.route('/history')
def history():
    conn = sqlite3.connect('instance/history.db')
    predictions = conn.execute("SELECT * FROM predictions ORDER BY id DESC").fetchall()
    conn.close()
    return render_template('history.html', predictions=predictions)

if __name__ == '__main__':
    app.run(debug=True)