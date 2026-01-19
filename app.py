from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import pickle
import os

app = Flask(__name__)

# File paths
MODEL_PATH = 'fake_discount_model.pkl'
DATASET_PATH = 'fake_discount_dataset.csv'

# Load Model
model = None
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
else:
    print("Warning: Model file not found. Please ensure 'fake_discount_model.pkl' exists.")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict_page')
def predict_page():
    return render_template('predict.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return render_template('result.html', error="Model not loaded."), 500

    try:
        # Extract form data
        original_price = float(request.form['original_price'])
        discounted_price = float(request.form['discounted_price'])
        lowest_price_90d = float(request.form['lowest_price_90d'])
        highest_price_90d = float(request.form['highest_price_90d'])
        days_since_change = float(request.form['days_since_change'])
        avg_selling_price = float(request.form['avg_selling_price'])
        seller_rating = float(request.form['seller_rating'])

        # Calculate derived features
        discount_percentage = ((original_price - discounted_price) / original_price) * 100

        # Create input dataframe matching the training data structure
        # Note: The column names must match what the model was trained on
        # Based on user's code: 
        # ['original_price', 'discounted_price', 'discount_percentage', 
        #  'lowest_price_last_90days', 'highest_price_last_90days', 
        #  'days_since_price_change', 'average_selling_price', 'seller_rating']
        
        input_data = pd.DataFrame({
            'original_price': [original_price],
            'discounted_price': [discounted_price],
            'discount_percentage': [discount_percentage],
            'lowest_price_last_90days': [lowest_price_90d],
            'highest_price_last_90days': [highest_price_90d],
            'days_since_price_change': [days_since_change],
            'average_selling_price': [avg_selling_price],
            'seller_rating': [seller_rating]
        })

        # Predict
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0]
        
        # Result details
        is_fake = prediction == 1
        confidence = probability[1] if is_fake else probability[0]
        confidence_percent = round(confidence * 100, 2)
        
        result_data = {
            'is_fake': is_fake,
            'confidence': confidence_percent,
            'discount_percentage': round(discount_percentage, 2),
            'original_price': original_price,
            'discounted_price': discounted_price
        }

        return render_template('result.html', result=result_data)

    except Exception as e:
        return render_template('result.html', error=str(e)), 400

#if __name__ == '__main__':
    app.run(debug=True)
if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=False)