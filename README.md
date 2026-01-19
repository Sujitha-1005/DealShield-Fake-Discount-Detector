# DealShield - Fake Discount Detector

**DealShield** is a machine learning-powered web application designed to help users identify genuine vs. fake discounts. By analyzing price history, seller ratings, and other market indicators, DealShield protects unsuspecting shoppers from artificially inflated "sales".

## 🚀 Features

*   **Real-time Prediction**: Instantly predicts if a discount is "Genuine" or "Suspicious" using a trained Random Forest Classifier.
*   **Price History Analysis**: Evaluates 90-day price trends (lowest/highest prices).
*   **Seller Reliability**: Takes seller ratings into account for the authenticity score.
*   **Confidence Score**: Provides an AI confidence percentage for the prediction.
*   **Aesthetic UI**: Modern, glassmorphism-inspired design with a responsive layout.

## 🛠️ Tech Stack

*   **Backend**: Python, Flask
*   **Machine Learning**: Scikit-learn (Random Forest), Pandas, NumPy
*   **Frontend**: HTML5, CSS3 (Custom Glassmorphism), JavaScript
*   **Data Serialization**: Pickle

## 📂 Project Structure

```
Fake Discount Detector/
├── app.py                   # Main Flask application
├── train.py                 # Script to generate dataset and train the model
├── fake_discount_model.pkl  # Pre-trained ML model
├── fake_discount_dataset.csv # Dataset used for training
├── requirements.txt         # Python dependencies
├── templates/               # HTML Templates
│   ├── base.html
│   ├── index.html
│   ├── predict.html
│   └── result.html
└── static/                  # Static assets (CSS/JS)
    ├── css/style.css
    └── js/script.js
```

## ⚙️ Installation & Usage

1.  **Clone or Navigate** to the project directory:
    ```bash
    cd "navigate to Fake Discount Detector"
    ```

2.  **Install Dependencies**:
    Ensure you have Python installed, then run:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the Application**:
    ```bash
    python app.py
    ```

4.  **Open in Browser**:
    Visit `http://127.0.0.1:5000/` to start using DealShield.

5.  **(Optional) Retrain Model**:
    If you want to regenerate the dataset or retrain the model:
    ```bash
    python train.py
    ```

## 📊 Model Details

The application uses a **Random Forest Classifier** trained on synthetic data simulating e-commerce pricing patterns. Key features include:
*   Original vs. Discounted Price
*   Discount Percentage
*   Last 90 Days Price Range
*   Days Since Last Price Change
*   Seller Rating


