import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report)
import matplotlib.pyplot as plt
import seaborn as sns

# Set random seed for reproducibility
np.random.seed(42)

# File paths
DATASET_PATH = 'fake_discount_dataset.csv'
MODEL_PATH = 'fake_discount_model.pkl'

# ==================== DATASET GENERATION ====================
def generate_fake_discount_dataset(n):
    """Generate synthetic dataset for fake discount detection"""
    
    data = []
    
    for i in range(n):
        # Determine if this is a fake discount (40% fake, 60% genuine)
        is_fake = np.random.choice([0, 1], p=[0.6, 0.4])
        
        if is_fake:
            # Fake discount patterns - but with more variance and overlap
            base_price = np.random.uniform(500, 5000)
            
            # Original price is artificially inflated (but with overlap)
            inflation_factor = np.random.uniform(1.3, 2.5)
            original_price = base_price * inflation_factor
            discounted_price = base_price * np.random.uniform(0.90, 1.20)
            
            # Fake discounts have suspicious patterns (but not always)
            days_since_price_change = np.random.uniform(1, 30)  # Some variation
            seller_rating = np.random.uniform(2.0, 4.2)  # Overlap with genuine
            
        else:
            # Genuine discount patterns - also with variance
            base_price = np.random.uniform(500, 5000)
            original_price = base_price * np.random.uniform(0.95, 1.05)  # Small variance
            
            # Real discount (5-60%) - wider range
            discount_rate = np.random.uniform(0.05, 0.60)
            discounted_price = base_price * (1 - discount_rate)
            
            # Genuine patterns (with some overlap)
            days_since_price_change = np.random.uniform(1, 120)
            seller_rating = np.random.uniform(3.5, 5.0)  # Some overlap with fake
        
        # Calculate derived features
        discount_percentage = ((original_price - discounted_price) / original_price) * 100
        
        # Price history features with realistic variance
        price_variance = np.random.uniform(0.05, 0.15)
        average_selling_price = discounted_price * np.random.uniform(0.90, 1.10)
        lowest_price_last_90days = discounted_price * np.random.uniform(0.80, 1.00)
        highest_price_last_90days = original_price * np.random.uniform(0.90, 1.10)
        
        # Add some noise to make it more realistic
        if np.random.random() < 0.1:  # 10% noise
            seller_rating = np.random.uniform(2.5, 4.5)
            days_since_price_change = np.random.uniform(1, 90)
        
        data.append({
            'product_id': f'PROD_{i:04d}',
            'original_price': round(original_price, 2),
            'discounted_price': round(discounted_price, 2),
            'discount_percentage': round(discount_percentage, 2),
            'lowest_price_last_90days': round(lowest_price_last_90days, 2),
            'highest_price_last_90days': round(highest_price_last_90days, 2),
            'days_since_price_change': round(days_since_price_change, 2),
            'average_selling_price': round(average_selling_price, 2),
            'seller_rating': round(seller_rating, 2),
            'is_fake_discount': is_fake
        })
    
    return pd.DataFrame(data)


# ==================== LOAD OR GENERATE DATASET ====================
if os.path.exists(DATASET_PATH):
    print(f"📂 Loading existing dataset from '{DATASET_PATH}'...")
    df = pd.read_csv(DATASET_PATH)
    
    # Check if dataset has seller_rating column
    if 'seller_rating' not in df.columns:
        print("⚠️  Dataset missing 'seller_rating' column. Regenerating dataset...")
        df = generate_fake_discount_dataset(1000)
        df.to_csv(DATASET_PATH, index=False)
        print(f"✓ Dataset regenerated and saved to '{DATASET_PATH}'")
else:
    print("📊 Generating new dataset (1000 rows)...")
    df = generate_fake_discount_dataset(1000)
    df.to_csv(DATASET_PATH, index=False)
    print(f"✓ Dataset saved to '{DATASET_PATH}'")

print(f"\nShape: {df.shape}")
print(f"Fake Discounts: {df['is_fake_discount'].sum()} ({df['is_fake_discount'].sum()/len(df)*100:.1f}%)")
print(f"Genuine Discounts: {(1-df['is_fake_discount']).sum()} ({(1-df['is_fake_discount']).sum()/len(df)*100:.1f}%)")


# ==================== PREPARE DATA ====================
# Separate features and target
X = df.drop(['product_id', 'is_fake_discount'], axis=1)
y = df['is_fake_discount']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")


# ==================== TRAIN OR LOAD MODEL ====================
# Check if model exists and has correct features
model_needs_retraining = False

if os.path.exists(MODEL_PATH):
    print(f"\n🤖 Loading existing model from '{MODEL_PATH}'...")
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    
    # Check if model has correct number of features
    expected_features = X_train.shape[1]
    if hasattr(model, 'n_features_in_'):
        if model.n_features_in_ != expected_features:
            print(f"⚠️  Model feature mismatch!")
            print(f"   Model trained with {model.n_features_in_} features")
            print(f"   Current data has {expected_features} features")
            print("🔄 Retraining model with updated features...")
            model_needs_retraining = True
        else:
            print("✓ Model loaded successfully")
    else:
        # Old model without feature tracking - retrain to be safe
        print("⚠️  Old model format detected. Retraining with current data...")
        model_needs_retraining = True

if not os.path.exists(MODEL_PATH) or model_needs_retraining:
    if not model_needs_retraining:
        print("\n🔧 Training new Random Forest model...")
    
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,  # Reduced from 10 to prevent overfitting
        min_samples_split=10,  # Increased from 5
        min_samples_leaf=5,  # Increased from 2
        max_features='sqrt',  # Use sqrt of features instead of all
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    # Save the model
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    print(f"✓ Model trained and saved to '{MODEL_PATH}'")


# ==================== PREDICTIONS ====================
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)


# ==================== METRICS DISPLAY ====================
print("\n" + "="*60)
print("📊 MODEL PERFORMANCE METRICS")
print("="*60)

print("\n--- TRAINING SET ---")
print(f"Accuracy:  {accuracy_score(y_train, y_train_pred):.4f}")
print(f"Precision: {precision_score(y_train, y_train_pred):.4f}")
print(f"Recall:    {recall_score(y_train, y_train_pred):.4f}")
print(f"F1-Score:  {f1_score(y_train, y_train_pred):.4f}")

print("\n--- TEST SET ---")
print(f"Accuracy:  {accuracy_score(y_test, y_test_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_test_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_test_pred):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_test_pred):.4f}")

print("\n--- CLASSIFICATION REPORT (Test Set) ---")
print(classification_report(y_test, y_test_pred, 
                          target_names=['Genuine', 'Fake']))


# ==================== CONFUSION MATRIX ====================
cm = confusion_matrix(y_test, y_test_pred)
print("\n--- CONFUSION MATRIX (Test Set) ---")
print(cm)
print(f"\nTrue Negatives:  {cm[0][0]} (Correctly identified genuine)")
print(f"False Positives: {cm[0][1]} (Genuine marked as fake)")
print(f"False Negatives: {cm[1][0]} (Fake marked as genuine)")
print(f"True Positives:  {cm[1][1]} (Correctly identified fake)")


# ==================== FEATURE IMPORTANCE ====================
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n--- FEATURE IMPORTANCE ---")
print(feature_importance.to_string(index=False))


# ==================== VISUALIZATION ====================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Confusion Matrix Heatmap
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Genuine', 'Fake'],
            yticklabels=['Genuine', 'Fake'],
            ax=axes[0])
axes[0].set_title('Confusion Matrix (Test Set)')
axes[0].set_ylabel('Actual')
axes[0].set_xlabel('Predicted')

# Feature Importance
axes[1].barh(feature_importance['Feature'], feature_importance['Importance'])
axes[1].set_xlabel('Importance')
axes[1].set_title('Feature Importance')
axes[1].invert_yaxis()

plt.tight_layout()
plt.savefig('model_metrics.png', dpi=300, bbox_inches='tight')
print("\n✓ Visualizations saved to 'model_metrics.png'")
plt.show()

print("\n" + "="*60)
print("✅ PIPELINE COMPLETE")
print("="*60)


# ==================== USER INPUT FOR PREDICTION ====================
def predict_discount(model, feature_names):
    """Interactive function to predict if a discount is fake"""
    
    print("\n" + "="*60)
    print("🔍 FAKE DISCOUNT CHECKER")
    print("="*60)
    print("\nEnter product details to check if the discount is genuine or fake:\n")
    
    try:
        # Get user inputs with better error handling
        original_price = float(input("Original Price (₹): ").strip())
        discounted_price = float(input("Discounted Price (₹): ").strip())
        lowest_price_90d = float(input("Lowest Price in Last 90 Days (₹): ").strip())
        highest_price_90d = float(input("Highest Price in Last 90 Days (₹): ").strip())
        days_since_change = float(input("Days Since Price Change: ").strip())
        avg_selling_price = float(input("Average Selling Price (₹): ").strip())
        seller_rating_input = input("Seller Rating (1.0 - 5.0): ").strip()
        seller_rating = float(seller_rating_input)
        
        # Validate seller rating
        if seller_rating < 1.0 or seller_rating > 5.0:
            print("\n⚠️  Warning: Seller rating should be between 1.0 and 5.0")
            seller_rating = max(1.0, min(5.0, seller_rating))
        
        # Calculate discount percentage
        discount_percentage = ((original_price - discounted_price) / original_price) * 100
        
        # Create input dataframe
        user_input = pd.DataFrame({
            'original_price': [original_price],
            'discounted_price': [discounted_price],
            'discount_percentage': [discount_percentage],
            'lowest_price_last_90days': [lowest_price_90d],
            'highest_price_last_90days': [highest_price_90d],
            'days_since_price_change': [days_since_change],
            'average_selling_price': [avg_selling_price],
            'seller_rating': [seller_rating]
        })
        
        # Make prediction
        prediction = model.predict(user_input)[0]
        probability = model.predict_proba(user_input)[0]
        
        # Display results
        print("\n" + "-"*60)
        print("📋 ANALYSIS RESULTS")
        print("-"*60)
        print(f"\nDiscount Percentage: {discount_percentage:.2f}%")
        print(f"\nPrediction: {'🚨 FAKE DISCOUNT' if prediction == 1 else '✅ GENUINE DISCOUNT'}")
        print(f"\nConfidence:")
        print(f"  - Genuine: {probability[0]*100:.2f}%")
        print(f"  - Fake:    {probability[1]*100:.2f}%")
        
        # Additional insights
        print(f"\n💡 Insights:")
        if prediction == 1:
            print("  ⚠️  This discount appears suspicious!")
            print("  ⚠️  The original price may have been artificially inflated.")
            print("  ⚠️  Consider checking price history before purchasing.")
        else:
            print("  ✓ This discount appears legitimate.")
            print("  ✓ The pricing pattern looks genuine.")
        
        print("-"*60)
        
    except ValueError as ve:
        print(f"\n❌ Invalid input! Please enter numeric values only.")
        print(f"Error details: {str(ve)}")
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


# ==================== INTERACTIVE LOOP ====================
print("\n" + "="*60)
print("🎯 READY FOR PREDICTIONS")
print("="*60)

while True:
    print("\n\nOptions:")
    print("1. Check a discount")
    print("2. Exit")
    
    choice = input("\nEnter your choice (1 or 2): ").strip()
    
    if choice == '1':
        predict_discount(model, X.columns)
    elif choice == '2':
        print("\n👋 Thank you for using Fake Discount Detector!")
        break
    else:
        print("\n❌ Invalid choice! Please enter 1 or 2.")