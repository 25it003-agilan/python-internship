# ==========================================
# IMPORTS
# ==========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# Scikit-learn imports
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Ignore minor warnings for cleaner output
warnings.filterwarnings('ignore')

# Set visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (8, 5)

print("✅ Libraries imported successfully!")

# ==========================================
# 1. DATA LOADING
# ==========================================
print("\n Loading dataset...")
# Using a reliable public dataset for SMS Spam Collection
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
df = pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])

print(f"✅ Dataset loaded! Shape: {df.shape}")
print("\nFirst 5 rows of the dataset:")
print(df.head())

# ==========================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================
print("\n📊 Generating Distribution Plot...")
plt.figure(figsize=(7, 4))
sns.countplot(x='label', data=df, palette='viridis', edgecolor='black')
plt.title('Distribution of Spam vs Ham Messages', fontsize=14, fontweight='bold')
plt.xlabel('Message Type', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.tight_layout()

# Save the plot for your final report
plt.savefig('1_data_distribution.png', dpi=150)
plt.show()
print("✅ Saved plot as '1_data_distribution.png'")

# Convert text labels to numbers (ham = 0, spam = 1)
df['label_num'] = df.label.map({'ham': 0, 'spam': 1})
print(f"\nTotal Ham: {len(df[df['label_num']==0])}, Total Spam: {len(df[df['label_num']==1])}")

# ==========================================
# 3. DATA PREPROCESSING & SPLITTING
# ==========================================
print("\n✂️ Splitting data into Training and Testing sets...")
X_train, X_test, y_train, y_test = train_test_split(
    df['message'], 
    df['label_num'], 
    test_size=0.2, 
    random_state=42
)

print(f"✅ Training set size: {X_train.shape[0]}")
print(f"✅ Testing set size: {X_test.shape[0]}")

# ==========================================
# 4. FEATURE EXTRACTION (TF-IDF)
# ==========================================
print("\n🔢 Converting text to numbers using TF-IDF...")
tfidf = TfidfVectorizer(stop_words='english', lowercase=True)

# Fit on training data, transform both
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print(f"✅ Feature matrix shape: {X_train_tfidf.shape}")

# ==========================================
# 5. MODEL TRAINING
# ==========================================
print("\n🤖 Training the Multinomial Naive Bayes model...")
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)
print("✅ Model training completed successfully!")

# ==========================================
# 6. MODEL EVALUATION
# ==========================================
print("\n📈 Evaluating model performance...")
y_pred = model.predict(X_test_tfidf)

# 1. Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\n Model Accuracy: {accuracy * 100:.2f}%")

# 2. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Ham (Not Spam)', 'Spam'], 
            yticklabels=['Ham (Not Spam)', 'Spam'])
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('Actual Label', fontsize=12)
plt.tight_layout()

# Save the plot for your final report
plt.savefig('2_confusion_matrix.png', dpi=150)
plt.show()
print("✅ Saved plot as '2_confusion_matrix.png'")

# 3. Classification Report
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Ham (Not Spam)', 'Spam']))

# ==========================================
# 7. TESTING WITH CUSTOM INPUTS
# ==========================================
print("\n🧪 Testing with custom real-world messages...")
print("-" * 50)

def predict_spam(message):
    message_tfidf = tfidf.transform([message])
    prediction = model.predict(message_tfidf)
    prob = model.predict_proba(message_tfidf)[0]
    
    result = "SPAM 🚨" if prediction[0] == 1 else "HAM (Not Spam) ✅"
    confidence = max(prob) * 100
    
    print(f"Message: '{message}'")
    print(f"Prediction: {result} (Confidence: {confidence:.2f}%)")
    print("-" * 50)

# Run custom test cases
predict_spam("Win a $1000 Walmart gift card! Click here to claim now.")
predict_spam("Hey man, are we still on for the cricket match tomorrow?")
predict_spam("URGENT! Your bank account has been locked. Call this number immediately.")
predict_spam("Hi, please send me the project report when you get a chance.")

print("\n Task 4 Completed Successfully!")