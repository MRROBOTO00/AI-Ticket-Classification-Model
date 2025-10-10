# ============================================================
# 🎯 AI Ticket Classification System
# Author: Anshul Sharma
# Description: A simple NLP-based model that classifies IT support
#              tickets into categories like password reset,
#              login issue, leave balance, etc.
# ============================================================

import os
import sys
import subprocess
import pandas as pd
import numpy as np

# ------------------------------------------------------------
# 0️⃣ Auto-install dependencies if not found
# ------------------------------------------------------------
REQUIRED_PACKAGES = ["pandas", "numpy", "scikit-learn", "sentence-transformers", "joblib"]
for package in REQUIRED_PACKAGES:
    try:
        __import__(package.replace("-", "_"))
    except ImportError:
        print(f"📦 Installing missing dependency: {package}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# Import libraries after installation
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

# ------------------------------------------------------------
# 1️⃣ Sample Dataset (replace with your own if available)
# ------------------------------------------------------------
data = {
    "text": [
        "I forgot my password, how do I reset it?",
        "Unable to login, password incorrect",
        "How to check my leave balance?",
        "My account is locked, please help",
        "I want to update my phone number",
        "Where can I find my payslip?",
        "I am not receiving the password reset email",
        "My login credentials are not working",
        "Show me my remaining leaves",
        "The system is not sending verification code"
    ],
    "label": [
        "password_reset",
        "login_issue",
        "leave_balance",
        "account_locked",
        "profile_update",
        "payslip_request",
        "password_reset",
        "login_issue",
        "leave_balance",
        "verification_issue"
    ]
}

df = pd.DataFrame(data)
print("✅ Sample dataset created successfully.\n")

# ------------------------------------------------------------
# 2️⃣ Load Sentence Transformer Model
# ------------------------------------------------------------
print("🔹 Loading Sentence Transformer model (this may take a few seconds)...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# Generate embeddings for ticket texts
print("🔹 Generating text embeddings...")
embeddings = model.encode(df["text"].tolist(), show_progress_bar=True)

# ------------------------------------------------------------
# 3️⃣ Train-Test Split
# ------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    embeddings, df["label"], test_size=0.3, random_state=42, stratify=df["label"]
)

# ------------------------------------------------------------
# 4️⃣ Train the Logistic Regression Classifier
# ------------------------------------------------------------
print("🔹 Training the classifier...")
classifier = LogisticRegression(max_iter=200)
classifier.fit(X_train, y_train)

# ------------------------------------------------------------
# 5️⃣ Evaluate Model
# ------------------------------------------------------------
y_pred = classifier.predict(X_test)
print("\n✅ Model Evaluation Report:")
print(classification_report(y_test, y_pred))

# ------------------------------------------------------------
# 6️⃣ Prediction Function
# ------------------------------------------------------------
def predict_ticket(text):
    """Predict category for a new support ticket"""
    emb = model.encode([text])
    label = classifier.predict(emb)[0]
    confidence = np.max(classifier.predict_proba(emb))
    return {"text": text, "predicted_label": label, "confidence": float(confidence)}

# ------------------------------------------------------------
# 7️⃣ Example Predictions
# ------------------------------------------------------------
examples = [
    "I can't log into my account",
    "Need to see my leave report",
    "Please help me reset password"
]

print("\n🔹 Example Predictions:")
for ex in examples:
    result = predict_ticket(ex)
    print(f"Ticket: {ex}")
    print(f"→ Predicted Label: {result['predicted_label']} (Confidence: {result['confidence']:.2f})\n")

# ------------------------------------------------------------
# 8️⃣ Save Model and Transformer
# ------------------------------------------------------------
print("💾 Saving model and sentence transformer...")
joblib.dump(classifier, "ticket_classifier.pkl")
model.save("sentence_transformer_model")

print("\n🎯 Training complete! Model and transformer saved successfully.")
print("📁 Files generated:")
print(" - ticket_classifier.pkl")
print(" - sentence_transformer_model/")
print("\n✅ You can now reuse the model to classify new tickets!")
