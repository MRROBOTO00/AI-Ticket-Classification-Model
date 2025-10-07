                ┌────────────────────────────┐
                │  User Submits Ticket        │
                │  (Text Input)               │
                └────────────┬───────────────┘
                             │
                             ▼
                ┌────────────────────────────┐
                │ Text Preprocessing          │
                │ - Lowercase, remove stopwords│
                │ - Tokenization               │
                └────────────┬───────────────┘
                             │
                             ▼
                ┌────────────────────────────┐
                │ Text Embedding Layer        │
                │ (e.g., BERT, Sentence-BERT, │
                │ or TF-IDF Vectorizer)       │
                └────────────┬───────────────┘
                             │
               ┌─────────────┴──────────────┐
               │                            │
               ▼                            ▼
   ┌───────────────────────┐    ┌─────────────────────────┐
   │ Supervised Classifier │ or │ Unsupervised Clustering │
   │ (LogReg, SVM, NN)     │    │ (K-Means, DBSCAN)       │
   └───────────┬───────────┘    └───────────┬─────────────┘
               │                            │
               ▼                            ▼
     ┌────────────────────┐       ┌──────────────────────┐
     │ Predicted Category │       │ Grouped Cluster       │
     │ e.g. “Access Issue”│       │ e.g. “Login Problems” │
     └─────────┬──────────┘       └─────────┬────────────┘
               │                            │
               ▼                            ▼
     ┌──────────────────────────────┐
     │  Ticket Routing / Response   │
     │  (Assign to right team or    │
     │   generate automatic reply)  │
     └──────────────────────────────┘
# Step 1: Import Libraries
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Step 2: Example Data
tickets = [
    "I forgot my password, how to reset it?",
    "I can't log in, as password is incorrect.",
    "How to see leave balance?"
]
labels = [
    "Access Issue",
    "Access Issue",
    "Leave Query"
]

# Step 3: Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(tickets, labels, test_size=0.2, random_state=42)

# Step 4: Build Pipeline
model = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('clf', LogisticRegression())
])

# Step 5: Train Model
model.fit(X_train, y_train)

# Step 6: Predict New Ticket
new_ticket = "My password isn’t working"
pred = model.predict([new_ticket])
print(pred)   # Output: ['Access Issue']
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

# Input Tickets
tickets = [
    "I forgot my password, how to reset it?",
    "I can’t log in, as password is incorrect.",
    "How to see leave balance?"
]

# Convert text to numerical form
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(tickets)

# Cluster tickets
kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(X)

# View results
for i, ticket in enumerate(tickets):
    print(f"Cluster {kmeans.labels_[i]}: {ticket}")
Cluster 0: I forgot my password, how to reset it?
Cluster 0: I can’t log in, as password is incorrect.
Cluster 1: How to see leave balance?
