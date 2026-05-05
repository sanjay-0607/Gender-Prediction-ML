import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib

df = pd.read_csv("name_dataset.csv", sep=None, engine='python', header=None)
print(df.head())
df.columns = ["Name", "Gender", "Count"]

# Step 1: Convert to readable labels
df['Gender'] = df['Gender'].map({'M': 'Male', 'F': 'Female'})

# Step 2: Convert to numeric for model
df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})

# Continue preprocessing
df['Name'] = df['Name'].str.lower()
df = df.drop_duplicates()

# Split data
X = df['Name']
y = df['Gender']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model pipeline
pipeline = Pipeline([
    ('vectorizer', TfidfVectorizer(analyzer='char', ngram_range=(2, 3))),
    ('classifier', MultinomialNB())
])

# Train
pipeline.fit(X_train, y_train)

# Accuracy
print("Accuracy:", pipeline.score(X_test, y_test))

# Save model
joblib.dump(pipeline, "gender_predictor_pipeline.pkl")

# Load model
model = joblib.load("gender_predictor_pipeline.pkl")

# Test prediction
name = ["Sanjay"]
prediction = model.predict(name)

print("Prediction:", "Male" if prediction[0] == 0 else "Female")