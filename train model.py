from preprocessing import preprocess_data
from feature_engineering import engineer_features
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# Load and prepare data
df = preprocess_data('data/cic_ddos.csv')
X, y = engineer_features(df)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# Ensure model directory exists
os.makedirs('models', exist_ok=True)

# Save model
joblib.dump(model, 'models/ddos_model.pkl')

print("Model trained and saved successfully.")
