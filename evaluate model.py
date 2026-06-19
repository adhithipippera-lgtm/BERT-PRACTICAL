import joblib
from preprocessing import preprocess_data
from feature_engineering import engineer_features
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Load model
model = joblib.load('models/ddos_model.pkl')

# Prepare data
df = preprocess_data('data/cic_ddos.csv')
X, y = engineer_features(df)

# Same split as training
_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Evaluate
predictions = model.predict(X_test)
print(classification_report(y_test, predictions))
