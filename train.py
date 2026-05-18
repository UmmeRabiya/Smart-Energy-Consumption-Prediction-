import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Load dataset
df = pd.read_csv("Datasets/Energy_consumption.csv")

# Features and target
features = ['Temperature', 'Humidity']
X = df[features]
y = df['EnergyConsumption']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = RandomForestRegressor(
    n_estimators=100,   # reduced (faster + stable)
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Evaluate
preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
print("✅ MAE:", round(mae, 2))

# Save model (IMPORTANT: overwrite old broken file)
joblib.dump(model, "energy_model.pkl")

print("✅ Model trained and saved successfully!")