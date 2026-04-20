## CODE FOR Predictive model (e.g., housing prices, stock trend classifier).

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# 📂 Load data
df = pd.read_csv(r"C:\Users\endea\OneDrive\Desktop\python\housing.csv")

print("Data loaded successfully")
print(df.head())

# 🎯 Split features/target
X = df.drop("price", axis=1)
y = df["price"]

# 🔀 Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 🤖 Model
model = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", LinearRegression())
])

# Train
model.fit(X_train, y_train)

# Predict
preds = model.predict(X_test)

# 📊 Evaluate
print("MAE:", mean_absolute_error(y_test, preds))

# 🏡 New prediction
new_house = [[2100, 3, 4]]
price = model.predict(new_house)[0]

print(f"Predicted price: ${price:,.2f}")