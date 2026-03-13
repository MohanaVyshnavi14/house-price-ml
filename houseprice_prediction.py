import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Load dataset
data = pd.read_csv("housing_data.csv")

# Features and target
X = data[['size', 'bedrooms', 'age']]
y = data['price']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluate model
error = mean_absolute_error(y_test, predictions)
print("Mean Absolute Error:", error)

# Predict new house price
new_house = [[2100, 4, 5]]
predicted_price = model.predict(new_house)

print("Predicted Price:", predicted_price[0])