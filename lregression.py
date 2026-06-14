import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Define dataset
y = [1,2,3,4,5,6,7,8,9,10]

# Create x values
x = [0,0,0,0,0,1,1,1,1,1]

# Convert to DataFrame
df = pd.DataFrame({'y': y, 'x': x})

# Check classes
print("Classes:", df['x'].unique())

# Features and target
X = df[['y']]
Y = df['x']

# Split data
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# Logistic Regression model
model = LogisticRegression()
model.fit(X_train, Y_train)

# Prediction
pred = model.predict(X_test)

# Accuracy
acc = accuracy_score(Y_test, pred)
print("Accuracy:", acc)

# Test with new value
new_y = [[7]]
result = model.predict(new_y)
print("Predicted x:", result[0])

# Comment
print("Dataset is a binary classification dataset.")