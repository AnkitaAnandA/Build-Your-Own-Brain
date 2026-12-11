import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing

# Load the dataset
housing = fetch_california_housing()

# Input features
X = housing.data

# Target values
y = housing.target

print("Input shape:", X.shape)
print("Target shape:", y.shape)

print("Feature names:", housing.feature_names)

print("\nFirst 5 input samples:")
print(X[:5])

print("\nFirst 5 target values:")
print(y[:5])
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining input shape:", X_train.shape)
print("Testing input shape:", X_test.shape)

print("Training target shape:", y_train.shape)
print("Testing target shape:", y_test.shape)
from sklearn.preprocessing import StandardScaler

# Create a scaler
scaler = StandardScaler()

# Scale training data
X_train_scaled = scaler.fit_transform(X_train)

# Scale testing data
X_test_scaled = scaler.transform(X_test)

print("\nOriginal training sample:")
print(X_train[0])

print("\nScaled training sample:")
print(X_train_scaled[0])

print("\nMean after scaling:")
print(np.mean(X_train_scaled, axis=0))

print("\nStandard deviation after scaling:")
print(np.std(X_train_scaled, axis=0))
# Initialize model parameters
n_samples, n_features = X_train_scaled.shape

weights = np.zeros(n_features)
bias = 0.0

print("\nNumber of samples:", n_samples)
print("Number of features:", n_features)
print("Initial weights:", weights)
print("Initial bias:", bias)
# Make initial predictions
y_pred = np.dot(X_train_scaled, weights) + bias

print("\nFirst 5 predictions:")
print(y_pred[:5])

print("First 5 actual values:")
print(y_train[:5])
# Calculate prediction error
error = y_pred - y_train

# Calculate Mean Squared Error
loss = np.mean(error ** 2)

print("\nInitial MSE:", loss)
# Initialize parameters
n_samples, n_features = X_train_scaled.shape

weights = np.zeros(n_features)
bias = 0.0

print("\nNumber of samples:", n_samples)
print("Number of features:", n_features)
print("Initial weights:", weights)
print("Initial bias:", bias)

# Make initial predictions
y_pred = np.dot(X_train_scaled, weights) + bias

print("\nFirst 5 predictions:")
print(y_pred[:5])

print("First 5 actual values:")
print(y_train[:5])

# Calculate initial loss
error = y_pred - y_train
loss = np.mean(error ** 2)

print("\nInitial MSE:", loss)
# Gradient Descent settings
learning_rate = 0.01
iterations = 1000

# Store loss values for visualization
loss_history = []

# Training loop
for i in range(iterations):

    # Step 1: Make predictions
    y_pred = np.dot(X_train_scaled, weights) + bias

    # Step 2: Calculate errors
    error = y_pred - y_train

    # Step 3: Calculate loss
    loss = np.mean(error ** 2)

    # Store loss
    loss_history.append(loss)

    # Step 4: Calculate gradients
    dw = (2 / n_samples) * np.dot(X_train_scaled.T, error)
    db = (2 / n_samples) * np.sum(error)

    # Step 5: Update parameters
    weights = weights - learning_rate * dw
    bias = bias - learning_rate * db

    # Display training progress
    if i % 100 == 0:
        print(f"Iteration {i}: MSE = {loss:.6f}")

# Display learned parameters
print("\nTraining completed!")

print("Final weights:", weights)
print("Final bias:", bias)

final_predictions = np.dot(X_train_scaled, weights) + bias
final_loss = np.mean((final_predictions - y_train) ** 2)

print("Final training MSE:", final_loss)
# Plot the learning curve
plt.figure(figsize=(8, 5))

plt.plot(loss_history)

plt.xlabel("Iteration")
plt.ylabel("Mean Squared Error")
plt.title("Gradient Descent Learning Curve")

plt.grid(True)

plt.savefig("learning_curve.png", dpi=300)

plt.show()
def train_model(X, y, learning_rate, iterations):

    n_samples, n_features = X.shape

    weights = np.zeros(n_features)
    bias = 0.0

    history = []

    for i in range(iterations):

        predictions = np.dot(X, weights) + bias

        error = predictions - y

        loss = np.mean(error ** 2)

        # Stop if training becomes unstable
        if not np.isfinite(loss):
            break

        history.append(loss)

        dw = (2 / n_samples) * np.dot(X.T, error)
        db = (2 / n_samples) * np.sum(error)

        weights = weights - learning_rate * dw
        bias = bias - learning_rate * db

    return weights, bias, history
# Experiment with different learning rates

learning_rates = [0.0001, 0.001, 0.01, 0.1, 1.0]

plt.figure(figsize=(10, 6))

print("\nLearning Rate Experiment:")

for lr in learning_rates:

    w, b, history = train_model(
        X_train_scaled,
        y_train,
        lr,
        1000
    )

    if len(history) < 1000 or history[-1] > history[0]:

        print(f"Learning Rate {lr}: Diverged")

    else:

        print(f"Learning Rate {lr}: MSE = {history[-1]:.6f}")

        plt.plot(history, label=f"LR = {lr}")

plt.xlabel("Iteration")
plt.ylabel("Mean Squared Error")
plt.title("Effect of Different Learning Rates")
plt.legend()
plt.grid(True)

plt.savefig("learning_rate_comparison.png", dpi=300)

plt.show()
# Feature scaling experiment

w_scaled, b_scaled, history_scaled = train_model(
    X_train_scaled,
    y_train,
    0.01,
    1000
)

w_raw, b_raw, history_raw = train_model(
    X_train,
    y_train,
    0.01,
    1000
)

print("\nFeature Scaling Experiment:")

print("Scaled data MSE:", history_scaled[-1])

if len(history_raw) < 1000 or history_raw[-1] > history_raw[0]:

    print("Unscaled data: Training diverged")

else:

    print("Unscaled data MSE:", history_raw[-1])

# Plot both learning curves

plt.figure(figsize=(10, 6))

plt.plot(np.log10(history_scaled), label="Scaled Features")

plt.plot(np.log10(history_raw), label="Unscaled Features")

plt.ylabel("log10(MSE)")

plt.xlabel("Iteration")
plt.ylabel("MSE (Logarithmic Scale)")
plt.title("Effect of Feature Scaling")
plt.legend()
plt.grid(True)

plt.savefig("feature_scaling_comparison.png", dpi=300)

plt.show()
# Evaluation metrics from scratch

def calculate_metrics(y_actual, y_predicted):

    mse = np.mean((y_actual - y_predicted) ** 2)

    mae = np.mean(np.abs(y_actual - y_predicted))

    ss_res = np.sum((y_actual - y_predicted) ** 2)

    ss_tot = np.sum(
        (y_actual - np.mean(y_actual)) ** 2
    )

    r2 = 1 - (ss_res / ss_tot)

    return mse, mae, r2


# Predict unseen testing data

custom_predictions = np.dot(
    X_test_scaled, weights
) + bias

# Evaluate our custom model

custom_mse, custom_mae, custom_r2 = calculate_metrics(
    y_test, custom_predictions
)

print("\nCustom Linear Regression Results:")

print("MSE:", custom_mse)
print("MAE:", custom_mae)
print("R2 Score:", custom_r2)
from sklearn.linear_model import LinearRegression

# Create the sklearn model
sklearn_model = LinearRegression()

# Train the model
sklearn_model.fit(X_train_scaled, y_train)

# Make predictions
sklearn_predictions = sklearn_model.predict(
    X_test_scaled
)

# Evaluate the model
sklearn_mse, sklearn_mae, sklearn_r2 = calculate_metrics(
    y_test, sklearn_predictions
)

print("\nSklearn Linear Regression Results:")

print("MSE:", sklearn_mse)
print("MAE:", sklearn_mae)
print("R2 Score:", sklearn_r2)
print("\nMODEL COMPARISON")

print("-" * 55)

print(f"{'Metric':<15}{'Custom Model':<20}{'Sklearn Model':<20}")

print("-" * 55)

print(f"{'MSE':<15}{custom_mse:<20.6f}{sklearn_mse:<20.6f}")

print(f"{'MAE':<15}{custom_mae:<20.6f}{sklearn_mae:<20.6f}")

print(f"{'R2 Score':<15}{custom_r2:<20.6f}{sklearn_r2:<20.6f}")

print("-" * 55)
plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    custom_predictions,
    alpha=0.3,
    label="Custom Model"
)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--",
    label="Perfect Prediction"
)

plt.xlabel("Actual House Value")
plt.ylabel("Predicted House Value")

plt.title("Actual vs Predicted House Values")

plt.legend()
plt.grid(True)

plt.savefig("actual_vs_predicted.png", dpi=300)

plt.show()