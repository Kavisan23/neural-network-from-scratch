import numpy as np

# Trainingsdaten: y = 2x + 1
X_train = np.array([-2.0, -1.0, 1.0, 2.0])
y_train = np.array([-3.0, -1.0, 3.0, 5.0])

# Netzwerk: 1 -> 3 -> 1
# W1 = np.zeros((3, 1))
# b1 = np.zeros(3)

# W2 = np.zeros((1, 3))
# b2 = np.zeros(1)

# Reproduzierbare zufällige Initialisierung
# rng = np.random.default_rng(42)

# W1 = rng.normal(0, 10.0, size=(3, 1))
# b1 = np.zeros(3)

# W2 = rng.normal(0, 10.0, size=(1, 3))
# b2 = np.zeros(1)

# He-Initialisierung
rng = np.random.default_rng(42)

fan_in_1 = 1
W1 = rng.normal(0, np.sqrt(2 / fan_in_1), size=(3, 1))
b1 = np.zeros(3)

fan_in_2 = 3
W2 = rng.normal(0, np.sqrt(2 / fan_in_2), size=(1, 3))
b2 = np.zeros(1)
learning_rate = 0.01
epochs = 100


def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(float)

for epoch in range(epochs):
    predictions = []

    # Forward Pass für alle Trainingsbeispiele
    for x_value in X_train:
        x = np.array([x_value])

        z1 = W1 @ x + b1
        a1 = relu(z1)

        z2 = W2 @ a1 + b2
        a2 = z2  # Lineare Ausgabeschicht

        predictions.append(a2[0])

    predictions = np.array(predictions)

    # Gemeinsamen Trainings-Loss berechnen
    loss = np.mean((predictions - y_train) ** 2)

    if (epoch + 1) % 10 == 0:
        print(f"Epoche {epoch + 1}: Loss = {loss:.6f}")

    # MSE-Gradienten für alle Trainingsbeispiele
    loss_gradients = (2 / len(y_train)) * (predictions - y_train)

    # Gradienten über alle Beispiele aufsummieren
    total_dW1 = np.zeros_like(W1)
    total_db1 = np.zeros_like(b1)

    total_dW2 = np.zeros_like(W2)
    total_db2 = np.zeros_like(b2)

    for x_value, loss_gradient in zip(X_train, loss_gradients):
        x = np.array([x_value])

        # Forward Pass für dieses Beispiel
        z1 = W1 @ x + b1
        a1 = relu(z1)

        # Backward Pass: lineare Ausgabeschicht
        delta2 = np.array([loss_gradient])

        total_dW2 += np.outer(delta2, a1)
        total_db2 += delta2

        # Backward Pass: versteckte ReLU-Schicht
        dL_da1 = W2.T @ delta2
        delta1 = dL_da1 * relu_derivative(z1)

        total_dW1 += np.outer(delta1, x)
        total_db1 += delta1

    # Full-Batch-Gradienten-Descent
    W1 -= learning_rate * total_dW1
    b1 -= learning_rate * total_db1

    W2 -= learning_rate * total_dW2
    b2 -= learning_rate * total_db2

# Testdaten: während des Trainings nicht verwendet
X_test = np.array([0.0, 3.0])
y_test = np.array([1.0, 7.0])

print("\nVorhersagen auf Testdaten:")

for x_value, y_value in zip(X_test, y_test):
    x = np.array([x_value])

    z1 = W1 @ x + b1
    a1 = relu(z1)

    z2 = W2 @ a1 + b2
    prediction = z2[0]

    print(
        f"x={x_value}, "
        f"Ziel={y_value}, "
        f"Vorhersage={prediction:.4f}"
    )