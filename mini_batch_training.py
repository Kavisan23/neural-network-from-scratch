
import numpy as np

# 100 künstliche Trainingsbeispiele
X_train = np.linspace(-3, 3, 100)
y_train = 2 * X_train + 1

# 100 = Full-Batch, 20 = Mini-Batch, 1 = SGD
batch_size = 1

# Netzwerkparameter: 1 -> 3 -> 1
W1 = np.array([
    [0.5],
    [-0.3],
    [0.6]
])
b1 = np.zeros(3)

W2 = np.array([[0.4, -0.2, 0.6]])
b2 = np.zeros(1)

learning_rate = 0.01
epochs = 3

rng = np.random.default_rng(42)


def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(float)


for epoch in range(epochs):
    # Trainingsdaten in jeder Epoche neu mischen
    indices = rng.permutation(len(X_train))

    X_shuffled = X_train[indices]
    y_shuffled = y_train[indices]

    print(f"\nEpoche {epoch + 1}")
    print("Erste 5 Eingaben:", X_shuffled[:5])

    # Alle Batches der aktuellen Epoche durchlaufen
    for start in range(0, len(X_shuffled), batch_size):
        end = start + batch_size

        X_batch = X_shuffled[start:end]
        y_batch = y_shuffled[start:end]

        # Forward Pass für den aktuellen Batch
        predictions = []

        for x_value in X_batch:
            x = np.array([x_value])

            z1 = W1 @ x + b1
            a1 = relu(z1)

            z2 = W2 @ a1 + b2
            predictions.append(z2[0])

        predictions = np.array(predictions)

        # MSE des aktuellen Batches
        batch_loss = np.mean((predictions - y_batch) ** 2)

        # MSE-Gradienten für den aktuellen Batch
        loss_gradients = (
            2 / len(y_batch)
        ) * (predictions - y_batch)

        # Gradienten für den aktuellen Batch zurücksetzen
        total_dW1 = np.zeros_like(W1)
        total_db1 = np.zeros_like(b1)

        total_dW2 = np.zeros_like(W2)
        total_db2 = np.zeros_like(b2)

        # Backpropagation für den aktuellen Batch
        for x_value, loss_gradient in zip(X_batch, loss_gradients):
            x = np.array([x_value])

            # Forward Pass
            z1 = W1 @ x + b1
            a1 = relu(z1)

            # Backward Pass: Ausgabeschicht
            delta2 = np.array([loss_gradient])

            total_dW2 += np.outer(delta2, a1)
            total_db2 += delta2

            # Backward Pass: versteckte Schicht
            dL_da1 = W2.T @ delta2
            delta1 = dL_da1 * relu_derivative(z1)

            total_dW1 += np.outer(delta1, x)
            total_db1 += delta1

        # Parameter einmal pro Batch aktualisieren
        W1 -= learning_rate * total_dW1
        b1 -= learning_rate * total_db1

        W2 -= learning_rate * total_dW2
        b2 -= learning_rate * total_db2

        # # Batch-Loss ausgeben
        # print(
        #     f"Batch {start // batch_size + 1}: "
        #     f"Loss = {batch_loss:.6f}"
        # )

    # Gesamt-Trainings-Loss nach jeder Epoche
    # Mit den Gewichten nach allen Batch-Aktualisierungen
    epoch_predictions = []

    for x_value in X_train:
        x = np.array([x_value])

        z1 = W1 @ x + b1
        a1 = relu(z1)

        z2 = W2 @ a1 + b2
        epoch_predictions.append(z2[0])

    epoch_predictions = np.array(epoch_predictions)

    epoch_loss = np.mean(
        (epoch_predictions - y_train) ** 2
    )

    print(
        f"Gesamt-Loss Epoche {epoch + 1}: "
        f"{epoch_loss:.6f}"
    )
