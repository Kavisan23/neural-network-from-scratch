import numpy as np
import matplotlib.pyplot as plt

# Reproduzierbarer künstlicher Datensatz
rng = np.random.default_rng(42)

X = np.linspace(-3, 3, 120)
y = 2 * X + 1 + rng.normal(0, 0.3, size=len(X))

# Trainingsdaten: 80 Beispiele
X_train = X[:80]
y_train = y[:80]

# Validierungsdaten: 20 Beispiele
X_val = X[80:100]
y_val = y[80:100]

# Testdaten: 20 Beispiele
X_test = X[100:]
y_test = y[100:]

# Netzwerk: 1 -> 3 -> 1
W1 = np.array([
    [0.5],
    [-0.3],
    [0.6]
])
b1 = np.zeros(3)

W2 = np.array([[0.4, -0.2, 0.6]])
b2 = np.zeros(1)

learning_rate = 0.01
epochs = 1000
patience = 50
best_val_loss = float("inf")
patience_counter = 0

def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(float)

train_loss_history = []
val_loss_history = []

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

    # Trainings-Loss nach der Parameteraktualisierung
    updated_predictions = []

    for x_value in X_train:
        x = np.array([x_value])

        z1 = W1 @ x + b1
        a1 = relu(z1)

        z2 = W2 @ a1 + b2
        updated_predictions.append(z2[0])

    updated_predictions = np.array(updated_predictions)

    updated_train_loss = np.mean(
        (updated_predictions - y_train) ** 2
    )

    train_loss_history.append(updated_train_loss)

    # Validation: keine Parameteraktualisierung
    val_predictions = []

    for x_value in X_val:
        x = np.array([x_value])

        z1 = W1 @ x + b1
        a1 = relu(z1)

        z2 = W2 @ a1 + b2
        val_predictions.append(z2[0])

    val_predictions = np.array(val_predictions)
    val_loss = np.mean((val_predictions - y_val) ** 2)
    val_loss_history.append(val_loss)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch + 1

        # Beste Parameter unabhängig speichern
        best_W1 = W1.copy()
        best_b1 = b1.copy()
        best_W2 = W2.copy()
        best_b2 = b2.copy()

        patience_counter = 0
    else:
        patience_counter += 1

    if patience_counter >= patience:
        print(f"\nEarly Stopping bei Epoche {epoch + 1}")
        print(f"Beste Epoche: {best_epoch}")
        print(f"Bester Validation-Loss: {best_val_loss:.6f}")
        break

    if epoch < 20:
        print(
            f"Epoche {epoch + 1}: " 
            f"Validation-Loss = {val_loss:.6f}"
            f"Patience-Counter = {patience_counter}"
        )

# Beste gespeicherte Parameter wiederherstellen
W1 = best_W1.copy()
b1 = best_b1.copy()
W2 = best_W2.copy()
b2 = best_b2.copy()

print(f"\nBeste Epoche: {best_epoch}")
print(f"Bester Validation-Loss: {best_val_loss:.6f}")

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

# Trainings- und Validierungsverlauf visualisieren
epoch_numbers = range(1, len(train_loss_history) + 1)

plt.plot(epoch_numbers, train_loss_history, label="Training")
plt.plot(epoch_numbers, val_loss_history, label="Validation")

plt.xlabel("Epoche")
plt.ylabel("MSE")
plt.title("Training vs. Validation")

plt.legend()
plt.grid(True)
plt.show()