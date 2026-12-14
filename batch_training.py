import numpy as np

# Trainingsdaten
X_train = np.array([-2.0, -1.0, 1.0, 2.0])
y_train = np.array([-3.0, -1.0, 3.0, 5.0])

# Netzwerk: 1 -> 3 -> 1
W1 = np.array([
    [0.5],
    [-0.3],
    [0.6]
])
b1 = np.zeros(3)

W2 = np.array([[0.4, -0.2, 0.6]])
b2 = np.zeros(1)

print("W1 Shape:", W1.shape)
print("W2 Shape:", W2.shape)
print("Trainingsbeispiele:", len(X_train))

def relu(z):
    return np.maximum(0, z)


def linear(z):
    return z


# Erstes Trainingsbeispiel auswählen
x = np.array([X_train[0]])

# Forward Pass
z1 = W1 @ x + b1
a1 = relu(z1)

z2 = W2 @ a1 + b2
a2 = linear(z2)

print("Eingabe:", x)
print("Hidden Layer:", a1)
print("Vorhersage:", a2)

print("\nVorhersagen vor dem Training:")

for x_value, y_value in zip(X_train, y_train):
    x = np.array([x_value])

    z1 = W1 @ x + b1
    a1 = relu(z1)

    z2 = W2 @ a1 + b2
    a2 = linear(z2)

    print(f"x={x_value}, Ziel={y_value}, Vorhersage={a2[0]:.4f}")

    # Vorhersagen sammeln
predictions = []

for x_value in X_train:
    x = np.array([x_value])

    z1 = W1 @ x + b1
    a1 = relu(z1)

    z2 = W2 @ a1 + b2
    a2 = linear(z2)

    predictions.append(a2[0])

# Gemeinsamen MSE berechnen
predictions = np.array(predictions)

train_loss = np.mean((predictions - y_train) ** 2)

print("Trainings-MSE:", train_loss)

# MSE-Gradienten über alle Trainingsbeispiele
loss_gradients = (2 / len(y_train)) * (predictions - y_train)

print("Loss-Gradienten:", loss_gradients)

# Gradienten der Ausgabeschicht sammeln
gradients_W2 = []
gradients_b2 = []

for x_value, loss_gradient in zip(X_train, loss_gradients):
    x = np.array([x_value])

    # Forward Pass
    z1 = W1 @ x + b1
    a1 = relu(z1)

    z2 = W2 @ a1 + b2

    # Lineare Ausgabeschicht: Ableitung = 1
    delta2 = np.array([loss_gradient])

    # Parametergradienten
    dW2 = np.outer(delta2, a1)
    db2 = delta2.copy()

    gradients_W2.append(dW2)
    gradients_b2.append(db2)

# Gradienten aller Beispiele addieren
total_dW2 = np.sum(gradients_W2, axis=0)
total_db2 = np.sum(gradients_b2, axis=0)

print("Gradient W2:", total_dW2)
print("Gradient b2:", total_db2)

# Gradienten der versteckten Schicht sammeln
gradients_W1 = []
gradients_b1 = []

for x_value, loss_gradient in zip(X_train, loss_gradients):
    x = np.array([x_value])

    # Forward Pass der versteckten Schicht
    z1 = W1 @ x + b1

    # Gradient der Ausgabeschicht
    delta2 = np.array([loss_gradient])

    # Gradient zur versteckten Schicht
    dL_da1 = W2.T @ delta2

    # ReLU-Ableitung berücksichtigen
    delta1 = dL_da1 * (z1 > 0).astype(float)

    # Parametergradienten der ersten Schicht
    dW1 = np.outer(delta1, x)
    db1 = delta1.copy()

    gradients_W1.append(dW1)
    gradients_b1.append(db1)

# Gradienten aller Beispiele addieren
total_dW1 = np.sum(gradients_W1, axis=0)
total_db1 = np.sum(gradients_b1, axis=0)

print("Gradient W1:", total_dW1)
print("Gradient b1:", total_db1)

# Full-Batch-Gradient-Descent
learning_rate = 0.01

W1 -= learning_rate * total_dW1
b1 -= learning_rate * total_db1

W2 -= learning_rate * total_dW2
b2 -= learning_rate * total_db2

# Vorhersagen nach der Aktualisierung
new_predictions = []

for x_value in X_train:
    x = np.array([x_value])

    z1 = W1 @ x + b1
    a1 = relu(z1)

    z2 = W2 @ a1 + b2
    a2 = linear(z2)

    new_predictions.append(a2[0])

new_predictions = np.array(new_predictions)

new_loss = np.mean((new_predictions - y_train) ** 2)

print("Alter Trainings-MSE:", train_loss)
print("Neuer Trainings-MSE:", new_loss)