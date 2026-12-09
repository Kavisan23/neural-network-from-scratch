import numpy as np


def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(float)


def backward_layer(x, W, z, dL_da):
    delta = dL_da * relu_derivative(z)

    dL_dW = np.outer(delta, x)
    dL_db = delta.copy()
    dL_dx = W.T @ delta

    return dL_dW, dL_db, dL_dx


# Eingaben und Zielwerte
x = np.array([1.0, 2.0])
y_true = np.array([1.0, 0.0])

# Schicht 1: 2 -> 3
W1 = np.array([
    [0.5, 0.0],
    [-0.3, 0.0],
    [0.0, 0.6]
])
b1 = np.zeros(3)

# Schicht 2: 3 -> 2
W2 = np.array([
    [0.4, -0.2, 0.6],
    [-0.3, 0.5, 0.2]
])
b2 = np.zeros(2)

learning_rate = 0.1

for epoch in range(100):
    # Forward Pass
    z1 = W1 @ x + b1
    a1 = relu(z1)

    z2 = W2 @ a1 + b2
    a2 = relu(z2)

    # Loss
    loss = np.mean((a2 - y_true) ** 2)

    # Startgradient aus dem MSE
    dL_da2 = (2 / a2.size) * (a2 - y_true)

    # Backward Pass
    dW2, db2, dx2 = backward_layer(a1, W2, z2, dL_da2)
    dW1, db1, dx1 = backward_layer(x, W1, z1, dx2)

    # Gradient Descent
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    # Fortschritt alle 10 Epochen ausgeben
    if (epoch + 1) % 10 == 0:
        print(f"Epoche {epoch + 1}: Loss = {loss:.12e}")

# Neue, bisher ungesehene Eingabe
x_test = np.array([2.0, 1.0])

# Forward Pass mit den trainierten Gewichten
z1_test = W1 @ x_test + b1
a1_test = relu(z1_test)

z2_test = W2 @ a1_test + b2
a2_test = relu(z2_test)

print("Neue Eingabe:", x_test)
print("Vorhersage:", a2_test)
