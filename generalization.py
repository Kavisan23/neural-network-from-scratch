import numpy as np

def relu_derivative(z):
    return (z > 0).astype(float)

def linear(z):
    return z

print(linear(-3))
print(linear(0))
print(linear(5))

def relu_derivative(z):
    return (z > 0).astype(float)

def linear_derivative(z):
    return 1.0

print(linear_derivative(-3))
print(linear_derivative(0))
print(linear_derivative(5))

def backward_layer(x, W, z, dL_da, activation):
    if activation == "relu":
        delta = dL_da * relu_derivative(z)
    elif activation == "linear":
        delta = dL_da * linear_derivative(z)
    else:
        raise ValueError("Unbekannte Aktivierungsfunktion")

    dL_dW = np.outer(delta, x)
    dL_db = delta.copy()
    dL_dx = W.T @ delta

    return dL_dW, dL_db, dL_dx

x = np.array([2.0, 3.0])
W = np.array([[0.5, 0.2]])

z = W @ x
dL_da = np.array([0.4])

dW, db, dx = backward_layer(
    x, W, z, dL_da, activation="linear"
)

print("Gewichtsgradienten:", dW)
print("Bias-Gradient:", db)
print("Eingabegradienten:", dx)

def relu(z):
    return np.maximum(0, z)

# Eingabe
x = np.array([1.0, 2.0])

# Versteckte Schicht: 2 -> 3
W1 = np.array([
    [0.5, 0.0],
    [-0.3, 0.0],
    [0.0, 0.6]
])
b1 = np.zeros(3)

# Ausgabeschicht: 3 -> 1
W2 = np.array([[0.4, -0.2, 0.6]])
b2 = np.zeros(1)

# Forward Pass
z1 = W1 @ x + b1
a1 = relu(z1)

z2 = W2 @ a1 + b2
a2 = linear(z2)

print("Hidden Layer:", a1)
print("Output:", a2)

# Zielwert
y_true = np.array([1.0])

# Mean Squared Error
loss = np.mean((a2 - y_true) ** 2)

# Ableitung des MSE nach der Vorhersage
dL_da2 = (2 / a2.size) * (a2 - y_true)

print("Loss:", loss)
print("Loss-Gradient:", dL_da2)

# Backward Pass: lineare Ausgabeschicht
dW2, db2, dx2 = backward_layer(
    a1, W2, z2, dL_da2, activation="linear"
)

# Backward Pass: versteckte ReLU-Schicht
dW1, db1, dx1 = backward_layer(
    x, W1, z1, dx2, activation="relu"
)

print("Gradient W2:", dW2)
print("Gradient W1:", dW1)

# Parameter aktualisieren
learning_rate = 0.1

W1 -= learning_rate * dW1
b1 -= learning_rate * db1

W2 -= learning_rate * dW2
b2 -= learning_rate * db2

# Neuer Forward Pass
z1_new = W1 @ x + b1
a1_new = relu(z1_new)

z2_new = W2 @ a1_new + b2
a2_new = linear(z2_new)

loss_new = np.mean((a2_new - y_true) ** 2)

print("Neuer Output:", a2_new)
print("Neuer Loss:", loss_new)