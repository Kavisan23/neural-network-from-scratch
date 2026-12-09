
import numpy as np


# ============================================================
# 1. Grundlegende Matrixgradienten
# ============================================================

x = np.array([2.0, 3.0, 4.0])
delta = np.array([0.5, -0.2])

# Gewichtsgradienten
dL_dW = np.outer(delta, x)

print("Gradientenmatrix:")
print(dL_dW)
print("Shape:", dL_dW.shape)

# Bias-Gradienten
dL_db = delta.copy()

print("Bias-Gradienten:", dL_db)
print("Bias-Shape:", dL_db.shape)


# ============================================================
# 2. Gradienten an die vorherige Schicht weitergeben
# ============================================================

W = np.array([
    [0.4, -0.2, 0.6],
    [-0.3, 0.5, 0.2]
])

dL_dx = W.T @ delta

print("Eingabegradienten:", dL_dx)
print("Eingabegradienten-Shape:", dL_dx.shape)


# ============================================================
# 3. ReLU-Ableitung
# ============================================================

def relu_derivative(z):
    return (z > 0).astype(float)


z = np.array([0.5, -0.3, 1.2])
dL_da = np.array([0.4, -0.6, 0.2])

dL_dz = dL_da * relu_derivative(z)

print("ReLU-Ableitung:", relu_derivative(z))
print("Gradient nach ReLU:", dL_dz)


# ============================================================
# 4. Wiederverwendbare Backward-Funktion
# ============================================================

def backward_layer(x, W, z, dL_da):
    # Gradient durch die ReLU-Aktivierung
    delta = dL_da * relu_derivative(z)

    # Gewichts- und Bias-Gradienten
    dL_dW = np.outer(delta, x)
    dL_db = delta.copy()

    # Gradient zur vorherigen Schicht
    dL_dx = W.T @ delta

    return dL_dW, dL_db, dL_dx


# Test der Backward-Funktion
x_test = np.array([2.0, 3.0, 4.0])

W_test = np.array([
    [0.4, -0.2, 0.6],
    [-0.3, 0.5, 0.2]
])

z_test = np.array([0.5, -0.3])
dL_da_test = np.array([0.4, -0.6])

dW, db, dx = backward_layer(
    x_test, W_test, z_test, dL_da_test
)

print("Gewichtsgradienten:", dW)
print("Bias-Gradienten:", db)
print("Eingabegradienten:", dx)


# ============================================================
# 5. Netzwerk mit zwei Schichten: 2 -> 3 -> 2
# ============================================================

# Eingabe
x1 = np.array([1.0, 2.0])

# Schicht 1: 2 Eingaben -> 3 Neuronen
W1 = np.array([
    [0.5, 0.0],
    [-0.3, 0.0],
    [0.0, 0.6]
])

b1 = np.array([0.0, 0.0, 0.0])

# Forward Pass Schicht 1
z1 = W1 @ x1 + b1
a1 = np.maximum(0, z1)

print("z1:", z1)
print("a1:", a1)


# Schicht 2: 3 Eingaben -> 2 Neuronen
W2 = np.array([
    [0.4, -0.2, 0.6],
    [-0.3, 0.5, 0.2]
])

b2 = np.array([0.0, 0.0])

# Forward Pass Schicht 2
z2 = W2 @ a1 + b2
a2 = np.maximum(0, z2)

print("z2:", z2)
print("a2:", a2)


# ============================================================
# 6. Backpropagation mit vorgegebenem Gradienten
# ============================================================

dL_da2_example = np.array([0.4, -0.6])

# Schicht 2
dW2, db2, dx2 = backward_layer(
    a1, W2, z2, dL_da2_example
)

print("Gewichtsgradienten Schicht 2:", dW2)
print("Bias-Gradienten Schicht 2:", db2)
print("Eingabegradienten Schicht 2:", dx2)

# Schicht 1
dW1, db1, dx1 = backward_layer(
    x1, W1, z1, dx2
)

print("Gewichtsgradienten Schicht 1:", dW1)
print("Bias-Gradienten Schicht 1:", db1)
print("Eingabegradienten Schicht 1:", dx1)


# ============================================================
# 7. MSE-Loss und dessen Ableitung
# ============================================================

y_true = np.array([1.0, 0.0])

loss = np.mean((a2 - y_true) ** 2)

# Gradient des MSE nach den Vorhersagen
dL_da2 = (2 / a2.size) * (a2 - y_true)

print("MSE-Loss:", loss)
print("MSE-Gradient:", dL_da2)


# ============================================================
# 8. Backpropagation direkt aus dem Loss
# ============================================================

# Zuerst die zweite Schicht
dW2_loss, db2_loss, dx2_loss = backward_layer(
    a1, W2, z2, dL_da2
)

# Anschliessend die erste Schicht
dW1_loss, db1_loss, dx1_loss = backward_layer(
    x1, W1, z1, dx2_loss
)

print("dW2 aus Loss:")
print(dW2_loss)

print("dW1 aus Loss:")
print(dW1_loss)


# ============================================================
# 9. Gradient Descent: Parameter aktualisieren
# ============================================================

learning_rate = 0.1

# Schicht 1
W1 = W1 - learning_rate * dW1_loss
b1 = b1 - learning_rate * db1_loss

# Schicht 2
W2 = W2 - learning_rate * dW2_loss
b2 = b2 - learning_rate * db2_loss

print("Neue Gewichtsmatrix W1:")
print(W1)

print("Neue Gewichtsmatrix W2:")
print(W2)


# ============================================================
# 10. Neuer Forward Pass nach dem Update
# ============================================================

z1_new = W1 @ x1 + b1
a1_new = np.maximum(0, z1_new)

z2_new = W2 @ a1_new + b2
a2_new = np.maximum(0, z2_new)

# Neuer MSE-Loss
loss_new = np.mean((a2_new - y_true) ** 2)

print("Vorhersage vorher:", a2)
print("Vorhersage nachher:", a2_new)

print("Loss vorher:", loss)
print("Loss nachher:", loss_new)

# Test einer Trainingsschleife
for epoch in range(5):
    print("Trainingsschritt:", epoch + 1)
