import numpy as np

# Eingabewerte
X = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0])

# Zielwerte gemäss y = 2x + 1
y = 2 * X + 1

print("Eingaben:", X)
print("Zielwerte:", y)

# Trainingsdaten
X_train = X[[0, 1, 3, 4]]
y_train = y[[0, 1, 3, 4]]

# Testdaten
X_test = X[[2, 5]]
y_test = y[[2, 5]]

print("X_train:", X_train)
print("y_train:", y_train)

print("X_test:", X_test)
print("y_test:", y_test)

# Beispielvorhersagen
y_pred = np.array([-2.0, -1.0, 2.0, 6.0])

# MSE über alle Trainingsbeispiele
train_loss = np.mean((y_pred - y_train) ** 2)

print("Trainings-MSE:", train_loss)

# Beispielgradienten von vier Trainingsbeispielen
gradients = np.array([-2.0, -1.0, 1.0, 0.0])

# Durchschnittlicher Gradient
mean_gradient = np.mean(gradients)

# Gradient-Descent-Schritt
w = 0.5
learning_rate = 0.1

w_new = w - learning_rate * mean_gradient

print("Durchschnittlicher Gradient:", mean_gradient)
print("Neues Gewicht:", w_new)

# Gewichtsgradienten von zwei Trainingsbeispielen
G1 = np.array([
    [1.0, 2.0],
    [3.0, 4.0]
])

G2 = np.array([
    [3.0, 0.0],
    [-1.0, 2.0]
])

# Elementweiser Mittelwert
G_mean = (G1 + G2) / 2

print("Durchschnittliche Gradientenmatrix:")
print(G_mean)

# Gradienten mehrerer Beispiele als Array
gradients = np.array([
    [[1.0, 2.0], [3.0, 4.0]],
    [[3.0, 0.0], [-1.0, 2.0]]
])

print("Shape:", gradients.shape)

# Mittelwert über die Trainingsbeispiele
mean_gradients = np.mean(gradients, axis=0)

print("Gemittelte Gradienten:")
print(mean_gradients)