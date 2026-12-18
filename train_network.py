import numpy as np
from dense_layer import DenseLayer, ReLU, NeuralNetwork
from regression_dataset import (
    X_train, y_train, 
    X_val, y_val,
    X_test, y_test
)

np.random.seed(42)

# Netzwerk erstellen
hidden = DenseLayer(2, 3)
activation = ReLU()
output = DenseLayer(3, 1)

model = NeuralNetwork([
    hidden,
    activation,
    output
])

# Bekannte Gewichte für reproduzierbare Ergebnisse
# hidden.W = np.array([
#     [0.5, 0.2],
#     [0.1, 0.4],
#     [0.3, 0.6]
# ])
# hidden.b = np.array([0.1, -3.0, 0.3])

# output.W = np.array([[0.5, -0.2, 0.4]])
# output.b = np.array([-1.0])

learning_rate = 0.0001
epochs = 10

for epoch in range(epochs):
    for x, target in zip(X_train, y_train):
        # 1. Forward Pass
        prediction = model.forward(x)

        # 2. Loss-Gradient
        grad_loss = (2 / prediction.size) * (prediction - target)

        # 3. Backpropagation
        model.backward(grad_loss)

        # 4. Parameteraktualisierung
        model.update(learning_rate)

    # Gesamt-Loss nach der Epoche
    predictions = []

    for x in X_train:
        predictions.append(model.forward(x))

    predictions = np.array(predictions)
    epoch_loss = np.mean((predictions - y_train) ** 2)

    print(f"Epoche {epoch + 1}: Loss = {epoch_loss:.6f}")

val_predictions = np.array([
    model.forward(x) for x in X_val
])

val_loss = np.mean((val_predictions - y_val) ** 2)

# print("\nVorhersagen nach dem Training:")

# for x, target in zip(X_train, y_train):
#     prediction = model.forward(x)

#     print(
#         f"Eingabe: {x}, "
#         f"Ziel: {target[0]:.2f}, "
#         f"Vorhersage: {prediction[0]:.4f}"
#     )

# # X_test = np.array([
# #     [2.0, 3.0],
# #     [4.0, 1.0],
# #     [0.0, 5.0]
# # ])

# test_predictions = np.array([
#     model.forward(x) for x in X_test
# ])

# test_mse = np.mean((test_predictions - y_test) ** 2)

# print(f"Test-MSE: {test_mse:.6f}")

# print("\nVorhersagen auf unbekannten Daten:")

# for x in X_test:
#     prediction = model.forward(x)
#     actual = x[0] + 2 * x[1]

#     print(
#         f"Eingabe: {x}, "
#         f"Erwartet: {actual:.2f}, "
#         f"Vorhersage: {prediction[0]:.4f}"
#     )

# y_test = X_test[:, 0] + 2 * X_test[:, 1]

# test_predictions = np.array([
#     model.forward(x)[0] for x in X_test
# ])

# test_mse = np.mean((test_predictions - y_test) ** 2)

# print(f"Test-MSE: {test_mse:.6f}")

# x = np.array([-4.0, -4.0])

# hidden_layer = model.layers[0]
# relu_layer = model.layers[1]

# z = hidden_layer.forward(x)
# a = relu_layer.forward(z)

# print("Hidden Z:", z)
# print("Nach ReLU:", a)
# print("Vorhersage:", model.forward(x))

# x = np.array([-4.0, -4.0])
# target = np.array([-12.0])

# prediction = model.forward(x)
# grad_loss = 2 * (prediction - target)

# model.backward(grad_loss)

# print("Gradient erste Dense Layer:")
# print(model.layers[0].dW)

print(f"Validation-MSE: {val_loss:.6f}")

test_predictions = np.array([
    model.forward(x) for x in X_test
])

test_mse = np.mean((test_predictions - y_test) ** 2)

print(f"Test-MSE: {test_mse:.6f}")