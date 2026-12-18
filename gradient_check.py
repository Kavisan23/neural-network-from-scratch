import numpy as np
from dense_layer import DenseLayer, ReLU, NeuralNetwork

np.random.seed(42)

model = NeuralNetwork([
    DenseLayer(2, 3),
    ReLU(),
    DenseLayer(3, 1)
])

x = np.array([-2.0, -3.0])
target = np.array([-8.0])

prediction = model.forward(x)
loss = np.mean((prediction - target) ** 2)

print("Vorhersage:", prediction)
print("Loss:", loss)

grad_loss = 2 * (prediction - target)

model.backward(grad_loss)

print("Analytischer Gradient:", model.layers[0].dW[0, 0])

epsilon = 1e-5

layer = model.layers[0]
analytical_gradients = layer.dW.copy()

for i in range(layer.W.shape[0]):
    for j in range(layer.W.shape[1]):
        original_weight = layer.W[i, j]

        layer.W[i, j] = original_weight + epsilon
        loss_plus = np.mean((model.forward(x) - target) ** 2)

        layer.W[i, j] = original_weight - epsilon
        loss_minus = np.mean((model.forward(x) - target) ** 2)

        layer.W[i, j] = original_weight

        numerical_gradient = (loss_plus - loss_minus) / (2 * epsilon)
        analytical_gradient = analytical_gradients[i, j]

        difference = abs(analytical_gradient - numerical_gradient)

        print(
            f"W[{i},{j}]: Abweichung = {difference:.2e}, "
            f"Bestanden = {difference < 1e-6}"
        )

analytical_bias_gradients = layer.db.copy()

for i in range(layer.b.shape[0]):
    original_bias = layer.b[i]

    layer.b[i] = original_bias + epsilon
    loss_plus = np.mean((model.forward(x) - target) ** 2)

    layer.b[i] = original_bias - epsilon
    loss_minus = np.mean((model.forward(x) - target) ** 2)

    layer.b[i] = original_bias

    numerical_gradient = (loss_plus - loss_minus) / (2 * epsilon)
    analytical_gradient = analytical_bias_gradients[i]

    difference = abs(analytical_gradient - numerical_gradient)

    print(
        f"b[{i}]: Abweichung = {difference:.2e}, "
        f"Bestanden = {difference < 1e-6}"
    )

output_layer = model.layers[2]
analytical_output_gradients = output_layer.dW.copy()

for i in range(output_layer.W.shape[0]):
    for j in range(output_layer.W.shape[1]):
        original_weight = output_layer.W[i, j]

        output_layer.W[i, j] = original_weight + epsilon
        loss_plus = np.mean((model.forward(x) - target) ** 2)

        output_layer.W[i, j] = original_weight - epsilon
        loss_minus = np.mean((model.forward(x) - target) ** 2)

        output_layer.W[i, j] = original_weight

        numerical_gradient = (loss_plus - loss_minus) / (2 * epsilon)
        analytical_gradient = analytical_output_gradients[i, j]

        difference = abs(analytical_gradient - numerical_gradient)

        print(
            f"Output W[{i},{j}]: Abweichung = {difference:.2e}, "
            f"Bestanden = {difference < 1e-6}"
        )

original_bias = output_layer.b[0]

output_layer.b[0] = original_bias + epsilon
loss_plus = np.mean((model.forward(x) - target) ** 2)

output_layer.b[0] = original_bias - epsilon
loss_minus = np.mean((model.forward(x) - target) ** 2)

output_layer.b[0] = original_bias

numerical_gradient = (loss_plus - loss_minus) / (2 * epsilon)
analytical_gradient = output_layer.db[0]

difference = abs(analytical_gradient - numerical_gradient)

print(
    f"Output b[0]: Abweichung = {difference:.2e}, "
    f"Bestanden = {difference < 1e-6}"
)

print("Hidden Z:", model.layers[0].z)
print("ReLU-Aktivierungen:", model.layers[1].forward(model.layers[0].z))

print("\nZweite Testeingabe:")

x2 = np.array([-2.0, -3.0])

z2 = model.layers[0].forward(x2)
a2 = model.layers[1].forward(z2)

print("Hidden Z:", z2)
print("Nach ReLU:", a2)