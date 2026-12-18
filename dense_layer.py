import numpy as np


class DenseLayer:
    def __init__(self, input_size, output_size):
        self.W = np.random.randn(output_size, input_size) * np.sqrt(2 / input_size)
        self.b = np.zeros(output_size)

    def forward(self, x):
        self.x = x
        self.z = self.W @ x + self.b
        return self.z

    def backward(self, grad_output):
        self.dW = np.outer(grad_output, self.x)
        self.db = grad_output.copy()

        grad_input = self.W.T @ grad_output

        return grad_input

    def update(self, learning_rate):
        self.W -= learning_rate * self.dW
        self.b -= learning_rate * self.db

class ReLU:
    def forward(self, z):
        self.z = z
        return np.maximum(0, z)

    def backward(self, grad_output):
        grad_input = grad_output * (self.z > 0)
        return grad_input

class NeuralNetwork:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x):
        output = x

        for layer in self.layers:
            output = layer.forward(output)
        return output

    def backward(self, grad_output):
        gradient = grad_output

        for layer in reversed(self.layers):
            gradient = layer.backward(gradient)

        return gradient

    def update(self, learning_rate):
        for layer in self.layers:
            if isinstance(layer, DenseLayer):
                layer.update(learning_rate)

# layer = DenseLayer(2, 3)
# activation = ReLU()

# layer.W = np.array([
#     [0.5, 0.2], 
#     [0.1, 0.4], 
#     [0.3, 0.6]
# ])

# layer.b = np.array([0.1, -3.0, 0.3])

# x = np.array([2.0, 4.0])

# z = layer.forward(x)
# a = activation.forward(z)

# print("Vor ReLU:", z)
# print("Nach ReLU:", a)

# output_layer = DenseLayer(3, 1)

# output_layer.W = np.array([[0.5, -0.2, 0.4]])
# output_layer.b = np.array([-1.0])

# prediction = output_layer.forward(a)

# print("Vorhersage:", prediction)

# network = [
#     layer,
#     activation,
#     output_layer
# ]

# output = x

# for component in network:
#     output = component.forward(output)
#     print(type(component).__name__, ",", output)

# print("Automatische Vorhersage:", output)

# model = NeuralNetwork([
#     layer,
#     activation,
#     output_layer
# ])

# prediction = model.forward(x)

# print("NeuralNetwork-Vorhersage:", prediction)

# grad_output = np.array([0.5, -0.4, 0.2])

# grad_input = activation.backward(grad_output)

# print("ReLU Backward:", grad_input)

# grad_output = np.array([2.0])

# grad_input = output_layer.backward(grad_output)

# print("dW:", output_layer.dW)
# print("db:", output_layer.db)
# print("grad_input:", grad_input)

# grad_after_relu = activation.backward(grad_input)

# print("Gradient nach ReLU Backward:", grad_after_relu)

# grad_after_relu = activation.backward(grad_input)

# grad_at_input = layer.backward(grad_after_relu)

# print("Hidden Layer dW:")
# print(layer.dW)

# print("Hidden Layer db:", layer.db)
# print("Gradient zur Eingabe:", grad_at_input)

# model.forward(x)

# grad_output = np.array([2.0])
# grad_input = model.backward(grad_output)

# print("Automatischer Backward Pass:", grad_input)

# print("Hidden dW:")
# print(layer.dW)

# print("Hidden db:", layer.db)

# print("Output dW:")
# print(output_layer.dW)

# print("Output db:", output_layer.db)

# print("Gewicht vorher:", output_layer.W[0, 0])

# # output_layer.update(0.01)

# print("Gewicht nachher:", output_layer.W[0, 0])

# model.forward(x)
# model.backward(np.array([2.0]))

# print("Hidden W vorher:", layer.W[0, 0])
# print("Output W vorher:", output_layer.W[0, 0])

# model.update(0.01)

# print("Hidden W nachher:", layer.W[0, 0])
# print("Output W nachher:", output_layer.W[0, 0])

# # Ein Trainingsbeispiel
# target = np.array([2.0])

# # 1. Forward Pass
# prediction = model.forward(x)

# # 2. Loss berechnen
# loss = np.mean((prediction - target) ** 2)

# # 3. Loss-Gradient berechnen
# grad_loss = (2 / prediction.size) * (prediction - target)

# print("Vorhersage:", prediction)
# print("Zielwert:", target)
# print("Loss:", loss)
# print("Loss-Gradient:", grad_loss)

# # 4. Backpropagation
# model.backward(grad_loss)

# # 5. Parameter aktualisieren
# model.update(0.01)

# # 6. Neue Vorhersage und neuen Loss berechnen
# new_prediction = model.forward(x)
# new_loss = np.mean((new_prediction - target) ** 2)

# print("Loss vorher:", loss)
# print("Loss nachher:", new_loss)