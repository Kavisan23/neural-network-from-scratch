
import numpy as np

# Eingaben
x = np.array([0.8, 0.3])

# Gewichte
w = np.array([0.5, -0.4])

# Bias
b = 0.2

# Gewichtete Summe inklusive Bias
z = np.dot(w, x) + b

# Aktivierungsfunktion ReLU
def relu(z):
    return np.maximum(0, z)

# Output des Neurons
y = relu(z)

print("z:", z)
print("y:", y)

# Mein erster Neuron. Das erste Neuron kann nun Ausgaben berechnen, aber noch nicht lernen. Training und Backpropagation kommen später.