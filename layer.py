import numpy as np

# Zwei Eingaben
x = np.array([0.8, 0.3])

# Drei Neuronen mit jeweils zwei Gewichten
W = np.array([
    [0.5, -0.4],
    [0.2,  0.7],
    [-0.3, 0.6]
])

# Gewichtete Summen aller Neuronen
s = W @ x

print("Gewichtsmatrix:", W.shape)
print("Eingabevektor:", x.shape)
print("Gewichtete Summen:", s)


# Ein Bias pro Neuron
b = np.array([0.2, -0.1, 0.3])

# Gewichtete Summen inklusive Bias
z = W @ x + b

print("Bias-Vektor:", b.shape)
print("Ergebnis mit Bias:", z)


# Aktivierungsfunktion
def relu(z):
    return np.maximum(0, z)

# Forward Pass der gesamten Schicht
y = relu(z)

print("Output der Schicht:", y)
print("Output-Shape:", y.shape)


# Zweite Schicht: 2 Neuronen mit je 3 Eingaben
W2 = np.array([
    [0.4, -0.2, 0.6],
    [-0.3, 0.5, 0.2]
])

b2 = np.array([0.1, -0.1])

# Output der ersten Schicht als Input verwenden
z2 = W2 @ y + b2

print("Gewichtsmatrix Schicht 2:", W2.shape)
print("Bias-Vektor Schicht 2:", b2.shape)
print("Gewichtete Summe Schicht 2:", z2)

# Aktivierung der zweiten Schicht
y2 = relu(z2)

print("Output Schicht 2:", y2)
print("Output-Shape Schicht 2:", y2.shape)


def forward_layer(x, W, b):
    z = W @ x + b
    return relu(z)

y1 = forward_layer(x, W, b)
y2 = forward_layer(y1, W2, b2)

print("Output der ersten Schicht (funktional):", y1)
print("Output der zweiten Schicht (funktional):", y2)


# Dritte Schicht: 1 Neuron mit 2 Eingaben
W3 = np.array([[0.6, -0.2]])
b3 = np.array([0.1])

# Forward Pass durch die dritte Schicht
y3 = forward_layer(y2, W3, b3)

print("Output der dritten Schicht:", y3)
print("Output-Shape:", y3.shape)
