import numpy as np

# Eingaben
x = [0.8, 0.3]

# Gewichte
w = [0.5, -0.4]

# Gewichtete Summe
# weighted_sum = x[0] * w[0] + x[1] * w[1]
# Aktuell verwende ich 2 Eingaben, z. B. bei 100 Eingaben wäre es unpraktisch,jede Multiplikation einzeln zu schreiben.

# Eine allgemeinere Berechnung

weighted_sum = sum(x_i * w_i for x_i, w_i in zip(x, w))

print(weighted_sum)


# Eingaben und Gewichte als NumPy-Arrays
x_np = np.array(x)
w_np = np.array(w)

# Skalarprodukt berechnen
weighted_sum_np = np.dot(x_np, w_np)

print("Python:", weighted_sum)
print("NumPy:", weighted_sum_np)

# Mit NumPy lässt sich die gewichtete Summe direkt als Vektoroperation ausdrücken. Es ist nicht notwendig, die einzelnen Multiplikationen selbst zu programmieren.

print("Eingabevektor:", x_np)
print("Dimensionen (ndim):", x_np.ndim)
print("Form (shape):", x_np.shape)

matrix =np.array([
    [0.8, 0.3],
    [0.5, -0.4]
])
print(matrix.ndim)
print(matrix.shape)

row_vector = np.array([[0.8, 0.3]])

column_vector = np.array([
    [0.8],
    [0.3]
])

print("Zeilenvektor:", row_vector.shape)
print("Spaltenvektor:", column_vector.shape)

# shape = (Zeilen, Spalten)
# Erste Zahl: Wie viele Zeilen gibt es? Zweite Zahl: Wie viele Spalten gibt es?


# Jetzt verbinden wir die lineare Algebra mit dem künstlichen Neuron.
# Vom Skalarprodukt zur Matrixmultiplikation

# Zeilenvektor der Gewichte
w_row = np.array([[0.5, -0.4]])

#Spaltenvektor der Eingaben
x_col = np.array([[0.8], [0.3]])

# Matrixmultiplikation
result = w_row @ x_col      # @ steht für Matrixmultiplikation

print("Gewichte:", w_row.shape)
print("Eingaben:", x_col.shape)
print("Ergebnis:", result)
print("Ergebnis-Shape:", result.shape)

reverse_result = x_col @ w_row

print("Umgekehrtes Ergebnis:")
print(reverse_result)
print("Umgekehrtes Ergebnis-Shape:", reverse_result.shape)

# Die Reihenfolge der Matrixmultiplikation ist entscheidend.


# Bias
b = -0.50

# Gewichtete Summe inklusive Bias
z = w_row @ x_col + b

print("Ergebnis mit Bias", z)
print("Shape:", z.shape)


# Aktivierungsfunktion ReLU (Rectified Linear Unit)
def relu(z):
    return np.maximum(0, z)

# Output des Neurons 
y = relu(z)

print("Gewichtete Summe mit Bias:", z)
print("Output nach ReLU:", y)