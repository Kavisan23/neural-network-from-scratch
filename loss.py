import numpy as np

# Vorhersage unseres neuronalen Netzes
y_pred = 0.3292

# Gewünschter Zielwert
y_true = 0.8

# Quadratischer Fehler
squared_error = (y_pred - y_true) ** 2

print("Quadratischer Fehler:", squared_error)

# Drei Vorhersagen und ihre Zielwerte
y_pred = np.array([0.8, 0.9, 0.3])
y_true = np.array([1.0, 0.5, 0.2])

# Fehler für jedes Beispiel
errors = y_pred - y_true

# Fehler quadrieren
squared_errors = errors ** 2

print("Fehler:", errors)
print("Quadrierte Fehler:", squared_errors)

mse = np.mean(squared_errors)

print("Mean Squared Error:", mse)

def mse(y_true, y_pred):
    errors = y_pred - y_true
    squared_errors = errors ** 2
    return np.mean(squared_errors)

loss = mse(y_true, y_pred)

print("MSE (Funktion):", loss)

# Mean Absolute Error (MAE)
absolute_errors = np.abs(y_pred - y_true)
mae_value = np.mean(absolute_errors)

print("Absolute Fehler:", absolute_errors)
print("Mean Absolute Error:", mae_value)

def mae(y_true, y_pred):
    absolute_errors = np.abs(y_pred - y_true)
    return np.mean(absolute_errors)

loss_mae = mae(y_true, y_pred)

print("MAE (Funktion):", loss_mae)
