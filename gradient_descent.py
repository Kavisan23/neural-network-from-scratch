
# Ein einzelnes Neuron ohne Aktivierungsfunktion
x = 2.0
w = 0.5
b = 0.1

# Zielwert und Lernrate
y_true = 1.5
learning_rate = 0.01


# Training über 100 Schritte
for step in range(100):
    # Forward Pass
    y_pred = w * x + b

    # Loss berechnen
    loss = (y_pred - y_true) ** 2

    # Gradienten berechnen
    gradient_w = 2 * (y_pred - y_true) * x
    gradient_b = 2 * (y_pred - y_true)

    # Parameter aktualisieren
    w = w - learning_rate * gradient_w
    b = b - learning_rate * gradient_b

    print(f"Schritt {step + 1}: Loss = {loss:.12f}")

