# Eingabe und Gewichte
x = 2.0
w1 = 0.5
w2 = 0.4

# Zielwert
y_true = 1.0

# Forward Pass
h = w1 * x
y_pred = w2 * h

# Quadratischer Fehler
loss = (y_pred - y_true) ** 2

print("Hidden-Wert:", h)
print("Vorhersage:", y_pred)
print("Loss:", loss)

# Backpropagation
dL_dy = 2 * (y_pred - y_true)

# Gradient des zweiten Gewichts
dL_dw2 = dL_dy * h

# Gradient des ersten Gewichts (Kettenregel)
dL_dh = dL_dy * w2
dL_dw1 = dL_dh * x

print("Gradient w2:", dL_dw2)
print("Gradient Hidden:", dL_dh)
print("Gradient w1:", dL_dw1)

# Gradient Descent
learning_rate = 0.1

w1 = w1 - learning_rate * dL_dw1
w2 = w2 - learning_rate * dL_dw2

# Neuer Forward Pass
h_new = w1 * x
y_pred_new = w2 * h_new
loss_new = (y_pred_new - y_true) ** 2

print("Neues Gewicht w1:", w1)
print("Neues Gewicht w2:", w2)
print("Neue Vorhersage:", y_pred_new)
print("Neuer Loss:", loss_new)
