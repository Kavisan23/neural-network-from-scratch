import numpy as np

rng = np.random.default_rng(42)

X = rng.uniform(-5, 5, size=(1000, 2))

y = X[:, 0] + 2 * X[:, 1]
y = y.reshape(-1, 1)

# Indizes zufällig durchmischen
indices = rng.permutation(len(X))

# Eingaben und Zielwerte gemeinsam mischen
X = X[indices]
y = y[indices]

# Datensätze aufteilen
X_train = X[:700]
y_train = y[:700]

X_val = X[700:850]
y_val = y[700:850]

X_test = X[850:]
y_test = y[850:]

calculated_y = X_train[:, 0] + 2 * X_train[:, 1]

if __name__ == "__main__":
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Erste Eingabe:", X[0])
    print("Erster Zielwert:", y[0])

    print("Training:", X_train.shape, y_train.shape)
    print("Validation:", X_val.shape, y_val.shape)
    print("Test:", X_test.shape, y_test.shape)

    calculated_y = X_train[:, 0] + 2 * X_train[:, 1]
    print("Zuordnung korrekt:", np.allclose(calculated_y, y_train[:, 0]))