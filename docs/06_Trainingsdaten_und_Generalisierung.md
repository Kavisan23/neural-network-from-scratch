Wie bringen wir einem neuronalen Netzwerk bei, einen allgemeinen mathematischen Zusammenhang zu lernen, statt nur ein einzelnes Beispiel nahezu perfekt zu reproduzieren?

## 6.1 Warum benötigen wir mehrere Trainingsbeispiele?

In Kapitel 5 haben wir unser neuronales Netzwerk mit einem einzigen Trainingsbeispiel trainiert. Dabei konnten wir zeigen, dass die Gewichte und Bias-Werte mithilfe von Backpropagation und Gradient Descent angepasst werden können.

Ein einzelnes Trainingsbeispiel reicht jedoch nicht aus, um einen allgemeinen mathematischen Zusammenhang eindeutig zu bestimmen.

Betrachten wir beispielsweise den Punkt:

$$
x=2,\qquad y=4
$$

Sowohl die Funktion

$$
f(x)=2x
$$

als auch

$$
g(x)=x^2
$$

liefern für diese Eingabe denselben Wert:

$$
f(2)=g(2)=4
$$

Erst durch zusätzliche Beispiele lassen sich diese möglichen Zusammenhänge besser unterscheiden.

> [!TIP]
> **Erkenntnis**
> Ein neuronales Netzwerk soll nicht nur einzelne Eingaben und Zielwerte reproduzieren, sondern einen Zusammenhang erlernen, der auch auf bisher unbekannte Eingaben übertragbar ist.

## 6.2 Unser Datensatz

Für dieses Kapitel verwenden wir die lineare Funktion:

$$
y=2x+1
$$

Daraus erstellen wir sechs Datenpunkte:

| Eingabe $x$ | Zielwert $y$ |
|---:|---:|
| -2 | -3 |
| -1 | -1 |
| 0 | 1 |
| 1 | 3 |
| 2 | 5 |
| 3 | 7 |

Den Datensatz teilen wir bewusst in Trainings- und Testdaten auf.

**Trainingsdaten:**

$$
X_{\text{train}}=
\begin{bmatrix}
-2 & -1 & 1 & 2
\end{bmatrix}
$$

$$
y_{\text{train}}=
\begin{bmatrix}
-3 & -1 & 3 & 5
\end{bmatrix}
$$

**Testdaten:**

$$
X_{\text{test}}=
\begin{bmatrix}
0 & 3
\end{bmatrix}
$$

$$
y_{\text{test}}=
\begin{bmatrix}
1 & 7
\end{bmatrix}
$$

Die Testdaten werden während des Trainings nicht verwendet.

Mit dieser Aufteilung können wir zwei verschiedene Situationen untersuchen:

- **Interpolation:** Eine Vorhersage innerhalb des durch die Trainingsdaten abgedeckten Eingabebereichs, hier $x=0$.
- **Extrapolation:** Eine Vorhersage ausserhalb dieses Bereichs, hier $x=3$.

> [!TIP]
> **Erkenntnis**
> Trainingsdaten dienen dem Lernen der Parameter. Testdaten dienen dazu, das fertig trainierte Netzwerk auf unbekannten Beispielen zu beurteilen.

## 6.3 Netzwerkarchitektur

Wir verwenden ein kleines Feedforward Neural Network:

$$
1 \rightarrow 3 \rightarrow 1
$$

Das Netzwerk besteht aus:

- einem Eingabeneuron,
- drei Neuronen in der versteckten Schicht,
- einem Ausgabeneuron.

Die versteckte Schicht verwendet die ReLU-Aktivierungsfunktion:

$$
\operatorname{ReLU}(z)=\max(0,z)
$$

Für die Ausgabeschicht verwenden wir eine lineare Aktivierung:

$$
f(z)=z
$$

Ihre Ableitung lautet:

$$
f'(z)=1
$$

Eine lineare Ausgabeschicht ist für unsere Regressionsaufgabe sinnvoll, da die Zielwerte sowohl positiv als auch negativ sein können.

Die anfänglichen Parameter lauten:

$$
W^{(1)}=
\begin{bmatrix}
0.5\\
-0.3\\
0.6
\end{bmatrix},
\qquad
b^{(1)}=
\begin{bmatrix}
0\\
0\\
0
\end{bmatrix}
$$

$$
W^{(2)}=
\begin{bmatrix}
0.4 & -0.2 & 0.6
\end{bmatrix},
\qquad
b^{(2)}=0
$$

Der Forward Pass wird berechnet durch:

$$
z^{(1)}=W^{(1)}x+b^{(1)}
$$

$$
a^{(1)}=\operatorname{ReLU}(z^{(1)})
$$

$$
z^{(2)}=W^{(2)}a^{(1)}+b^{(2)}
$$

$$
\hat y=z^{(2)}
$$

> [!TIP]
> **Erkenntnis**
> Die ReLU-Schicht ermöglicht nichtlineare Zusammenhänge. Die lineare Ausgabeschicht schränkt den Wertebereich unserer Vorhersagen nicht auf positive Zahlen ein.

## 6.4 Loss-Funktion für mehrere Beispiele

Bisher haben wir den Loss für ein einzelnes Trainingsbeispiel berechnet. Bei mehreren Beispielen möchten wir die Vorhersagefehler gemeinsam bewerten.

Dazu verwenden wir den Mean Squared Error (MSE):

$$
L=\frac{1}{N}\sum_{i=1}^{N}(\hat y_i-y_i)^2
$$

Dabei bezeichnet:

- $N$ die Anzahl Trainingsbeispiele,
- $\hat y_i$ die Vorhersage,
- $y_i$ den tatsächlichen Zielwert.

Vor dem Training liefert unser Netzwerk folgende Vorhersagen:

| $x$ | Zielwert $y$ | Vorhersage $\hat y$ |
|---:|---:|---:|
| -2 | -3 | -0.12 |
| -1 | -1 | -0.06 |
| 1 | 3 | 0.56 |
| 2 | 5 | 1.12 |

Damit ergibt sich:

$$
L=\frac{1}{4}\left[
(-0.12+3)^2+
(-0.06+1)^2+
(0.56-3)^2+
(1.12-5)^2
\right]
$$

$$
\boxed{L=7.5465}
$$

Dieser Wert dient als Ausgangspunkt für unser Training.

> [!TIP]
> **Erkenntnis**
> Der MSE fasst die quadrierten Vorhersagefehler aller Trainingsbeispiele zu einem gemeinsamen Wert zusammen.

## 6.5 Full-Batch-Gradient-Descent

Beim Full-Batch-Gradient-Descent werden für jede Parameteraktualisierung sämtliche Trainingsbeispiele berücksichtigt.

Wir berechnen zuerst den gemeinsamen Loss und anschliessend die Gradienten dieses Loss bezüglich der Gewichte und Bias-Werte.

Für den MSE lautet die Ableitung nach der Vorhersage eines einzelnen Beispiels:

$$
\frac{\partial L}{\partial \hat y_i}
=
\frac{2}{N}(\hat y_i-y_i)
$$

Bei unseren vier Trainingsbeispielen gilt:

$$
\frac{\partial L}{\partial \hat y_i}
=
\frac{2}{4}(\hat y_i-y_i)
$$

Mit den ursprünglichen Vorhersagen erhalten wir:

$$
\frac{\partial L}{\partial \hat y}=
\begin{bmatrix}
1.44 & 0.47 & -1.22 & -1.94
\end{bmatrix}
$$

Für jedes Trainingsbeispiel berechnen wir mithilfe von Backpropagation die Gradienten aller Parameter.

Die Gradienten werden über die Trainingsbeispiele aufsummiert:

$$
\frac{\partial L}{\partial W^{(l)}}
=
\sum_{i=1}^{N}
\frac{\partial L_i}{\partial W^{(l)}}
$$

Dabei verstehen wir $L_i=\frac{1}{N}(\hat y_i-y_i)^2$ als Beitrag des Beispiels $i$ zum gesamten Loss.

Der Faktor $\frac{1}{N}$ ist somit bereits in den Ableitungen enthalten. Wir dürfen die aufsummierten Gradienten nicht nochmals durch $N$ teilen.

Für unseren ersten vollständigen Batch haben wir folgende Gradienten berechnet:

$$
\frac{\partial L}{\partial W^{(1)}}=
\begin{bmatrix}
-2.04\\
0.67\\
-3.06
\end{bmatrix}
$$

$$
\frac{\partial L}{\partial b^{(1)}}=
\begin{bmatrix}
-1.264\\
-0.382\\
-1.896
\end{bmatrix}
$$

$$
\frac{\partial L}{\partial W^{(2)}}=
\begin{bmatrix}
-2.55 & 1.005 & -3.06
\end{bmatrix}
$$

$$
\frac{\partial L}{\partial b^{(2)}}=-1.25
$$

Danach aktualisieren wir die Parameter mit Gradient Descent:

$$
W_{\text{neu}}=W_{\text{alt}}-\eta\frac{\partial L}{\partial W}
$$

$$
b_{\text{neu}}=b_{\text{alt}}-\eta\frac{\partial L}{\partial b}
$$

Unsere Lernrate beträgt:

$$
\eta=0.01
$$

Nach der ersten Parameteraktualisierung sinkt der Trainings-Loss von:

$$
7.5465 \rightarrow 7.1658777
$$

> [!TIP]
> **Erkenntnis**
> Beim Full-Batch-Verfahren werden die Gradienten aller Trainingsbeispiele berücksichtigt, bevor die Parameter einmal aktualisiert werden.

## 6.6 Training über mehrere Epochen

Eine Epoche bezeichnet einen vollständigen Durchlauf durch sämtliche Trainingsbeispiele.

Unser Trainingsablauf besteht in jeder Epoche aus vier Schritten:

1. Forward Pass für alle Trainingsbeispiele.
2. Gemeinsamen Trainings-Loss berechnen.
3. Backpropagation und Gradientenberechnung für alle Beispiele.
4. Gewichte und Bias-Werte einmal aktualisieren.

Da sich die Gewichte nach jeder Epoche verändern, müssen die Gradienten in der nächsten Epoche neu berechnet werden.

Wir trainieren unser Netzwerk mit folgenden Einstellungen:

| Einstellung | Wert |
|---|---|
| Trainingsbeispiele | 4 |
| Versteckte Neuronen | 3 |
| Aktivierung versteckte Schicht | ReLU |
| Ausgabefunktion | Linear |
| Loss-Funktion | MSE |
| Optimierungsverfahren | Full-Batch-Gradient-Descent |
| Lernrate | 0.01 |
| Epochen | 100 |
| Parameteraktualisierungen | 100 |

Die zentrale Trainingsschleife in Python:

```python
for epoch in range(epochs):
    predictions = []

    # Forward Pass
    for x_value in X_train:
        x = np.array([x_value])

        z1 = W1 @ x + b1
        a1 = relu(z1)

        z2 = W2 @ a1 + b2
        predictions.append(z2[0])

    predictions = np.array(predictions)
    loss = np.mean((predictions - y_train) ** 2)

    # Gradient des gemeinsamen MSE
    loss_gradients = (
        2 / len(y_train)
    ) * (predictions - y_train)

    total_dW1 = np.zeros_like(W1)
    total_db1 = np.zeros_like(b1)
    total_dW2 = np.zeros_like(W2)
    total_db2 = np.zeros_like(b2)

    # Backpropagation für jedes Trainingsbeispiel
    for x_value, loss_gradient in zip(
        X_train, loss_gradients
    ):
        x = np.array([x_value])

        z1 = W1 @ x + b1
        a1 = relu(z1)

        # Ausgabeschicht: lineare Ableitung = 1
        delta2 = np.array([loss_gradient])

        total_dW2 += np.outer(delta2, a1)
        total_db2 += delta2

        # Versteckte ReLU-Schicht
        dL_da1 = W2.T @ delta2
        delta1 = dL_da1 * relu_derivative(z1)

        total_dW1 += np.outer(delta1, x)
        total_db1 += delta1

    # Genau eine Aktualisierung pro Epoche
    W1 -= learning_rate * total_dW1
    b1 -= learning_rate * total_db1

    W2 -= learning_rate * total_dW2
    b2 -= learning_rate * total_db2

    if (epoch + 1) % 10 == 0:
        print(f"Epoche {epoch + 1}: Loss = {loss:.6f}")
```

Hierbei ist wichtig, dass `W1`, `b1`, `W2` und `b2` erst nach der vollständigen Berechnung sämtlicher Batch-Gradienten aktualisiert werden.

### Trainingsergebnisse

| Epoche | Trainings-MSE |
|---:|---:|
| Ausgangswert | 7.546500 |
| 10 | 2.242776 |
| 20 | 0.174028 |
| 30 | 0.129181 |
| 40 | 0.118242 |
| 50 | 0.106864 |
| 60 | 0.096227 |
| 70 | 0.086420 |
| 80 | 0.077412 |
| 90 | 0.069163 |
| 100 | 0.061630 |

Der Loss sinkt über die 100 Epochen erheblich. Anfangs verbessert sich das Netzwerk besonders stark, später verlangsamt sich der Rückgang.

Eine technische Besonderheit unserer Implementierung: Der ausgegebene Loss wird vor der Parameteraktualisierung der jeweiligen Epoche berechnet. Der Wert für Epoche 100 ist deshalb noch nicht der Loss mit den endgültigen Gewichten nach der hundertsten Aktualisierung.

> [!TIP]
> **Erkenntnis**
> Unser Netzwerk lernt durch wiederholte Forward- und Backward-Passes, seine Trainingsvorhersagen schrittweise zu verbessern.

## 6.7 Generalisierung: Interpolation und Extrapolation

Ein niedriger Trainings-Loss bedeutet nicht automatisch, dass das Netzwerk auch auf unbekannte Eingaben gute Vorhersagen liefert.

Deshalb verwenden wir nach Abschluss des Trainings unsere beiden zurückgehaltenen Testbeispiele.

### Interpolation

Für die Eingabe $x=0$ gilt:

$$
y=2(0)+1=1
$$

Unser Netzwerk liefert:

$$
\hat y=0.7153
$$

Der absolute Fehler beträgt:

$$
|0.7153-1|=0.2847
$$

### Extrapolation

Für die Eingabe $x=3$ gilt:

$$
y=2(3)+1=7
$$

Unser Netzwerk liefert:

$$
\hat y=7.2351
$$

Der absolute Fehler beträgt:

$$
|7.2351-7|=0.2351
$$

### Vergleich der Vorhersagen

| Testeingabe | Zielwert | Vorhersage | Absoluter Fehler |
|---:|---:|---:|---:|
| 0 | 1 | 0.7153 | 0.2847 |
| 3 | 7 | 7.2351 | 0.2351 |

Aus den gerundeten Vorhersagen ergibt sich ein Test-MSE von ungefähr:

$$
L_{\text{test}}=
\frac{(0.7153-1)^2+(7.2351-7)^2}{2}
$$

$$
\boxed{L_{\text{test}}\approx 0.0682}
$$

Die beiden Vorhersagen liegen relativ nahe an ihren Zielwerten.

Bemerkenswert ist, dass die Extrapolation in diesem konkreten Experiment einen etwas kleineren absoluten Fehler aufweist als die Interpolation.

Daraus darf jedoch nicht geschlossen werden, dass Extrapolation grundsätzlich einfacher oder zuverlässiger ist.

> [!TIP]
> **Erkenntnis**
> Das Netzwerk zeigt auf zwei unbekannten Eingaben erste Hinweise auf Generalisierung. Zwei Testbeispiele reichen aber nicht aus, um seine allgemeine Vorhersagefähigkeit zuverlässig zu beurteilen.

## 6.8 Training, Validation und Test

Für eine methodisch saubere Modellentwicklung unterscheiden wir drei Datensätze.

### Training

Der Trainingsdatensatz dient zur Anpassung der Modellparameter:

$$
W,\ b
$$

Die Fehler der Trainingsbeispiele werden mittels Backpropagation und Gradient Descent zur Berechnung der Parameteraktualisierungen verwendet.

### Validation

Der Validierungsdatensatz dient zur Auswahl von Modell- und Trainingseinstellungen, beispielsweise:

- Netzwerkarchitektur,
- Anzahl Neuronen,
- Lernrate,
- Trainingsdauer.

Eine solche Auswahl erfolgt anhand der Validierungsleistung, nicht anhand der abschliessenden Testleistung.

### Test

Der Testdatensatz dient zur möglichst unabhängigen Bewertung des fertig entwickelten Modells.

Er soll nicht dazu verwendet werden, die Architektur oder Hyperparameter immer wieder anzupassen.

Andernfalls entsteht **Test-Set-Leakage**: Informationen aus dem Testdatensatz beeinflussen indirekt die Modellentwicklung.

Auch ohne direktes Training auf den Testdaten kann dadurch die Aussagekraft der abschliessenden Evaluation verloren gehen.

### Besonderheit unseres Experiments

Unser Datensatz umfasst nur sechs Beispiele. Wir haben deshalb bewusst lediglich einen Trainings- und einen Testdatensatz verwendet.

Ein zusätzliches Validierungsset hätte bei dieser kleinen Datenmenge nur eine sehr eingeschränkte Aussagekraft.

Zudem handelt es sich um einen künstlichen, exakt definierten mathematischen Zusammenhang. Für eine realistische Bewertung der Generalisierung wären deutlich umfangreichere und vielfältigere Daten notwendig.

> [!TIP]
> **Erkenntnis**
> Eine unabhängige Evaluation setzt voraus, dass Testdaten nicht zur wiederholten Modelloptimierung verwendet werden. Ein kleiner Testdatensatz begrenzt zusätzlich die Belastbarkeit der Ergebnisse.

## 6.9 Zusammenfassung und Erkenntnisse

In Kapitel 6 haben wir unser bisheriges neuronales Netzwerk vom Training mit einem einzelnen Beispiel auf das Training mit mehreren Beispielen erweitert.

**Was wir implementiert haben:**

- Einen Datensatz auf Grundlage der Funktion $y=2x+1$ erstellt.
- Trainings- und Testdaten getrennt.
- Ein Netzwerk mit der Architektur $1\rightarrow3\rightarrow1$ verwendet.
- ReLU in der versteckten Schicht und eine lineare Ausgabeschicht eingesetzt.
- Den MSE über mehrere Trainingsbeispiele berechnet.
- Die Gradienten aller Trainingsbeispiele mittels Backpropagation aufsummiert.
- Full-Batch-Gradient-Descent implementiert.
- Das Netzwerk über 100 Epochen trainiert.
- Unbekannte Eingaben mittels Interpolation und Extrapolation getestet.

**Zentrale mathematische Erkenntnisse:**

1. Der MSE berücksichtigt die Vorhersagefehler aller Trainingsbeispiele.
2. Seine Ableitung enthält beim Full-Batch-Training den Faktor $\frac{1}{N}$.
3. Pro Epoche wird in unserem Full-Batch-Verfahren genau eine Parameteraktualisierung durchgeführt.
4. Nach jeder Parameteraktualisierung müssen die Gradienten neu berechnet werden.
5. Ein sinkender Trainings-Loss zeigt eine Verbesserung auf den Trainingsdaten, beweist jedoch keine zuverlässige Generalisierung.

**Unsere tatsächlichen Ergebnisse:**

Der anfängliche Trainings-MSE sank von $7.5465$ auf einen zuletzt ausgegebenen Wert von $0.061630$.

Für die beiden unbekannten Eingaben erhielten wir:

$$
\hat y(0)=0.7153
$$

$$
\hat y(3)=7.2351
$$

Der Test-MSE betrug ungefähr $0.0682$.

Die Ergebnisse zeigen, dass unser selbst implementiertes Netzwerk erfolgreich trainiert werden kann und auf den beiden Testpunkten plausible Vorhersagen liefert.

> [!IMPORTANT]
> **Die wichtigste Erkenntnis aus Kapitel 6**
> Ein neuronales Netzwerk kann seine Trainingsfehler deutlich reduzieren, ohne dass damit automatisch bewiesen wäre, dass es den zugrunde liegenden Zusammenhang zuverlässig generalisiert.
>
> Um Generalisierung fundiert zu beurteilen, benötigen wir geeignete, ausreichend umfangreiche und unabhängig ausgewertete Daten.