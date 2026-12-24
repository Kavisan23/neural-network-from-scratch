In den bisherigen Kapiteln wurden die mathematischen und technischen Grundlagen künstlicher neuronaler Netze schrittweise erarbeitet.

Wir haben untersucht, wie einzelne Neuronen Ausgaben berechnen, wie mehrere Schichten miteinander verbunden werden, wie sich der Vorhersagefehler messen lässt und wie Gewichte und Bias-Werte durch Backpropagation und Gradient Descent angepasst werden.

In Kapitel 7 wurde anschliessend analysiert, welchen Einfluss Lernrate, Gewichtsinitialisierung und Trainingsverfahren auf die Optimierung besitzen.

Bisher wurden viele dieser Komponenten in einzelnen Experimenten untersucht.

**Das Ziel dieses Abschlusskapitels ist es, die entwickelten Komponenten zu einem modularen neuronalen Netzwerk zusammenzuführen, auf einem grösseren Datensatz zu trainieren und die korrekte Funktionsweise der Implementierung systematisch zu überprüfen.**

---

## 8.1 Warum benötigen wir eine modulare Netzwerkarchitektur?

In den bisherigen Experimenten haben wir Gewichte, Bias-Werte und Zwischenberechnungen teilweise direkt im Trainingsskript verwaltet.

Für kleine Experimente ist dieser Ansatz ausreichend. Sobald ein Netzwerk jedoch mehrere Schichten besitzt, werden die Berechnungen zunehmend unübersichtlich.

Jede vollständig verbundene Schicht benötigt grundsätzlich dieselben Operationen:

1. Gewichte und Bias-Werte verwalten.
2. Eine Vorwärtsberechnung durchführen.
3. Gradienten für Gewichte, Biases und Eingaben berechnen.
4. Die Parameter mithilfe eines Optimierungsverfahrens aktualisieren.

Statt diese Operationen für jede Schicht erneut zu programmieren, können wir sie in einer wiederverwendbaren Klasse zusammenfassen.

### Die Klasse DenseLayer

Eine vollständig verbundene Schicht berechnet:

$$
\boxed{\mathbf z=W\mathbf x+\mathbf b}
$$

Dabei gilt:

- $\mathbf x$: Eingabevektor der Schicht
- $W$: Gewichtsmatrix
- $\mathbf b$: Bias-Vektor
- $\mathbf z$: Ausgabe vor der Aktivierungsfunktion

Unsere Python-Implementierung:

```python
class DenseLayer:
    def __init__(self, input_size, output_size):
        self.W = np.random.randn(
            output_size, input_size
        ) * np.sqrt(2 / input_size)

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
```

Die Klasse enthält damit sowohl die Vorwärtsberechnung als auch die Berechnung und Aktualisierung der Gradienten.

Wichtig ist, dass `backward()` die Gewichte noch nicht verändert. Erst `update()` führt die eigentliche Parameteraktualisierung durch.

### Die Klasse ReLU

Die Aktivierungsfunktion wird als eigenständige Komponente implementiert:

```python
class ReLU:
    def forward(self, z):
        self.z = z
        return np.maximum(0, z)

    def backward(self, grad_output):
        return grad_output * (self.z > 0)
```

Für die Vorwärtsberechnung gilt:

$$
\operatorname{ReLU}(z)=\max(0,z)
$$

Die Ableitung lautet für Werte ausserhalb von null:

$$
\operatorname{ReLU}'(z)=
\begin{cases}
1 & z>0\\
0 & z<0
\end{cases}
$$

An der Stelle $z=0$ ist ReLU mathematisch nicht differenzierbar. Unsere Implementierung verwendet dort den Wert null.

### Die Klasse NeuralNetwork

Die einzelnen Komponenten werden durch eine übergeordnete Klasse miteinander verbunden:

```python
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
```

Die Reihenfolge der Verarbeitung ist entscheidend.

Beim Forward Pass werden die Komponenten in der definierten Reihenfolge ausgeführt.

Beim Backward Pass müssen wir sie dagegen in umgekehrter Reihenfolge durchlaufen.

Dadurch wird der Gradient vom Output schrittweise bis zur ersten Schicht zurückgeführt.

**Erkenntnis:** Durch die Trennung von Dense Layers, Aktivierungsfunktionen und Netzwerksteuerung entsteht eine modulare Architektur. Die mathematischen Operationen bleiben dieselben, können jedoch unabhängig voneinander implementiert und überprüft werden.

---

## 8.2 Unser vollständiges neuronales Netzwerk

Wir verwenden folgende Architektur:

$$
\boxed{2\rightarrow3\rightarrow1}
$$

Das Netzwerk besteht aus:

- zwei Eingabewerten,
- einer versteckten Schicht mit drei Neuronen,
- einer ReLU-Aktivierungsfunktion,
- einem Ausgabeneuron mit linearer Ausgabe.

Die Erstellung erfolgt durch:

```python
hidden = DenseLayer(2, 3)
activation = ReLU()
output = DenseLayer(3, 1)

model = NeuralNetwork([
    hidden,
    activation,
    output
])
```

### Anzahl trainierbarer Parameter

Die erste Dense Layer besitzt die Gewichtsmatrix:

$$
W^{(1)}\in\mathbb R^{3\times2}
$$

Daraus ergeben sich sechs Gewichte und drei Bias-Werte.

Die Output Layer besitzt:

$$
W^{(2)}\in\mathbb R^{1\times3}
$$

Damit kommen drei weitere Gewichte und ein Bias hinzu.

| Schicht | Gewichte | Biases | Gesamt |
|---|---:|---:|---:|
| Hidden Layer | 6 | 3 | 9 |
| Output Layer | 3 | 1 | 4 |
| **Gesamt** | **9** | **4** | **13** |

Die ReLU-Aktivierung besitzt keine trainierbaren Parameter.

Das gesamte Netzwerk enthält somit 13 trainierbare Parameter.

**Erkenntnis:** Ein neuronales Netzwerk benötigt nicht zwingend viele Neuronen, um einen vollständigen Trainingsprozess abzubilden. Auch mit einer kleinen Architektur lassen sich Forward Propagation, Backpropagation, Parameteroptimierung und Evaluation untersuchen.

---

## 8.3 Einen grösseren Datensatz erstellen

In Kapitel 6 haben wir mit wenigen Trainingsbeispielen gearbeitet.

Für unser vollständiges Netzwerk verwenden wir einen grösseren Datensatz mit 1'000 Beispielen.

Die zugrunde liegende Funktion lautet:

$$
\boxed{y=x_1+2x_2}
$$

Jedes Beispiel besteht aus zwei Eingabewerten und einem Zielwert.

### Datensatz mit NumPy erzeugen

```python
rng = np.random.default_rng(42)

X = rng.uniform(-5, 5, size=(1000, 2))

y = (X[:, 0] + 2 * X[:, 1]).reshape(-1, 1)
```

Die Eingabewerte werden gleichverteilt aus dem Bereich $[-5,5)$ gezogen.

Aus jedem Eingabepaar wird anschliessend der entsprechende Zielwert berechnet.

Beispielsweise:

$$
x_1=2,\qquad x_2=3
$$

Dann ergibt sich:

$$
y=2+2\cdot3=\boxed{8}
$$

### Trainings-, Validierungs- und Testdaten

Vor der Aufteilung werden die Daten zufällig durchmischt.

Anschliessend teilen wir sie auf:

| Datensatz | Anzahl | Anteil |
|---|---:|---:|
| Training | 700 | 70 % |
| Validation | 150 | 15 % |
| Test | 150 | 15 % |
| **Gesamt** | **1'000** | **100 %** |

Die drei Datensätze erfüllen unterschiedliche Aufgaben.

**Training:** Die Gewichte und Bias-Werte werden anhand dieser Beispiele optimiert.

**Validation:** Damit beurteilen wir den Trainingsprozess und können Modelleinstellungen vergleichen.

**Test:** Der Testdatensatz dient der abschliessenden Beurteilung des fertig entwickelten Modells.

Eine wichtige Unterscheidung besteht darin, dass der Testdatensatz nicht für die wiederholte Auswahl von Lernrate, Architektur oder anderen Hyperparametern verwendet werden sollte.

Andernfalls kann sich die Modellentwicklung indirekt an die Testdaten anpassen.

> [!TIP]
> **Erkenntnis**
> Die Trennung von Training, Validation und Test ermöglicht eine aussagekräftigere Beurteilung des Netzwerks. Insbesondere der Testdatensatz sollte möglichst unabhängig von der Modellentwicklung bleiben.

---

## 8.4 Das vollständige Netzwerk trainieren

Der Trainingsablauf entspricht dem Prinzip aus Kapitel 5:

$$
\boxed{
\text{Forward Pass}
\rightarrow
\text{Loss}
\rightarrow
\text{Backpropagation}
\rightarrow
\text{Parameteraktualisierung}
}
$$

Diesen Vorgang wiederholen wir für jedes Trainingsbeispiel.

### Die Loss Function

Wir verwenden den Mean Squared Error:

$$
L=\frac{1}{N}\sum_{i=1}^{N}(\hat y_i-y_i)^2
$$

Für ein einzelnes Beispiel mit einem Ausgabewert gilt:

$$
L=(\hat y-y)^2
$$

Die Ableitung nach der Vorhersage lautet:

$$
\boxed{\frac{\partial L}{\partial\hat y}=2(\hat y-y)}
$$

### Training mit Stochastic Gradient Descent

Wir verwenden SGD mit einer Batch-Grösse von eins.

Das bedeutet, dass nach jedem Trainingsbeispiel eine Parameteraktualisierung erfolgt.

```python
learning_rate = 0.0001
epochs = 10

for epoch in range(epochs):
    for x, target in zip(X_train, y_train):

        prediction = model.forward(x)

        grad_loss = (
            2 / prediction.size
        ) * (prediction - target)

        model.backward(grad_loss)

        model.update(learning_rate)
```

Bei 700 Trainingsbeispielen führen wir pro Epoche 700 Parameteraktualisierungen durch.

Nach zehn Epochen ergibt das:

$$
700\cdot10=\boxed{7000}
$$

Parameteraktualisierungen.

Die Trainingsbeispiele werden in einer festen, zuvor zufällig erzeugten Reihenfolge verarbeitet.

Anders als beim Full-Batch-Verfahren aus Kapitel 6 werden die Gradienten nicht über sämtliche Beispiele gesammelt, bevor eine Aktualisierung erfolgt.

### Trainingsfehler nach jeder Epoche

Nach jeder Epoche berechnen wir den MSE über den gesamten Trainingsdatensatz.

```python
predictions = np.array([
    model.forward(x) for x in X_train
])

epoch_loss = np.mean(
    (predictions - y_train) ** 2
)
```

Damit können wir beobachten, wie sich die Vorhersagequalität während des Trainings entwickelt.

**Erkenntnis:** Der vollständige Trainingsprozess verbindet die zuvor separat implementierten Methoden. Beim SGD wird für jedes Trainingsbeispiel eine Vorhersage berechnet, der Gradient zurückpropagiert und anschliessend eine Parameteraktualisierung durchgeführt.

---

## 8.5 Trainingsprobleme und Gewichtsinitialisierung

Während unserer Experimente sind mehrere Schwierigkeiten aufgetreten.

Diese sind für das Verständnis des Trainings besonders aufschlussreich.

### Experiment 1: Eine zu hohe Lernrate

Anfangs verwendeten wir eine Lernrate von:

$$
\eta=0.01
$$

Mit dem grösseren Datensatz führte diese Einstellung zu instabilem Training und schliesslich zu ungültigen numerischen Werten (`NaN`).

Bei jeder SGD-Aktualisierung gilt:

$$
\theta_{\text{neu}} = \theta_{\text{alt}} - \eta\nabla_\theta L
$$

Wenn die Lernrate im Verhältnis zu den Gradienten zu gross ist, können die Parameter sehr grosse Änderungen erfahren.

Dadurch kann der Loss ansteigen, statt zu sinken.

Nach der Reduktion auf:

$$
\eta=0.0001
$$

konnten wir das Netzwerk stabil trainieren.

### Experiment 2: Ungünstige ReLU-Aktivierungen

Bei der ursprünglichen manuellen Initialisierung stellten wir fest, dass das Netzwerk bestimmte negative Eingaben nur unzureichend vorhersagte.

Für die Eingabe:

$$
\mathbf x=
\begin{bmatrix}
-4\\
-4
\end{bmatrix}
$$

lautet der tatsächliche Zielwert:

$$
y=-4+2(-4)=\boxed{-12}
$$

Unser damaliges Netzwerk lieferte jedoch ungefähr:

$$
\hat y=-3.0423
$$

Wir untersuchten daraufhin die Zwischenwerte der Hidden Layer:

```text
Hidden Z:
[-5.1867, -5.0000, -5.3807]

Nach ReLU:
[0, 0, 0]
```

Alle drei Neuronen waren für diese Eingabe inaktiv.

Da ReLU negative Werte auf null setzt, erhielt die Output Layer nur noch einen Nullvektor.

Ihre Vorhersage bestand dadurch ausschliesslich aus dem Output-Bias.

### Warum verschwinden dabei die Gradienten?

Für negative Zwischenwerte gilt:

$$
\operatorname{ReLU}'(z)=0
$$

Bei der Backpropagation werden die eingehenden Gradienten mit dieser Ableitung multipliziert.

Daraus folgt:

$$
\frac{\partial L}{\partial z} = \frac{\partial L}{\partial a} \odot \operatorname{ReLU}'(z)
$$

Sind sämtliche ReLU-Ableitungen null, entstehen in der ersten Dense Layer für dieses Beispiel ebenfalls keine Gewichtsgradienten.

Unsere Untersuchung bestätigte dies durch eine Gewichtgradientenmatrix mit lauter Nullen.

Das bedeutet allerdings nicht, dass die Neuronen dauerhaft inaktiv sein müssen. Andere Trainingsbeispiele können andere Aktivierungen und Gradienten erzeugen.

### Experiment 3: He-Initialisierung

In Kapitel 7 haben wir unterschiedliche Verfahren zur Gewichtsinitialisierung untersucht.

Für unser vollständiges Netzwerk entschieden wir uns für die He-Initialisierung.

Sie verwendet:

$$
\boxed{
W_{ij}\sim\mathcal N
\left(0,\frac{2}{n_{\text{in}}}\right)
}
$$

Dabei bezeichnet $n_{\text{in}}$ die Anzahl der Eingänge einer Schicht.

Die Implementierung lautet:

```python
self.W = np.random.randn(
    output_size, input_size
) * np.sqrt(2 / input_size)
```

Die Biases werden weiterhin mit null initialisiert.

Durch die zufälligen Gewichte starten die Neuronen mit unterschiedlichen Parametern. Die Skalierung berücksichtigt zugleich die Anzahl ihrer Eingänge.

### Reproduzierbarkeit

Ohne festen Zufallsstart können bei jedem Programmdurchlauf unterschiedliche Anfangsgewichte entstehen.

Dadurch würden auch die Trainingsverläufe voneinander abweichen.

Deshalb verwenden wir vor der Erstellung des Netzwerks:

```python
np.random.seed(42)
```

Das ermöglicht unter denselben Ausführungsbedingungen reproduzierbare Trainingsergebnisse.

### Vergleich unserer beiden Initialisierungen

| Initialisierung | Training-MSE | Validation-MSE |
|---|---:|---:|
| Manuell gewählte Gewichte | 9.277177 | 8.152952 |
| He-Initialisierung | 0.036443 | 0.039623 |

Die neue Initialisierung lieferte in unserem Experiment deutlich bessere Ergebnisse.

Bei der Eingabe `[-4, -4]` erhielten wir nach dem Training mit He-Initialisierung eine Vorhersage von ungefähr `-11.71` statt `-3.04`.

Allerdings wurden nur zwei konkrete Startkonfigurationen miteinander verglichen. Daraus folgt nicht, dass He-Initialisierung für jeden möglichen Zufallsstart automatisch bessere Ergebnisse garantiert.

> [!TIP]
> **Erkenntnis**
> Die Gewichtsinitialisierung beeinflusst nicht nur die Ausgangswerte eines Netzwerks, sondern auch den Aktivierungs- und Gradientenfluss während des Trainings. Eine geeignete Initialisierung kann die Optimierung deutlich erleichtern, ersetzt jedoch keine korrekte Lernrate und keine zuverlässige Evaluation.

---

## 8.6 Trainingsergebnisse und Generalisierung

Mit He-Initialisierung, einer Lernrate von `0.0001` und zehn Epochen erhielten wir folgende Trainingswerte:

| Epoche | Training-MSE |
|---|---:|
| 1 | 5.331548 |
| 2 | 0.180750 |
| 3 | 0.074554 |
| 4 | 0.064462 |
| 5 | 0.057761 |
| 6 | 0.052187 |
| 7 | 0.047387 |
| 8 | 0.043250 |
| 9 | 0.039633 |
| 10 | 0.036443 |

Der Trainings-MSE sank bereits während der ersten beiden Epochen stark.

Danach wurde die Verbesserung langsamer, setzte sich jedoch über alle zehn Epochen fort.

### Validation und Test

Nach dem Training wurde das Netzwerk auf den beiden unabhängigen Datensätzen ausgewertet.

| Datensatz | MSE |
|---|---:|
| Training | 0.036443 |
| Validation | 0.039623 |
| Test | 0.043686 |

Der Test-MSE liegt etwas über dem Trainings-MSE, bleibt jedoch in einer vergleichbaren Grössenordnung.

Damit sehen wir bei diesem Experiment keinen deutlichen Hinweis auf Overfitting.

Die Ergebnisse sprechen dafür, dass unser Netzwerk den zugrunde liegenden Zusammenhang innerhalb des untersuchten Eingabebereichs gut angenähert hat.

### Ein wichtiger Fehler bei der Testauswertung

Während der Entwicklung hatten wir die importierten Testdaten zeitweise durch drei manuell definierte Beispiele überschrieben.

Dadurch wurde zunächst ein Test-MSE berechnet, der sich nur auf diese drei Beispiele bezog.

Nach der Bereinigung verwendeten wir wieder die ursprünglichen 150 Testbeispiele.

Dabei war auch die Form der Arrays wichtig:

$$
y_{\text{test}}\in\mathbb R^{150\times1}
$$

Die Vorhersagen müssen dieselbe Form besitzen, damit NumPy die Differenzen elementweise korrekt berechnet.

Andernfalls kann unbeabsichtigtes Broadcasting zu einer falschen Loss-Berechnung führen.

**Erkenntnis:** Ein niedriger Loss ist nur dann aussagekräftig, wenn die Evaluation korrekt durchgeführt wird. Neben der Trennung der Datensätze müssen auch Array-Dimensionen und die tatsächliche Anzahl ausgewerteter Beispiele überprüft werden.

---

## 8.7 Gradient Checking – Backpropagation unabhängig überprüfen

Unser Netzwerk konnte erfolgreich trainiert werden.

Ein sinkender Loss beweist jedoch noch nicht, dass sämtliche Gradienten korrekt implementiert sind.

Es ist möglich, dass ein Netzwerk trotz fehlerhafter Gradientenberechnung Fortschritte beim Training erzielt.

Deshalb haben wir unsere Backpropagation unabhängig überprüft.

Dafür verwenden wir **Gradient Checking**.

### Analytischer Gradient

Der analytische Gradient wird durch Ableitungsregeln und die Kettenregel berechnet.

In unserem Netzwerk übernimmt dies die Methode:

```python
model.backward(grad_loss)
```

Die berechneten Gradienten werden in den jeweiligen Dense Layers gespeichert.

Beispielsweise:

```python
model.layers[0].dW[0, 0]
```

liefert den Gradienten des ersten Gewichts der Hidden Layer.

### Numerischer Gradient

Beim numerischen Verfahren verändern wir einen Parameter um einen sehr kleinen Betrag und beobachten den Unterschied im Loss.

Wir verwenden die zentrale Differenz:

$$
\boxed{
\frac{\partial L}{\partial w}
\approx
\frac{L(w+\varepsilon)-L(w-\varepsilon)}
{2\varepsilon}
}
$$

Für unser Experiment setzen wir:

$$
\varepsilon=10^{-5}
$$

Das Verfahren benötigt keine Backpropagation.

### Python-Implementierung

Wir speichern zunächst das ursprüngliche Gewicht:

```python
original_weight = layer.W[i, j]
```

Anschliessend erhöhen wir das Gewicht geringfügig:

```python
layer.W[i, j] = original_weight + epsilon

loss_plus = np.mean(
    (model.forward(x) - target) ** 2
)
```

Danach verringern wir es:

```python
layer.W[i, j] = original_weight - epsilon

loss_minus = np.mean(
    (model.forward(x) - target) ** 2
)
```

Bevor wir fortfahren, stellen wir den ursprünglichen Wert wieder her:

```python
layer.W[i, j] = original_weight
```

Der numerische Gradient ergibt sich aus:

```python
numerical_gradient = (
    loss_plus - loss_minus
) / (2 * epsilon)
```

### Analytischen und numerischen Gradienten vergleichen

Für das erste Gewicht der Hidden Layer erhielten wir:

$$
g_{\text{analytisch}} = -18.460261505626253
$$

$$
g_{\text{numerisch}} = -18.460261505559572
$$

Die absolute Abweichung lautet:

$$
\boxed{
|g_{\text{analytisch}}-g_{\text{numerisch}}|
\approx6.67\cdot10^{-11}
}
$$

Wir verwendeten folgende Prüftoleranz:

$$
\text{Toleranz}=10^{-6}
$$

Da die Abweichung deutlich kleiner ist, wurde der Test bestanden.

### Alle Parameter überprüfen

Anschliessend erweiterten wir das Verfahren auf alle Gewichte und Bias-Werte.

Unser Netzwerk besitzt:

- sechs Gewichte der Hidden Layer,
- drei Biases der Hidden Layer,
- drei Gewichte der Output Layer,
- einen Bias der Output Layer.

Damit überprüfen wir insgesamt 13 Parameter.

Für jeden Parameter verändern wir den Wert geringfügig nach oben und unten und vergleichen den numerischen mit dem analytischen Gradienten.

### Warum reicht eine einzige Eingabe nicht aus?

Unsere erste Testeingabe lautete:

$$
\mathbf x=
\begin{bmatrix}
2\\
3
\end{bmatrix}
$$

Die Zwischenwerte der Hidden Layer betrugen:

```text
Hidden Z:
[0.5786354, 5.86446665, -1.17071762]

Nach ReLU:
[0.5786354, 5.86446665, 0]
```

Das erste und zweite Hidden-Neuron waren aktiv. Das dritte Neuron war inaktiv.

Deshalb waren einige der überprüften Gradienten null.

Die Übereinstimmung zweier Nullgradienten zeigt zwar, dass beide Verfahren denselben Wert liefern. Sie ist aber weniger aussagekräftig als der Vergleich zweier von null verschiedener Gradienten.

Wir führten deshalb einen zweiten Test mit einer negativen Eingabe durch:

$$
\mathbf x=
\begin{bmatrix}
-2\\
-3
\end{bmatrix}
$$

Der entsprechende Zielwert lautet:

$$
y=-2+2(-3)=\boxed{-8}
$$

Für diese Eingabe erhielten wir:

```text
Hidden Z:
[-0.5786354, -5.86446665, 1.17071762]

Nach ReLU:
[0, 0, 1.17071762]
```

Jetzt war das dritte Neuron aktiv, während die ersten beiden inaktiv waren.

Dadurch konnten wir auch die zuvor nicht aktivierten Parameter unter einem anderen ReLU-Aktivierungsmuster überprüfen.

### Ergebnisse der Gradient Checks

| Test | Geprüfte Parameter | Bestanden |
|---|---:|---:|
| Eingabe `[2, 3]` | 13 | 13 |
| Eingabe `[-2, -3]` | 13 | 13 |
| **Gesamt** | **26** | **26** |

Alle 26 Vergleiche lagen innerhalb unserer festgelegten Toleranz.

Die grösste beobachtete Abweichung im zweiten Test betrug ungefähr:

$$
2.41\cdot10^{-10}
$$

Damit stimmen die analytischen und numerischen Gradienten für die untersuchten Eingaben sehr genau überein.

### Grenzen des Gradient Checks

Auch ein erfolgreicher Gradient Check ist kein vollständiger mathematischer Beweis für alle möglichen Eingaben und Architekturen.

Insbesondere an den nicht differenzierbaren Stellen von ReLU muss die numerische Prüfung vorsichtig interpretiert werden.

Unsere beiden Eingaben lagen jedoch nicht direkt an solchen Stellen und deckten unterschiedliche Aktivierungsmuster ab.

> [!TIP]
> **Erkenntnis**
> Gradient Checking erlaubt eine unabhängige Überprüfung der selbst implementierten Backpropagation. Durch den Vergleich analytischer und numerischer Ableitungen können Fehler erkannt werden, die anhand einer sinkenden Lernkurve allein möglicherweise unbemerkt bleiben.

---

## 8.8 Grenzen unserer Implementierung

Mit unserem Projekt haben wir einen vollständigen, kleinen Trainingsprozess implementiert.

Trotzdem besitzt das Netzwerk einige bewusste Einschränkungen.

### Kleine Architektur

Unser Netzwerk verwendet nur eine versteckte Schicht mit drei Neuronen.

Das reicht für unser Lernexperiment aus, erlaubt aber keine umfassenden Aussagen über die Leistungsfähigkeit grösserer Architekturen.

### Einfache Regressionsaufgabe

Unsere Zielfunktion:

$$
y=x_1+2x_2
$$

ist linear.

Ein einzelnes lineares Neuron könnte diesen Zusammenhang bereits exakt darstellen.

Die zusätzliche Hidden Layer war deshalb für die eigentliche Vorhersageaufgabe nicht notwendig. Sie ermöglichte es uns aber, die Funktionsweise eines mehrschichtigen Netzes und die Backpropagation durch ReLU zu untersuchen.

### Einzelbeispiel-Verarbeitung

Unsere `DenseLayer` verarbeitet derzeit einzelne Eingabevektoren.

Ein vollständiger vektorisierter Forward Pass für mehrere Beispiele gleichzeitig wurde in dieser modularen Implementierung nicht umgesetzt.

### Einfaches Optimierungsverfahren

Wir verwenden SGD ohne zusätzliche Optimierungsverfahren wie Momentum oder Adam.

Die Optimierung bleibt dadurch mathematisch nachvollziehbar, besitzt aber nicht sämtliche Funktionen moderner Deep-Learning-Frameworks.

### Begrenzte Überprüfung

Wir haben das Netzwerk mit einem konkreten Datensatz trainiert und die Gradienten anhand ausgewählter Eingaben überprüft.

Weitere Tests wären beispielsweise für unterschiedliche Architekturen, Initialisierungen und nichtlineare Funktionen sinnvoll.

Diese Einschränkungen sind für unser Lernziel akzeptabel. Sie zeigen zugleich, welche Themen in zukünftigen Projekten untersucht werden können.

---

## 8.9 Zusammenfassung und Erkenntnisse

In diesem Abschlusskapitel haben wir die zuvor entwickelten mathematischen und technischen Komponenten zu einem vollständigen neuronalen Netzwerk zusammengeführt.

Die Implementierung wurde mit Python und NumPy umgesetzt, ohne eine automatische Differentiation durch PyTorch oder TensorFlow zu verwenden.

### Was wir implementiert haben

- Wiederverwendbare Dense Layers
- Eigenständige ReLU-Komponente
- Modulare Netzwerkklasse
- Automatischen Forward Pass durch mehrere Schichten
- Automatischen Backward Pass in umgekehrter Reihenfolge
- Parameteraktualisierung mit Gradient Descent
- He-Initialisierung
- Reproduzierbares Training
- Datengenerierung und Aufteilung in Training, Validation und Test
- Training mit SGD
- Unabhängiges Gradient Checking

### Zentrale Erkenntnisse

**1. Modularisierung verändert nicht die Mathematik, sondern die Organisation der Berechnungen.**

Dense Layers und Aktivierungsfunktionen lassen sich als wiederverwendbare Komponenten implementieren. Dadurch wird die Architektur nachvollziehbarer und leichter erweiterbar.

**2. Ein neuronales Netzwerk kann nur lernen, wenn die Gradienten sinnvoll durch die Schichten zurückfliessen.**

Unsere ReLU-Experimente zeigten, dass bestimmte Aktivierungsmuster den Gradientenfluss für einzelne Beispiele unterbrechen können.

**3. Die Gewichtsinitialisierung besitzt einen erheblichen Einfluss auf das Training.**

Mit der He-Initialisierung erreichten wir bei unserem Experiment deutlich bessere Ergebnisse als mit den ursprünglich manuell festgelegten Gewichten.

**4. Eine sinkende Lernkurve ist notwendig, aber kein ausreichender Nachweis für eine korrekte Implementierung.**

Erst durch zusätzliche Prüfungen können wir feststellen, ob die Berechnungen unseren mathematischen Erwartungen entsprechen.

**5. Die Evaluation muss unabhängig vom eigentlichen Training erfolgen.**

Die Trennung von Training, Validation und Test hilft uns, die Generalisierung des Modells methodisch sauberer zu beurteilen.

**6. Numerisches Gradient Checking ist ein wichtiges Werkzeug für die Entwicklung eigener neuronaler Netze.**

Die analytischen Gradienten unserer Backpropagation stimmten bei den getesteten Eingaben mit den numerischen Näherungen überein.

### Unsere tatsächlichen Ergebnisse

| Kennzahl | Ergebnis |
|---|---:|
| Architektur | 2 → 3 → 1 |
| Trainierbare Parameter | 13 |
| Trainingsbeispiele | 700 |
| Validierungsbeispiele | 150 |
| Testbeispiele | 150 |
| Training-MSE | 0.036443 |
| Validation-MSE | 0.039623 |
| Test-MSE | 0.043686 |
| Gradient Checks | 26 von 26 bestanden |

### Wichtigste Erkenntnis aus Kapitel 8

Ein neuronales Netzwerk von Grund auf zu entwickeln bedeutet nicht nur, die mathematischen Formeln zu kennen oder einen möglichst niedrigen Loss zu erreichen.

Entscheidend ist, zu verstehen, wie die einzelnen Komponenten zusammenarbeiten, welche Schwierigkeiten während des Trainings entstehen und wie sich die korrekte Funktionsweise der eigenen Implementierung überprüfen lässt.

Wir haben damit ein kleines, modulares und trainierbares neuronales Netzwerk entwickelt, dessen wesentliche Berechnungen wir selbst implementiert und getestet haben.

**Implementierung:** `dense_layer.py`, `regression_dataset.py`, `train_network.py` und `gradient_check.py` im Projekt `neural-network-from-scratch`.

**GitHub:** https://github.com/Kavisan23/neural-network-from-scratch

### Abschluss des Projekts

Mit Kapitel 8 ist das Projekt **Neural Network from Scratch** abgeschlossen.

Das Netzwerk bildet einen grundlegenden Baustein unseres Learning Labs.

In zukünftigen Projekten können wir auf diesem Verständnis aufbauen und uns mit komplexeren Architekturen, automatischer Differentiation, nichtlinearen Problemstellungen und später auch Physics-Informed Neural Networks beschäftigen.

Die bisherigen Experimente und auch die aufgetretenen Fehler bleiben dabei ein wichtiger Bestandteil der dokumentierten Lernentwicklung.