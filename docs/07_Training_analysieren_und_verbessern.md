## 7.1 Lernkurven und der Einfluss der Lernrate

In Kapitel 6 haben wir ein neuronales Netzwerk erfolgreich mit mehreren Trainingsbeispielen trainiert. Dabei haben wir beobachtet, dass der Trainings-Loss durch Backpropagation und Gradient Descent deutlich reduziert werden kann.

In diesem Kapitel untersuchen wir, weshalb ein Netzwerk schnell, langsam oder überhaupt nicht lernt und welche Faktoren das Training beeinflussen.

Eine **Lernkurve** stellt die Entwicklung einer Verlustfunktion während des Trainings dar.

Typischerweise zeigen wir den Loss in Abhängigkeit von der Anzahl Epochen:

- X-Achse: Epochen
- Y-Achse: Loss, beispielsweise Mean Squared Error (MSE)

Eine sinkende Lernkurve bedeutet, dass das Netzwerk seine Trainingsvorhersagen verbessert.

Allerdings beweist eine sinkende Trainingskurve noch keine gute Generalisierung.

### Gradient Descent und Lernrate

Die Parameteraktualisierung erfolgt durch:

$$
\theta_{\text{neu}} = \theta_{\text{alt}} - \eta\nabla_\theta L
$$

Dabei bezeichnet:

- $\theta$ die trainierbaren Parameter,
- $\eta$ die Lernrate,
- $\nabla_\theta L$ den Gradienten der Loss-Funktion.

Die Lernrate beeinflusst, wie gross die Schritte bei der Optimierung ausfallen.

Wir haben drei Lernraten mit identischen Anfangsgewichten, Trainingsdaten und 100 Epochen untersucht.

| Lernrate | Trainings-MSE bei Epoche 100 | Beobachtung |
|---|---:|---|
| 0.0001 | 7.062019 | Sehr langsamer Lernfortschritt |
| 0.01 | 0.061630 | Schneller und stabiler Lernfortschritt |
| 1.0 | NaN | Numerische Instabilität |

Bei einer kleinen Lernrate von $0.0001$ sank der Loss nur langsam. Die Lernkurve verlief innerhalb der ersten 100 Epochen nahezu geradlinig.

Bei einer Lernrate von $0.01$ sank der Loss zunächst stark und flachte anschliessend ab.

Bei einer Lernrate von $1.0$ entstanden numerische Overflow-Warnungen und schliesslich ungültige Werte (`nan`).

### Warum können grosse Lernraten problematisch sein?

Die Veränderung der Parameter lautet:

$$
\Delta\theta=-\eta\nabla_\theta L
$$

Eine grosse Lernrate kann zu sehr grossen Parameterschritten führen.

Dadurch kann Gradient Descent über ein Minimum hinausschiessen, oszillieren oder sogar divergieren.

Eine sehr kleine Lernrate kann hingegen viele zusätzliche Aktualisierungen erfordern.

Das bedeutet jedoch nicht, dass eine kleinere Lernrate garantiert zum globalen Minimum führt.

### Lernkurven mit Matplotlib visualisieren

Um den Trainingsverlauf zu analysieren, haben wir die Loss-Werte nach jeder Epoche gespeichert:

```python
loss_history = []

for epoch in range(epochs):
    # Forward Pass
    # Loss berechnen
    # Backpropagation
    # Parameter aktualisieren

    loss_history.append(loss)
```

Anschliessend haben wir die Lernkurve dargestellt:

```python
plt.plot(range(1, epochs + 1), loss_history)

plt.xlabel("Epoche")
plt.ylabel("Trainings-MSE")
plt.title("Lernkurve des neuronalen Netzwerks")

plt.grid(True)
plt.show()
```

In unserem Experiment wurde `loss` vor der Parameteraktualisierung der jeweiligen Epoche berechnet.

**Erkenntnis:** Die Lernrate beeinflusst Geschwindigkeit und Stabilität des Trainings. Lernkurven helfen uns, Optimierungsprobleme zu erkennen, erklären deren Ursachen jedoch nicht immer eindeutig.

## 7.2 Underfitting, Overfitting und Generalisierung

Ein niedriger Trainings-Loss bedeutet nicht automatisch, dass ein Modell auf unbekannten Daten gute Vorhersagen liefert.

Deshalb unterscheiden wir zwischen **Underfitting**, **Overfitting** und guter Generalisierung.

### Underfitting

Underfitting liegt vor, wenn ein Modell den zugrunde liegenden Zusammenhang nicht ausreichend erlernt.

Typische Anzeichen sind:

- Hoher Trainings-Loss.
- Hoher Validation-Loss.
- Unzureichende Modellkapazität oder unzureichendes Training.

Eine zu kleine Lernrate kann bei einer festgelegten Trainingsdauer ebenfalls dazu führen, dass das Modell noch nicht ausreichend gelernt hat.

### Overfitting

Overfitting bedeutet, dass sich das Modell zu stark an Besonderheiten der Trainingsdaten anpasst und dadurch schlechter auf unbekannte Daten generalisiert.

Ein typischer Verlauf ist:

- Der Trainings-Loss sinkt weiter.
- Der Validation-Loss erreicht zunächst ein Minimum.
- Anschliessend steigt der Validation-Loss über längere Zeit.

Ein steigender Validation-Loss bei gleichzeitig sinkendem Trainings-Loss ist ein Hinweis auf Overfitting, aber kein endgültiger Beweis.

Auch Unterschiede zwischen Trainings- und Validierungsverteilung können solche Abweichungen verursachen.

### Gute Generalisierung

Bei guter Generalisierung erzielt das Netzwerk nicht nur auf Trainingsdaten, sondern auch auf unabhängigen Daten vergleichsweise geringe Fehler.

Dafür sollten Training und Evaluation methodisch getrennt werden.

| Datensatz | Aufgabe |
|---|---|
| Training | Gewichte und Bias-Werte optimieren |
| Validation | Modell- und Trainingseinstellungen auswählen |
| Test | Abschliessende unabhängige Bewertung |

Wenn wir wiederholt anhand der Testergebnisse Änderungen am Modell vornehmen, entsteht Test-Set-Leakage.

**Erkenntnis:** Der Trainings-Loss beschreibt die Anpassung an bekannte Beispiele. Für Aussagen über Generalisierung benötigen wir zusätzlich geeignete, unabhängige Evaluationsdaten.

## 7.3 Early Stopping

Early Stopping ist ein Verfahren zur Steuerung der Trainingsdauer.

Wir beobachten den Validation-Loss und beenden das Training, wenn über eine festgelegte Anzahl Epochen keine neue Verbesserung erreicht wurde.

Diesen Grenzwert bezeichnen wir als **Patience**.

Beispiel:

$$
\text{patience}=10
$$

Wenn zehn aufeinanderfolgende Epochen keinen neuen besten Validation-Loss liefern, wird das Training beendet.

Dabei ist wichtig, dass wir die **Gewichte aus der besten Epoche** wiederherstellen, nicht automatisch diejenigen aus der letzten Epoche verwenden.

### Umsetzung mit Python

Wir haben folgende Variablen verwendet:

```python
patience = 10
best_val_loss = float("inf")
patience_counter = 0
```

Nach der Validierung haben wir überprüft, ob ein neuer Bestwert erreicht wurde:

```python
if val_loss < best_val_loss:
    best_val_loss = val_loss
    best_epoch = epoch + 1

    best_W1 = W1.copy()
    best_b1 = b1.copy()
    best_W2 = W2.copy()
    best_b2 = b2.copy()

    patience_counter = 0
else:
    patience_counter += 1
```

Sobald die Patience ausgeschöpft ist, beenden wir das Training:

```python
if patience_counter >= patience:
    print(f"Early Stopping bei Epoche {epoch + 1}")
    break
```

Anschliessend stellen wir die besten gespeicherten Parameter wieder her:

```python
W1 = best_W1.copy()
b1 = best_b1.copy()

W2 = best_W2.copy()
b2 = best_b2.copy()
```

### Warum verwenden wir `.copy()`?

Eine direkte Zuweisung wie

```python
best_W1 = W1
```

erzeugt keine unabhängige Kopie des NumPy-Arrays.

Wenn `W1` anschliessend durch eine In-place-Operation verändert wird, betrifft dies auch das Array, auf das `best_W1` verweist.

Mit

```python
best_W1 = W1.copy()
```

speichern wir einen unabhängigen Zustand.

Das ist notwendig, um den besten Modellzustand trotz weiterer Parameteraktualisierungen zu erhalten.

### Unser Early-Stopping-Experiment

Wir haben einen künstlichen Datensatz mit 120 Beispielen erzeugt:

$$
y=2x+1+\varepsilon
$$

Dabei war $\varepsilon$ normalverteiltes Rauschen mit Standardabweichung $0.3$.

```python
rng = np.random.default_rng(42)

X = np.linspace(-3, 3, 120)
y = 2 * X + 1 + rng.normal(
    0, 0.3, size=len(X)
)
```

Die Aufteilung lautete:

| Datensatz | Beispiele |
|---|---:|
| Training | 80 |
| Validation | 20 |
| Test | 20 |

Wir haben die Beispiele entlang der X-Achse aufgeteilt. Die Validierungs- und Testbereiche lagen daher ausserhalb des Trainingsbereichs.

Damit haben wir nicht nur die Generalisierung, sondern insbesondere auch die **Extrapolationsfähigkeit** untersucht.

Diese Aufteilung ist für die isolierte Untersuchung von klassischem Overfitting nur eingeschränkt geeignet, da Training und Validation unterschiedliche Eingabebereiche abdecken.

### Ergebnisse mit unterschiedlichen Patience-Werten

| Einstellung | Stopp-Epoche | Beste Epoche | Bester Validation-MSE |
|---|---:|---:|---:|
| Patience = 10 | 11 | 1 | 9.643390 |
| Patience = 50 | 279 | 229 | 0.298611 |
| Training ohne Early Stopping | 1000 erreicht | Nicht separat bestimmt | 0.047850 bei Epoche 1000 |

Bei `patience = 10` wurde das Training bereits nach elf Epochen beendet.

Der Validation-Loss stieg zunächst leicht an:

| Epoche | Validation-MSE |
|---:|---:|
| 1 | 9.643390 |
| 5 | 9.762193 |
| 8 | 9.785530 |
| 10 | 9.767042 |
| 14 | 9.639817 |

In Epoche 14 wurde der bisherige Bestwert aus Epoche 1 wieder unterschritten.

Das Training mit `patience = 10` hatte jedoch bereits in Epoche 11 gestoppt.

Mit `patience = 50` konnte das Netzwerk länger trainieren. Trotzdem stoppte es bei Epoche 279, nachdem der Bestwert aus Epoche 229 während 50 aufeinanderfolgenden Epochen nicht verbessert wurde.

Aus dem früheren vollständigen Trainingslauf wussten wir jedoch, dass sich der Validation-Loss später erneut deutlich reduzierte.

### Was bedeutet dieses Ergebnis?

Early Stopping ist keine Garantie dafür, die global besten Gewichte oder die optimale Trainingsdauer zu finden.

Eine vorübergehende Stagnation bedeutet nicht automatisch:

- dass Overfitting vorliegt,
- dass ein globales Minimum erreicht wurde,
- oder dass weiteres Training keine Verbesserung mehr ermöglichen würde.

Die Patience muss zum Optimierungsverlauf und zum Anwendungsfall passen.

### Training und Validation korrekt vergleichen

Während der Implementierung haben wir ausserdem einen zeitlichen Unterschied korrigiert:

Ursprünglich wurde der Trainings-Loss **vor** und der Validation-Loss **nach** der Parameteraktualisierung berechnet.

Für einen methodisch sauberen Vergleich haben wir den Trainings-Loss nach dem Update erneut berechnet.

Dadurch werden beide Loss-Werte mit demselben Parameterstand gemessen.

**Erkenntnis:** Early Stopping kann unnötig langes Training begrenzen und gute Modellzustände sichern. Eine zu kurze Patience kann aber auch vielversprechende Trainingsläufe vorzeitig beenden.

## 7.4 Gewichtsinitialisierung

Die Anfangsgewichte beeinflussen die Aktivierungen, Gradienten und damit den gesamten Optimierungsverlauf.

Bisher hatten wir unser Netzwerk mit festgelegten Anfangsgewichten trainiert.

Nun haben wir verschiedene Initialisierungsmethoden untersucht.

### Nullinitialisierung

Zuerst setzten wir sämtliche Gewichte und Bias-Werte auf null:

```python
W1 = np.zeros((3, 1))
b1 = np.zeros(3)

W2 = np.zeros((1, 3))
b2 = np.zeros(1)
```

Für unsere versteckte ReLU-Schicht gilt dann:

$$
z^{(1)}=W^{(1)}x+b^{(1)}=0
$$

$$
a^{(1)}=\operatorname{ReLU}(0)=0
$$

Wir haben die ReLU-Ableitung bei null folgendermassen definiert:

$$
\operatorname{ReLU}'(z)=
\begin{cases}
1 & z>0\\
0 & z\leq 0
\end{cases}
$$

Damit wird bei $z=0$ kein Gradient durch die versteckte ReLU-Schicht weitergegeben.

Die Gewichte der versteckten Schicht bleiben deshalb unverändert.

Die lineare Ausgabeschicht berechnet:

$$
\hat y=W^{(2)}a^{(1)}+b^{(2)}
$$

Da sowohl $W^{(2)}$ als auch $a^{(1)}$ null sind, gilt:

$$
\boxed{\hat y=b^{(2)}}
$$

Der Ausgabebias kann trotzdem lernen, da

$$
\frac{\partial\hat y}{\partial b^{(2)}}=1
$$

gilt.

Das Netzwerk kann damit nur noch eine konstante Vorhersage erzeugen.

Für unsere Trainingszielwerte

$$
y=[-3,-1,3,5]
$$

beträgt der optimale konstante MSE-Prädiktor:

$$
\bar y=\frac{-3-1+3+5}{4}=1
$$

Der dazugehörige MSE lautet:

$$
L=\frac{16+4+4+16}{4}=10
$$

Unser tatsächlicher Trainings-Loss näherte sich diesem Wert an.

### Zufällige Gewichtsinitialisierung

Um die Symmetrie zwischen den versteckten Neuronen aufzubrechen, haben wir ihre Anfangsgewichte zufällig gewählt:

```python
rng = np.random.default_rng(42)

W1 = rng.normal(0, 0.5, size=(3, 1))
b1 = np.zeros(3)

W2 = rng.normal(0, 0.5, size=(1, 3))
b2 = np.zeros(1)
```

Unterschiedliche Anfangsgewichte ermöglichen unterschiedliche Aktivierungen und Gradienten.

Die Bias-Werte können dabei weiterhin mit null initialisiert werden, weil die Gewichte bereits Unterschiede zwischen den Neuronen erzeugen.

### Sehr grosse Anfangsgewichte

Anschliessend haben wir die Standardabweichung von $0.5$ auf $10.0$ erhöht.

Dadurch konnten bereits im Forward Pass grosse Aktivierungen und im Backward Pass sehr grosse Gradienten entstehen.

Bei unveränderter Lernrate von $0.01$ wurde unser Training numerisch instabil.

Das Ergebnis war:

```text
RuntimeWarning: overflow encountered in matmul
...
Loss = nan
```

**Erkenntnis:** Nicht nur die Lernrate, sondern auch die Grössenordnung der Anfangsgewichte beeinflusst die Stabilität des Trainings.

## 7.5 He-Initialisierung

Für Netzwerke mit ReLU-Aktivierungen existiert eine mathematisch begründete Methode zur Skalierung der Anfangsgewichte: die **He-Initialisierung**.

Für die betrachtete normalverteilte Variante wählen wir:

$$
W_{ij}\sim\mathcal N\left(0,\frac{2}{n_{\text{in}}}\right)
$$

Die Standardabweichung ist somit:

$$
\boxed{\sigma=\sqrt{\frac{2}{n_{\text{in}}}}}
$$

Dabei bezeichnet $n_{\text{in}}$ die Anzahl Eingänge pro Neuron.

Die Grundidee ist, dass bei vielen Eingängen mehr gewichtete Terme aufsummiert werden. Durch geeignete Skalierung der einzelnen Gewichte sollen die Schwankungen der Aktivierungen kontrolliert werden.

Unter bestimmten Annahmen trägt die He-Initialisierung dazu bei, die Varianz der Signale über mehrere ReLU-Schichten hinweg stabil zu halten.

### Beispiel

Für zwei Schichten erhalten wir:

| Anzahl Eingänge | Standardabweichung |
|---:|---:|
| 2 | 1.0 |
| 200 | 0.1 |

Eine Schicht mit vielen Eingängen wird deshalb mit einer kleineren Standardabweichung initialisiert.

### Unsere NumPy-Implementierung

```python
rng = np.random.default_rng(42)

fan_in_1 = 1
W1 = rng.normal(
    0, np.sqrt(2 / fan_in_1), size=(3, 1)
)
b1 = np.zeros(3)

fan_in_2 = 3
W2 = rng.normal(
    0, np.sqrt(2 / fan_in_2), size=(1, 3)
)
b2 = np.zeros(1)
```

In unserem Experiment haben wir die He-Skalierung auch für die lineare Ausgabeschicht verwendet. In anderen Architekturen kann für eine lineare Ausgabeschicht eine andere Skalierung sinnvoll sein.

### Ergebnisse unserer Initialisierungsexperimente

| Initialisierung | Trainings-MSE bei Epoche 100 |
|---|---:|
| Nullinitialisierung | 10.018313 |
| Zufällige Gewichte, $\sigma=0.5$ | 0.038733 |
| He-Initialisierung | 0.013013 |
| Zufällige Gewichte, $\sigma=10.0$ | NaN |

Die He-Initialisierung erreichte in diesem Experiment den niedrigsten Trainings-Loss.

Allerdings waren ihre Vorhersagen auf unseren beiden Testpunkten nicht die genauesten.

| Initialisierung | Vorhersage bei $x=0$ | Vorhersage bei $x=3$ |
|---|---:|---:|
| Zufällig, $\sigma=0.5$ | 1.0986 | 6.6303 |
| He-Initialisierung | 1.2550 | 6.6153 |

Die tatsächlichen Zielwerte lauteten:

$$
y(0)=1,\qquad y(3)=7
$$

Unsere Ergebnisse zeigen somit, dass der niedrigste Trainings-Loss nicht zwangsläufig die besten Vorhersagen auf unbekannten Beispielen liefert.

Da wir nur einen Seed und zwei Testpunkte verwendet haben, lässt sich daraus keine allgemeingültige Rangfolge der Initialisierungsmethoden ableiten.

**Erkenntnis:** Eine geeignete Gewichtsinitialisierung kann die Optimierung wesentlich erleichtern. Sie garantiert jedoch weder den niedrigsten Loss noch die beste Generalisierung.

## 7.6 Full-Batch, Mini-Batch und Stochastic Gradient Descent

In den bisherigen Kapiteln haben wir überwiegend Full-Batch-Gradient-Descent verwendet.

Jetzt haben wir drei Verfahren praktisch verglichen.

### Full-Batch Gradient Descent

Beim Full-Batch-Verfahren verwenden wir sämtliche Trainingsbeispiele für eine Parameteraktualisierung.

Für $N$ Trainingsbeispiele gilt:

$$
L=\frac{1}{N}\sum_{i=1}^{N}(\hat y_i-y_i)^2
$$

Pro Epoche wird genau eine Parameteraktualisierung durchgeführt.

### Stochastic Gradient Descent

Beim Stochastic Gradient Descent (SGD) wird pro Parameteraktualisierung genau ein Trainingsbeispiel verwendet.

Bei 100 Trainingsbeispielen entstehen deshalb 100 Aktualisierungen pro Epoche.

Die Gradienten können stärker schwanken, da sie jeweils nur auf einem einzelnen Beispiel beruhen.

### Mini-Batch Gradient Descent

Beim Mini-Batch-Verfahren teilen wir die Trainingsdaten in kleinere Gruppen auf.

Für einen Batch mit $B$ Beispielen gilt:

$$
L_{\text{batch}} = \frac{1}{B} \sum_{i=1}^{B}(\hat y_i-y_i)^2
$$

Die Ableitung nach der Vorhersage ist:

$$
\frac{\partial L_{\text{batch}}}{\partial\hat y_i} = \frac{2}{B}(\hat y_i-y_i)
$$

Die Gradienten aller Beispiele eines Batches werden berechnet, bevor die Parameter einmal aktualisiert werden.

Wichtig ist, dass wir bei einem unvollständigen letzten Batch dessen tatsächliche Grösse verwenden.

### Anzahl Parameteraktualisierungen

Allgemein gilt bei einer Batch-Grösse $B$:

$$
U_{\text{Epoche}}=\left\lceil\frac{N}{B}\right\rceil
$$

Dabei bezeichnet $\lceil\cdot\rceil$ das Aufrunden auf die nächste ganze Zahl.

Bei 100 Beispielen und drei Epochen ergibt sich:

| Verfahren | Batch-Grösse | Updates pro Epoche | Updates insgesamt |
|---|---:|---:|---:|
| Full-Batch | 100 | 1 | 3 |
| Mini-Batch | 20 | 5 | 15 |
| SGD | 1 | 100 | 300 |

Bei 105 Beispielen und einer Batch-Grösse von 20 entstehen beispielsweise fünf volle Batches und ein letzter Batch mit fünf Beispielen.

Somit erfolgen sechs Aktualisierungen pro Epoche.

## 7.7 Mini-Batch-Training mit NumPy implementieren

Wir haben unseren bestehenden Backpropagation-Algorithmus für Mini-Batches erweitert.

Dabei haben wir die Trainingsdaten am Anfang jeder Epoche zufällig gemischt.

```python
rng = np.random.default_rng(42)

for epoch in range(epochs):
    indices = rng.permutation(len(X_train))

    X_shuffled = X_train[indices]
    y_shuffled = y_train[indices]
```

Wichtig ist, dass die Eingaben und ihre Zielwerte gemeinsam mit denselben Indizes gemischt werden.

Andernfalls würde die Zuordnung zwischen $x$ und $y$ verloren gehen.

### Mini-Batches erstellen

```python
for start in range(0, len(X_shuffled), batch_size):
    end = start + batch_size

    X_batch = X_shuffled[start:end]
    y_batch = y_shuffled[start:end]
```

Dieser Code unterstützt automatisch auch einen letzten, kleineren Batch.

### Gradienten berechnen

Für jeden Batch berechnen wir zunächst die Vorhersagen und den MSE.

Danach verwenden wir:

```python
loss_gradients = (
    2 / len(y_batch)
) * (predictions - y_batch)
```

Die Gradientensummen setzen wir vor jedem Batch zurück:

```python
total_dW1 = np.zeros_like(W1)
total_db1 = np.zeros_like(b1)

total_dW2 = np.zeros_like(W2)
total_db2 = np.zeros_like(b2)
```

Anschliessend berechnen wir mit Backpropagation die Gradientenbeiträge der Beispiele des aktuellen Batches.

Wir summieren sie, bevor wir die Parameter aktualisieren:

```python
W1 -= learning_rate * total_dW1
b1 -= learning_rate * total_db1

W2 -= learning_rate * total_dW2
b2 -= learning_rate * total_db2
```

Diese Aktualisierung befindet sich ausserhalb der Schleife über die einzelnen Beispiele, jedoch innerhalb der Mini-Batch-Schleife.

Dadurch erfolgen die Parameteraktualisierungen genau einmal pro Batch.

Beim nächsten Batch werden die Gradienten mit den bereits aktualisierten Parametern neu berechnet.

### Warum müssen wir die Gradienten zurücksetzen?

Ohne Zurücksetzen würden alte Gradienten des vorherigen Batches erneut berücksichtigt.

Beispiel:

$$
g_1=4,\qquad g_2=-2
$$

Wenn wir den Gradienten nicht zurücksetzen, würden wir beim zweiten Schritt fälschlicherweise

$$
4+(-2)=2
$$

statt ausschliesslich

$$
g_2=-2
$$

verwenden.

Das entspräche nicht unserem gewünschten Mini-Batch-Gradient-Descent.

### Gesamt-Trainings-Loss berechnen

Da unterschiedliche Mini-Batches unterschiedliche Beispiele enthalten, sind ihre einzelnen Loss-Werte nicht direkt als zeitliche Lernkurve vergleichbar.

Deshalb haben wir nach jeder Epoche einen zusätzlichen Forward Pass über sämtliche 100 Trainingsbeispiele durchgeführt und den Gesamt-MSE berechnet.

Bei diesem Evaluationsschritt erfolgen keine Parameteraktualisierungen.

**Erkenntnis:** Mini-Batch-Training verändert nicht die mathematischen Grundlagen der Backpropagation, sondern die Anzahl der Beispiele, die vor einer Aktualisierung berücksichtigt werden.

## 7.8 Trainingsverfahren experimentell vergleichen

Wir haben alle drei Verfahren mit denselben Anfangsgewichten, derselben Lernrate von $0.01$ und denselben 100 künstlichen Trainingsbeispielen getestet.

Die Trainingsfunktion lautete:

$$
y=2x+1
$$

### Vergleich nach drei Epochen

| Verfahren | Updates | Gesamt-MSE nach drei Epochen |
|---|---:|---:|
| Full-Batch | 3 | 7.642914 |
| Mini-Batch | 15 | 3.008402 |
| SGD | 300 | 0.030815 |

In unserem Experiment erreichte SGD nach drei Epochen den niedrigsten Trainings-Loss.

Das bedeutet jedoch nicht, dass SGD grundsätzlich besser ist.

Bei gleicher Anzahl Epochen haben die drei Verfahren unterschiedlich viele Parameteraktualisierungen durchgeführt.

### Vergleich nach 15 Parameteraktualisierungen

Wir haben anschliessend Full-Batch über 15 Epochen und Mini-Batch über drei Epochen trainiert.

| Kennzahl | Full-Batch | Mini-Batch |
|---|---:|---:|
| Epochen | 15 | 3 |
| Batch-Grösse | 100 | 20 |
| Parameteraktualisierungen | 15 | 15 |
| Verarbeitete Trainingsbeispiele insgesamt | 1'500 | 300 |
| Gesamt-Trainings-MSE | 3.014362 | 3.008402 |

Beide Verfahren erreichten nach 15 Updates einen nahezu identischen Trainings-MSE.

Mini-Batch benötigte dafür in unserem Experiment weniger verarbeitete Trainingsbeispiele.

Wir haben damit allerdings keine tatsächlichen Laufzeiten oder Hardwarekosten gemessen.

Deshalb können wir aus diesem Ergebnis keinen allgemeinen Geschwindigkeitsvorteil ableiten.

### Welche Vergleiche sind sinnvoll?

Wir unterscheiden drei Vergleichsgrundlagen:

**Gleiche Anzahl Epochen:** Die Verfahren durchlaufen den Datensatz gleich häufig, führen aber unterschiedlich viele Aktualisierungen durch.

**Gleiche Anzahl Parameteraktualisierungen:** Die Verfahren führen gleich viele Optimierungsschritte durch, verarbeiten dafür aber möglicherweise unterschiedlich viele Beispiele.

**Gleicher Rechenaufwand:** Wir vergleichen die Optimierung bei ähnlichem Zeit-, Speicher- oder Rechenbudget.

Für eine belastbare Bewertung sollten wir zusätzlich mehrere zufällige Initialisierungen, geeignete Lernraten und unabhängige Validierungsdaten berücksichtigen.

### Grenzen unserer Implementierung

Unser aktueller NumPy-Code führt die Vorwärts- und Rückwärtsberechnung für jedes Trainingsbeispiel noch einzeln in Python-Schleifen aus.

Moderne Deep-Learning-Systeme verwenden häufig vektorisierte Operationen, um ganze Mini-Batches effizient durch das Netzwerk zu verarbeiten.

Diesen Ansatz können wir im abschliessenden Kapitel 8 berücksichtigen.

**Erkenntnis:** Die Batch-Grösse beeinflusst den Optimierungsverlauf, die Häufigkeit der Parameteraktualisierungen und die Nutzung von Rechenressourcen. Kein einzelnes Verfahren ist unabhängig vom Anwendungsfall grundsätzlich überlegen.

## 7.9 Zusammenfassung und Erkenntnisse

In Kapitel 7 haben wir untersucht, wie sich die Wahl der Trainingseinstellungen auf das Verhalten eines neuronalen Netzwerks auswirkt.

Dabei haben wir nicht nur neue Konzepte kennengelernt, sondern sie mit unserem eigenen NumPy-Netzwerk experimentell überprüft.

### Was wir implementiert haben

- Trainings-Loss über mehrere Epochen gespeichert und visualisiert.
- Unterschiedliche Lernraten verglichen.
- Training und Validation getrennt ausgewertet.
- Early Stopping mit Patience implementiert.
- Den besten Modellzustand mithilfe unabhängiger NumPy-Kopien gespeichert.
- Nullinitialisierung, zufällige Initialisierung und He-Initialisierung untersucht.
- Full-Batch-, Mini-Batch- und Stochastic Gradient Descent getestet.
- Trainingsdaten pro Epoche gemeinsam gemischt.
- Den Gesamt-MSE nach jeder Epoche berechnet.

### Zentrale Erkenntnisse

**1. Eine sinkende Lernkurve zeigt Lernfortschritt, aber nicht automatisch Generalisierung.**

Ein niedriger Trainings-Loss muss gemeinsam mit Ergebnissen auf unabhängigen Daten interpretiert werden.

**2. Die Lernrate beeinflusst Geschwindigkeit und Stabilität des Trainings.**

Zu kleine Lernraten können langsam sein, während zu grosse Lernraten numerische Instabilität verursachen können.

**3. Early Stopping ist eine Heuristik.**

Es kann unnötig lange Trainingsläufe vermeiden und gute Modellzustände sichern. Eine ungünstige Patience kann jedoch zu einem vorzeitigen Abbruch führen.

**4. Die Gewichtsinitialisierung hat einen erheblichen Einfluss.**

Nullinitialisierung kann das Lernen in ReLU-Netzwerken verhindern. Sehr grosse Anfangsgewichte können zu instabilen Gradienten führen.

**5. He-Initialisierung berücksichtigt die Anzahl der Eingänge.**

Sie bietet eine mathematisch begründete Skalierung insbesondere für ReLU-Schichten, garantiert aber keine bessere Generalisierung.

**6. Die Batch-Grösse bestimmt die Anzahl Aktualisierungen pro Epoche.**

Full-Batch, Mini-Batch und SGD verwenden dieselben grundlegenden Ableitungen, unterscheiden sich jedoch darin, wie viele Trainingsbeispiele einen einzelnen Optimierungsschritt bestimmen.

**7. Trainingsverfahren müssen unter nachvollziehbaren Bedingungen verglichen werden.**

Eine gleiche Anzahl Epochen, eine gleiche Anzahl Updates und ein gleicher Rechenaufwand sind unterschiedliche Vergleichsgrundlagen.

### Wichtigste Erkenntnis aus Kapitel 7

Ein neuronales Netzwerk erfolgreich zu trainieren bedeutet nicht nur, den Loss zu minimieren.

Wir müssen auch verstehen, wie die Optimierung funktioniert, welche Auswirkungen die Trainingseinstellungen besitzen, ob die Ergebnisse generalisieren und wie zuverlässig unsere Evaluation ist.

Die Experimente in diesem Kapitel bilden damit die Grundlage für Kapitel 8, in dem wir unsere bisherigen Komponenten zu einer vollständigen, modularen und überprüfbaren Implementierung zusammenführen.