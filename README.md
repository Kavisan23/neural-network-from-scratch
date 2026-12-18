# Neural Network from Scratch

Ein **Learning Lab**, in dem ich die Grundlagen künstlicher neuronaler Netzwerke selbst implementiere, teste und verstehe – bewusst mit **Python und NumPy**, ohne ein Deep-Learning-Framework für die Kernberechnungen.

## Ziel

Nicht nur ein Modell trainieren, sondern nachvollziehen, wie die Bestandteile eines künstlichen neuronalen Netzwerks zusammenarbeiten: Gewichte, Biases, Aktivierungsfunktionen, Forward Pass, Loss, Backpropagation und Optimierung.

Das Repository bewahrt auch Versuche und Zwischenschritte auf: **Der Lernprozess gehört zum Projekt.** Dieses KNN ist ein Grundbaustein für spätere, anspruchsvollere Projekte im Learning Lab.

## Implementiert

- `DenseLayer`: affine Transformation `z = W @ x + b`, Rückwärtsdurchlauf und SGD-Update
- `ReLU`: Aktivierung und Ableitung im Backward Pass
- `NeuralNetwork`: sequentieller Forward/Backward Pass und Parameterupdates
- **He-Initialisierung** für Dense-Layer-Gewichte: `N(0, 2 / fan_in)`
- Reproduzierbare Modellinitialisierung mit `np.random.seed(42)` im Trainingsskript
- MSE-Loss und stochastischer Gradient Descent (ein Update pro Trainingsbeispiel)
- Train-/Validation-/Test-Split
- Numerischer **Gradient Check** für Gewichte und Biases beider Dense Layers

## Architektur

```text
Eingabe (2 Features)
        ↓
DenseLayer(2, 3)
        ↓
      ReLU
        ↓
DenseLayer(3, 1)
        ↓
  Vorhersage (1 Wert)
```

Der Trainingsdatensatz folgt der einfachen, absichtlich nachvollziehbaren Zielfunktion:

```text
y = x1 + 2*x2
```

Das ist eine **lineare** Aufgabe. Sie dient der Funktionsprüfung unseres selbst entwickelten Netzwerks und ist kein Nachweis seiner Leistung bei komplexen nichtlinearen Problemen.

## Dateien

| Datei | Zweck |
| --- | --- |
| `dense_layer.py` | DenseLayer, ReLU und NeuralNetwork |
| `regression_dataset.py` | Synthetische Daten und Aufteilung in Train/Validation/Test |
| `train_network.py` | Netzwerk aufbauen, trainieren und evaluieren |
| `gradient_check.py` | Analytische mit numerischen Gradienten vergleichen |

Ältere, auskommentierte Experimente bleiben vorerst bewusst erhalten. Sie dokumentieren Entwicklungsschritte und können später in einen eigenen `experiments/`-Bereich umziehen.

## Ausführen

Voraussetzung: Python und NumPy.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy
python train_network.py
python gradient_check.py
```

## Ergebnisse

Ein reproduzierbarer Trainingslauf mit `np.random.seed(42)`, 10 Epochen und Lernrate `0.0001` auf 1'000 synthetischen Beispielen (700 Training / 150 Validation / 150 Test) ergab:

| Metrik | Ergebnis |
| --- | ---: |
| Training-MSE, Epoche 1 | 5.331548 |
| Training-MSE, Epoche 10 | 0.036443 |
| Validation-MSE | 0.039623 |
| Test-MSE | 0.043686 |

Bei einer vorherigen **manuell gewählten** Initialisierung betrug der Training-MSE nach 10 Epochen `9.277177` und der Validation-MSE `8.152952`. Der Vergleich illustriert den Einfluss der Initialisierung **bei diesen konkreten Starts**, nicht die allgemeine Überlegenheit eines einzelnen Laufs.

### Gradient Check

Die analytischen Gradienten der eigenen `backward()`-Implementierung wurden gegen zentrale numerische Differenzen geprüft:

```text
numerischer Gradient ≈ [L(w + epsilon) - L(w - epsilon)] / (2 * epsilon)
epsilon = 1e-5
Toleranz (absolute Abweichung) = 1e-6
```

Ergebnis: **13/13 trainierbare Parameter bestanden** für jede von zwei Testeingaben:

- `x = [2, 3]`, Ziel `8`: Hidden-Neuronen 1 und 2 aktiv, Neuron 3 inaktiv.
- `x = [-2, -3]`, Ziel `-8`: Hidden-Neuron 3 aktiv, Neuronen 1 und 2 inaktiv.

Damit wurden unterschiedliche ReLU-Aktivierungsmuster abgedeckt. Ein Gradient Check testet konkrete Zustände und ist kein formaler Beweis für alle möglichen Eingaben.

## Erkenntnisse

- Identische Anfangsgewichte können symmetrisches Lernen von Neuronen verursachen.
- Die Gewichtsinitialisierung beeinflusst das Trainingsverhalten erheblich.
- ReLU blockiert bei negativen Voraktivierungen den Gradienten zu früheren Schichten für das betreffende Beispiel.
- Ein sinkender Trainings-Loss allein belegt noch nicht, dass Backpropagation korrekt ist; numerische Gradient Checks helfen bei der Verifikation.
- Validation dient der Modellentwicklung, während das Testset für die abschliessende, möglichst unabhängige Bewertung reserviert bleibt.

## Grenzen und mögliche spätere Schritte

Dies ist bewusst ein kleines didaktisches Netzwerk: Einzelsample-SGD, eine Hidden Layer, ReLU, MSE und eine synthetische lineare Funktion. Mögliche **spätere** Erweiterungen sind Mini-Batches, weitere Aktivierungsfunktionen, nichtlineare Datensätze, automatisierte Tests sowie Visualisierung. Diese sind **nicht erforderlich**, um das aktuelle Grundlagenprojekt abzuschliessen.

## Projektstatus

**Grundlagenprojekt abgeschlossen:** Implementierung, reproduzierbares Training, separate Evaluation und Gradient Checks sind vorhanden. Das Repository bleibt als dokumentiertes Learning Lab erhalten.
