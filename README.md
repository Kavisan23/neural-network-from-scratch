
# Neural Network from Scratch

**Learning by Building, Experimenting & Visualising**

[English](#english) | [Deutsch](#deutsch)

---

<a id="english"></a>

# English

## 1. Project Overview

### Learning by Building

This project is part of my personal **Learning Lab**, where I explore complex concepts by building, testing, and visualising them.

My goal was not simply to train a neural network, but to understand how it works internally: from individual neurons and matrix operations to backpropagation, gradient descent, and model evaluation.

I implemented the core calculations myself using **Python and NumPy**, without relying on deep learning frameworks.

The learning process is just as important as the final implementation. This repository therefore includes experiments, intermediate steps, observations, and detailed learning notes.

These projects document my current understanding rather than finished, production-ready products. They may contain simplifications, mistakes, or missing features. **Feedback and constructive criticism are always welcome.**

## 2. What I Built

### Neural Network Implementation

The final Python implementation consists of:

- A `DenseLayer` class with forward and backward propagation.
- ReLU activation and its derivative.
- A modular `NeuralNetwork` class.
- Mean Squared Error (MSE) for regression.
- Stochastic Gradient Descent (SGD).
- He Normal weight initialisation.
- Reproducible initialisation using a fixed random seed.
- Training, validation, and test datasets.
- Numerical gradient checking.

### Architecture

```text
Input Layer (2 features)
         |
         v
   DenseLayer(2, 3)
         |
         v
        ReLU
         |
         v
   DenseLayer(3, 1)
         |
         v
   Linear Prediction
```

The network contains **13 trainable parameters**.

The synthetic dataset follows the relationship:

\[
y = x_1 + 2x_2
\]

This deliberately simple regression task allows the implementation to be investigated and verified without introducing unnecessary complexity.

### Main Files

| File | Purpose |
|---|---|
| `dense_layer.py` | Dense layers, ReLU, and neural network |
| `regression_dataset.py` | Dataset generation and splitting |
| `train_network.py` | Network training and evaluation |
| `gradient_check.py` | Numerical verification of gradients |
| `initialization_experiment.py` | Weight initialisation experiments |
| `learning_rate_experiment.py` | Learning-rate experiments |
| `mini_batch_training.py` | Mini-batch training experiments |
| `early_stopping.py` | Early stopping experiments |

The repository also contains smaller Python experiments developed throughout the learning process.

## 3. Learning Journey

I documented my learning process in **eight detailed chapters**, originally written in Obsidian and later prepared for GitHub.

The chapters are written in German and include mathematical explanations, Python implementations, diagrams, experiments, and personal observations.

| Chapter | Topic | Documentation |
|---|---|---|
| 01 | Artificial Neuron | [Read Chapter 01](docs/01_Das_künstliche_Neuron.md) |
| 02 | From Neurons to Neural Layers | [Read Chapter 02](docs/02_Vom_einzelnen_Neuron_zur_neuronalen_Schicht.md) |
| 03 | Loss Functions | [Read Chapter 03](docs/03_Loss_Functions_-_Wie_misst_man_einen_Fehler.md) |
| 04 | Derivatives, Gradients & Gradient Descent | [Read Chapter 04](docs/04_Ableitungen_Gradienten_und_GradientDescent.md) |
| 05 | Backpropagation | [Read Chapter 05](docs/05_Backpropagation.md) |
| 06 | Training Data & Generalisation | [Read Chapter 06](docs/06_Trainingsdaten_und_Generalisierung.md) |
| 07 | Analysing & Improving Training | [Read Chapter 07](docs/07_Training_analysieren_und_verbessern.md) |
| 08 | Complete Neural Network from Scratch | [Read Chapter 08](docs/08_vollständiges_NN_from_Scratch.md) |

## 4. Experiments & Findings

### Training and Initialisation

I investigated how different weight initialisations, learning rates, and training procedures influence the optimisation process.

For example, manually chosen initial weights produced considerably weaker training results than a later run using He initialisation.

These experiments demonstrated why initialisation and optimisation settings matter, without establishing the general superiority of a method from a single comparison.

### Recorded Results

One reproducible experiment used:

- Random seed: `42`
- Learning rate: `0.0001`
- Epochs: `10`
- Training samples: `700`
- Validation samples: `150`
- Test samples: `150`

| Metric | MSE |
|---|---:|
| Training – Epoch 1 | 5.331548 |
| Training – Epoch 10 | 0.036443 |
| Validation | 0.039623 |
| Test | 0.043686 |

An earlier run with manually selected weights reached a training MSE of `9.277177` and validation MSE of `8.152952` after 10 epochs.

### Gradient Verification

I compared analytical gradients calculated through backpropagation with numerical approximations using central differences:

\[
\frac{\partial L}{\partial w}
\approx
\frac{L(w+\varepsilon)-L(w-\varepsilon)}{2\varepsilon}
\]

With `epsilon = 1e-5` and an absolute tolerance of `1e-6`, **all 13 parameter gradients passed for two tested inputs** with different ReLU activation patterns.

This supports the correctness of the implementation for those tested states, but is not a formal proof for all inputs.

### What I Learned

- Weight initialisation strongly influences training behaviour.
- ReLU can block gradients for inactive neurons.
- Learning rates affect training stability and convergence.
- A decreasing training loss does not guarantee correct gradient calculations.
- Numerical gradient checks are valuable for debugging backpropagation.
- Validation and test datasets serve different purposes.
- Good training performance does not automatically imply generalisation.

The most important insight was that **understanding why a network learns is more valuable than only observing that its loss decreases**.

## 5. Digital Playground

After developing the neural network in Python, I wanted to explore the same mathematical concepts visually.

This led to a separate project called **Digital Playground**.

It contains eight interactive modules implemented with HTML, CSS, JavaScript, and SVG:

| Chapter | Interactive Module |
|---|---|
| 01 | Single Neuron |
| 02 | Activation Functions |
| 03 | Matrix & Layer |
| 04 | Network Visualizer |
| 05 | Loss Functions |
| 06 | Gradient Descent |
| 07 | Backpropagation |
| 08 | Training Explorer |

Visitors can modify inputs, inspect weights and activations, observe gradients, and follow the learning process.

The Training Explorer includes loss curves, training diagnostics, test evaluation, and numerical gradient checking.

The browser-based Training Explorer uses a **2 → 4 → 1** architecture, while the final Python implementation uses **2 → 3 → 1**. They are independent educational implementations.

**Explore:** [Digital Playground](https://kavisan.ch/learning-lab/overview.html)

---

<a id="deutsch"></a>

# Deutsch

## 1. Projektübersicht

### Lernen durch Machen

Dieses Projekt ist Teil meines persönlichen **Learning Labs**, in dem ich komplexe technische und mathematische Konzepte durch eigenes Implementieren, Experimentieren und Visualisieren untersuche.

Mein Ziel war es nicht, einfach ein neuronales Netzwerk zu trainieren. Ich wollte verstehen, **wie und weshalb es funktioniert**.

Dafür habe ich die Grundlagen schrittweise untersucht: vom künstlichen Neuron über Matrizen und Aktivierungsfunktionen bis zu Backpropagation, Gradient Descent und Modellvalidierung.

Die Kernberechnungen habe ich selbst mit **Python und NumPy** umgesetzt, ohne Deep-Learning-Frameworks zu verwenden.

Der Lernprozess ist dabei genauso wichtig wie das Endergebnis. Deshalb dokumentiert dieses Repository nicht nur die finale Implementierung, sondern auch Experimente, Zwischenschritte, Beobachtungen und Erkenntnisse.

Die Projekte spiegeln meinen aktuellen Wissensstand wider und sind keine produktionsreifen Anwendungen. Sie können Vereinfachungen, Fehler oder fehlende Funktionen enthalten. **Konstruktives Feedback und Verbesserungsvorschläge sind jederzeit willkommen.**

## 2. Was ich entwickelt habe

### Neuronales Netzwerk

Die finale Python-Implementierung beinhaltet:

- Eine `DenseLayer`-Klasse für Forward und Backward Propagation.
- Die ReLU-Aktivierungsfunktion und ihre Ableitung.
- Eine modulare `NeuralNetwork`-Klasse.
- Mean Squared Error (MSE) als Fehlerfunktion.
- Stochastic Gradient Descent (SGD).
- He-Normal-Gewichtsinitialisierung.
- Reproduzierbare Initialisierung mit einem festen Seed.
- Trainings-, Validierungs- und Testdatensätze.
- Numerische Überprüfung der Gradienten.

### Netzwerkarchitektur

```text
Eingabe (2 Merkmale)
         |
         v
   DenseLayer(2, 3)
         |
         v
        ReLU
         |
         v
   DenseLayer(3, 1)
         |
         v
   Lineare Vorhersage
```

Das Netzwerk besitzt **13 trainierbare Parameter**.

Der synthetische Datensatz basiert auf der Funktion:

\[
y = x_1 + 2x_2
\]

Die lineare Aufgabe wurde bewusst gewählt, um die mathematischen Zusammenhänge und die korrekte Funktionsweise der Implementierung nachvollziehbar zu untersuchen.

### Wichtige Python-Dateien

| Datei | Funktion |
|---|---|
| `dense_layer.py` | Dense Layers, ReLU und Netzwerkarchitektur |
| `regression_dataset.py` | Datengenerierung und Aufteilung |
| `train_network.py` | Training und Evaluation |
| `gradient_check.py` | Numerische Gradientenüberprüfung |
| `initialization_experiment.py` | Experimente zur Gewichtsinitialisierung |
| `learning_rate_experiment.py` | Experimente zur Lernrate |
| `mini_batch_training.py` | Experimente mit Mini-Batches |
| `early_stopping.py` | Experimente mit Early Stopping |

Weitere Python-Skripte dokumentieren einzelne Lernschritte und frühere Implementierungen.

## 3. Meine Lernreise

Den gesamten Lernprozess habe ich in **acht ausführlichen Kapiteln** dokumentiert.

Die Notizen entstanden ursprünglich in Obsidian und wurden anschliessend für GitHub aufbereitet.

Sie enthalten mathematische Herleitungen, Python-Code, Visualisierungen, Experimente und persönliche Erkenntnisse.

| Kapitel | Thema | Dokumentation |
|---|---|---|
| 01 | Das künstliche Neuron | [Kapitel 01](docs/01_Das_künstliche_Neuron.md) |
| 02 | Vom Neuron zur neuronalen Schicht | [Kapitel 02](docs/02_Vom_einzelnen_Neuron_zur_neuronalen_Schicht.md) |
| 03 | Loss Functions | [Kapitel 03](docs/03_Loss_Functions_-_Wie_misst_man_einen_Fehler.md) |
| 04 | Ableitungen, Gradienten und Gradient Descent | [Kapitel 04](docs/04_Ableitungen_Gradienten_und_GradientDescent.md) |
| 05 | Backpropagation | [Kapitel 05](docs/05_Backpropagation.md) |
| 06 | Trainingsdaten und Generalisierung | [Kapitel 06](docs/06_Trainingsdaten_und_Generalisierung.md) |
| 07 | Training analysieren und verbessern | [Kapitel 07](docs/07_Training_analysieren_und_verbessern.md) |
| 08 | Vollständiges neuronales Netzwerk | [Kapitel 08](docs/08_vollständiges_NN_from_Scratch.md) |

## 4. Experimente und Erkenntnisse

### Training und Initialisierung

Während der Entwicklung habe ich untersucht, welchen Einfluss unterschiedliche Gewichtsinitialisierungen, Lernraten und Trainingsverfahren auf die Optimierung haben.

Ein Experiment mit manuell gewählten Anfangsgewichten führte zu deutlich schlechteren Ergebnissen als ein späterer Lauf mit He-Initialisierung.

Das verdeutlichte mir, dass Initialisierung und Optimierung wesentliche Bestandteile des Lernprozesses sind. Ein einzelner Vergleich beweist allerdings nicht die allgemeine Überlegenheit einer Methode.

### Trainingsergebnisse

Ein reproduzierbarer Trainingslauf verwendete:

- Seed: `42`
- Lernrate: `0.0001`
- Epochen: `10`
- Trainingsbeispiele: `700`
- Validierungsbeispiele: `150`
- Testbeispiele: `150`

| Kennzahl | MSE |
|---|---:|
| Training – Epoche 1 | 5.331548 |
| Training – Epoche 10 | 0.036443 |
| Validierung | 0.039623 |
| Test | 0.043686 |

Mit einer früheren manuellen Initialisierung lag der Training-MSE nach 10 Epochen bei `9.277177` und der Validation-MSE bei `8.152952`.

### Numerische Gradientenüberprüfung

Um die Backpropagation-Implementierung zu kontrollieren, habe ich analytische Gradienten mit numerischen Approximationen verglichen.

Dafür verwendete ich zentrale Differenzen:

\[
\frac{\partial L}{\partial w}
\approx
\frac{L(w+\varepsilon)-L(w-\varepsilon)}{2\varepsilon}
\]

Mit `epsilon = 1e-5` und einer absoluten Toleranz von `1e-6` haben **alle 13 Parameter bei zwei getesteten Eingaben** die Kontrolle bestanden.

Die beiden Eingaben erzeugten unterschiedliche ReLU-Aktivierungsmuster.

Diese Ergebnisse stützen die Korrektheit der berechneten Gradienten für die untersuchten Zustände, ersetzen jedoch keinen allgemeinen mathematischen Beweis.

### Was ich gelernt habe

- Die Initialisierung der Gewichte beeinflusst das Trainingsverhalten erheblich.
- ReLU kann bei inaktiven Neuronen den Gradientenfluss blockieren.
- Die Lernrate beeinflusst die Stabilität und Konvergenz des Trainings.
- Ein sinkender Trainings-Loss bedeutet nicht automatisch, dass alle Berechnungen korrekt sind.
- Numerische Gradient Checks helfen dabei, Backpropagation zu überprüfen.
- Training, Validation und Test erfüllen unterschiedliche Aufgaben.
- Gute Trainingsergebnisse bedeuten nicht automatisch, dass ein Modell zuverlässig generalisiert.

Eine besonders wichtige Erkenntnis war für mich:

**Es reicht nicht zu beobachten, dass ein neuronales Netzwerk lernt. Ich möchte verstehen, weshalb es lernt und unter welchen Bedingungen es nicht funktioniert.**

## 5. Digital Playground

Nach der Python-Implementierung wollte ich die mathematischen Zusammenhänge zusätzlich visuell und interaktiv untersuchen.

Daraus entstand mein zweites Projekt: **Digital Playground**.

Die Anwendung besteht aus acht interaktiven Modulen, die ich mit HTML, CSS, JavaScript und SVG umgesetzt habe.

| Kapitel | Interaktives Modul |
|---|---|
| 01 | Single Neuron |
| 02 | Activation Functions |
| 03 | Matrix & Layer |
| 04 | Network Visualizer |
| 05 | Loss Functions |
| 06 | Gradient Descent |
| 07 | Backpropagation |
| 08 | Training Explorer |

Die Visualisierungen ermöglichen es, Eingabewerte zu verändern, Gewichte und Aktivierungen zu untersuchen und den Trainingsprozess unmittelbar zu beobachten.

Der Training Explorer enthält unter anderem Loss-Kurven, Trainingsdiagnostik, eine Testdatenauswertung und numerische Gradient Checks.

Der browserbasierte Training Explorer verwendet eine **2 → 4 → 1**-Architektur, während die finale Python-Implementierung mit **2 → 3 → 1** arbeitet. Es handelt sich um zwei eigenständige Lernimplementierungen.

**Interaktiv ausprobieren:** [Digital Playground](https://kavisan.ch/learning-lab/overview.html)

---

## Run the Project / Projekt ausführen

Requirements / Voraussetzungen: Python und NumPy.

```powershell
git clone https://github.com/Kavisan23/neural-network-from-scratch.git
cd neural-network-from-scratch

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install numpy

python train_network.py
python gradient_check.py
```

## Limitations & Future Work / Grenzen und Ausblick

**EN:** This repository is an educational project, not a production-ready deep learning library. Future experiments may explore nonlinear datasets, further activation functions, additional architectures, and automated testing. The existing intermediate scripts are intentionally preserved as part of the learning process.

**DE:** Dieses Repository ist ein Lernprojekt und keine produktionsreife Deep-Learning-Bibliothek. Mögliche Erweiterungen sind nichtlineare Datensätze, zusätzliche Aktivierungsfunktionen, weitere Netzwerkarchitekturen und automatisierte Tests. Die bisherigen Experimente bleiben bewusst als Teil des Lernprozesses erhalten.

## Project Status / Projektstatus

**EN:** The foundational project is complete. The repository remains open for improvements, corrections, and new experiments.

**DE:** Das Grundlagenprojekt ist abgeschlossen. Das Repository bleibt offen für Verbesserungen, Korrekturen und weitere Experimente.

---

**Learning Lab · Kavisan Nagarajah**

[Portfolio](https://kavisan.ch) · [GitHub](https://github.com/Kavisan23)
