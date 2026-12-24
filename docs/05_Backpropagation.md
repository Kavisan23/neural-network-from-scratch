## 5.1 Warum benötigt ein neuronales Netz Backpropagation?

In Kapitel 2 wurde ein mehrschichtiges neuronales Netzwerk aufgebaut. Mithilfe von Matrixmultiplikationen und Aktivierungsfunktionen konnte aus einem Eingabevektor eine Vorhersage berechnet werden.

In Kapitel 3 wurde anschliessend untersucht, wie sich der Vorhersagefehler mithilfe einer Loss Function messen lässt.

Kapitel 4 zeigte, wie Ableitungen und Gradient Descent verwendet werden können, um die Gewichte und Bias-Werte eines einzelnen Neurons gezielt anzupassen.

Bisher wurden die Gradienten jedoch nur für ein einzelnes Neuron ohne Aktivierungsfunktion berechnet.

Was passiert, wenn ein neuronales Netzwerk mehrere Schichten besitzt und jedes Gewicht die endgültige Vorhersage über mehrere Zwischenberechnungen beeinflusst?

Unser bisheriges Netzwerk besitzt die Architektur:

$$
2\rightarrow3\rightarrow2\rightarrow1
$$

Die Gewichte der ersten Schicht beeinflussen zunächst die Aktivierungen dieser Schicht. Diese werden von der zweiten Schicht verarbeitet, bevor die letzte Schicht den endgültigen Ausgabewert berechnet.

Der Loss hängt somit indirekt von allen Gewichten und Bias-Werten ab.

Für das Training müssen wir bestimmen, wie sich eine Änderung dieser Parameter auf den Loss auswirkt.

Dafür verwenden wir **Backpropagation**.

Backpropagation ist ein Verfahren, das mithilfe der Kettenregel die Gradienten eines neuronalen Netzwerks effizient berechnet. Dabei wird der Einfluss des Loss schrittweise von der letzten Schicht zur ersten Schicht zurückgeführt.

### Forward Pass und Backward Pass

Beim Forward Pass werden die Eingaben durch das Netzwerk verarbeitet.

Für eine vollständig verbundene Schicht gilt:

$$
\mathbf{z}=W\mathbf{x}+\mathbf{b}
$$

Anschliessend wird die Aktivierungsfunktion angewendet:

$$
\mathbf{a}=f(\mathbf{z})
$$

Die Ausgabe einer Schicht dient als Eingabe für die nächste Schicht.

Beim Backward Pass wird dagegen untersucht, wie die einzelnen Berechnungen den Loss beeinflussen.

Dazu werden insbesondere die Gradienten nach den Gewichten und Bias-Werten benötigt:

$$
\frac{\partial L}{\partial W}
\qquad
\frac{\partial L}{\partial\mathbf{b}}
$$

Diese Gradienten werden anschliessend von einem Optimierungsverfahren wie Gradient Descent verwendet.

Dabei ist eine wichtige Unterscheidung zu beachten:

- **Backpropagation:** Berechnet die Gradienten der Loss Function bezüglich der Netzwerkparameter.
- **Gradient Descent:** Verwendet diese Gradienten, um die Netzwerkparameter zu aktualisieren.

Backpropagation verändert selbst keine Gewichte.

**Erkenntnis:** Bei einem mehrschichtigen neuronalen Netzwerk beeinflussen die Parameter den Loss über mehrere aufeinanderfolgende Berechnungen. Backpropagation ermöglicht es, diese Abhängigkeiten mithilfe der Kettenregel rückwärts zu verfolgen und die benötigten Gradienten effizient zu berechnen.

---

## 5.2 Die Kettenregel durch mehrere Neuronen anwenden

In Kapitel 4 wurde die Kettenregel bereits verwendet, um die Ableitung einer zusammengesetzten Funktion zu bestimmen.

Für eine Funktion

$$
y=f(g(x))
$$

gilt:

$$
\frac{dy}{dx}=f'(g(x))\cdot g'(x)
$$

Dasselbe Prinzip kann auf mehrere miteinander verbundene Neuronen angewendet werden.

### Ein vereinfachtes Netzwerk mit zwei Gewichten

Wir betrachten zunächst ein Netzwerk mit einer Eingabe, einem versteckten Neuron und einem Ausgabeneuron.

Um die Berechnung übersichtlich zu halten, verzichten wir vorerst auf Bias-Werte und Aktivierungsfunktionen.

Die erste Berechnung lautet:

$$
h=w_1x
$$

Der versteckte Wert $h$ wird anschliessend an das zweite Neuron weitergegeben:

$$
\hat y=w_2h
$$

Aus der Vorhersage wird der quadratische Fehler berechnet:

$$
L=(\hat y-y)^2
$$

Wir verwenden folgende Werte:

$$
x=2,\qquad w_1=0.5,\qquad w_2=0.4,\qquad y=1
$$

### Forward Pass

Zunächst wird der versteckte Wert berechnet:

$$
h=0.5\cdot2=\boxed{1}
$$

Anschliessend entsteht die Vorhersage:

$$
\hat y=0.4\cdot1=\boxed{0.4}
$$

Der Loss beträgt:

$$
\begin{aligned}
L&=(0.4-1)^2\\
&=(-0.6)^2\\
&=\boxed{0.36}
\end{aligned}
$$

Damit kennen wir den Vorhersagefehler.

Allerdings wissen wir noch nicht, wie die beiden Gewichte verändert werden müssen.

### Den Gradienten des zweiten Gewichts berechnen

Wir beginnen beim Loss und leiten nach der Vorhersage ab:

$$
\frac{\partial L}{\partial\hat y}=2(\hat y-y)
$$

Mit unseren Werten ergibt sich:

$$
\begin{aligned}
\frac{\partial L}{\partial\hat y}
&=2(0.4-1)\\
&=\boxed{-1.2}
\end{aligned}
$$

Das zweite Gewicht beeinflusst die Vorhersage direkt:

$$
\hat y=w_2h
$$

Die partielle Ableitung nach $w_2$ lautet:

$$
\frac{\partial\hat y}{\partial w_2}=h
$$

Mit der Kettenregel erhalten wir:

$$
\frac{\partial L}{\partial w_2}
= \frac{\partial L}{\partial\hat y}
\cdot \frac{\partial\hat y}{\partial w_2}
$$

Einsetzen:

$$
\begin{aligned}
\frac{\partial L}{\partial w_2}
&=-1.2\cdot1\\
&=\boxed{-1.2}
\end{aligned}
$$

Der negative Gradient zeigt, dass eine kleine Erhöhung des zweiten Gewichts den Loss zunächst verringern würde.

### Den Gradienten zum versteckten Neuron zurückführen

Das erste Gewicht beeinflusst den Loss nicht direkt. Sein Einfluss verläuft über den versteckten Wert $h$.

Deshalb berechnen wir zunächst die Ableitung des Loss nach $h$:

$$
\frac{\partial L}{\partial h}
= \frac{\partial L}{\partial\hat y}
\cdot \frac{\partial\hat y}{\partial h}
$$

Da

$$
\hat y=w_2h
$$

gilt:

$$
\frac{\partial\hat y}{\partial h}=w_2
$$

Somit:

$$
\begin{aligned}
\frac{\partial L}{\partial h}
&=-1.2\cdot0.4\\
&=\boxed{-0.48}
\end{aligned}
$$

Dieser Gradient beschreibt, wie sich der Loss bei einer kleinen Änderung des versteckten Wertes verändern würde.

### Den Gradienten des ersten Gewichts berechnen

Für die erste Berechnung gilt:

$$
h=w_1x
$$

Daher:

$$
\frac{\partial h}{\partial w_1}=x
$$

Mit der Kettenregel folgt:

$$
\frac{\partial L}{\partial w_1}
= \frac{\partial L}{\partial h}
\cdot \frac{\partial h}{\partial w_1}
$$

Einsetzen:

$$
\begin{aligned}
\frac{\partial L}{\partial w_1}
&=-0.48\cdot2\\
&=\boxed{-0.96}
\end{aligned}
$$

Damit sind beide Gradienten bekannt:

$$
\boxed{
\frac{\partial L}{\partial w_1}=-0.96
\qquad
\frac{\partial L}{\partial w_2}=-1.2
}
$$

Obwohl sich das erste Gewicht weiter vom Ausgabeneuron entfernt befindet, lässt sich sein Einfluss auf den Loss berechnen.

### Gewichte mit Gradient Descent aktualisieren

Wir verwenden eine Lernrate von:

$$
\eta=0.1
$$

Die Aktualisierungsregel aus Kapitel 4 lautet:

$$
w_{\text{neu}}=w_{\text{alt}}-\eta\frac{\partial L}{\partial w}
$$

Für das erste Gewicht:

$$
\begin{aligned}
w_{1,\text{neu}}
&=0.5-0.1(-0.96)\\
&=\boxed{0.596}
\end{aligned}
$$

Für das zweite Gewicht:

$$
\begin{aligned}
w_{2,\text{neu}}
&=0.4-0.1(-1.2)\\
&=\boxed{0.52}
\end{aligned}
$$

Nun berechnen wir mit den neuen Gewichten erneut den Forward Pass:

$$
h_{\text{neu}}=0.596\cdot2=1.192
$$

$$
\hat y_{\text{neu}}=0.52\cdot1.192=0.61984
$$

Der neue Loss beträgt:

$$
\begin{aligned}
L_{\text{neu}}
&=(0.61984-1)^2\\
&=\boxed{0.1445216256}
\end{aligned}
$$

| Grösse | Vorher | Nachher |
|---|---:|---:|
| Gewicht $w_1$ | 0.5 | 0.596 |
| Gewicht $w_2$ | 0.4 | 0.52 |
| Vorhersage | 0.4 | 0.61984 |
| Loss | 0.36 | 0.1445216256 |

Der Loss wurde durch einen einzigen Gradient-Descent-Schritt reduziert.

Die Berechnungen wurden in `backpropagation.py` implementiert und mit Python überprüft.

**Erkenntnis:** Die Kettenregel ermöglicht es, den Einfluss früherer Gewichte auf den Loss zu berechnen. Dazu werden die Gradienten schrittweise von der Ausgabe zu den vorherigen Berechnungen zurückgeführt. Dieses Prinzip bildet die Grundlage der Backpropagation.

---

## 5.3 Backpropagation mit Matrizen

In unserem ersten Beispiel wurden die Gradienten für zwei einzelne Gewichte berechnet.

Ein mehrschichtiges neuronales Netzwerk besitzt jedoch mehrere Neuronen pro Schicht. Jedes Neuron besitzt eigene Gewichte und einen eigenen Bias.

Wie lassen sich die Gradienten einer ganzen neuronalen Schicht berechnen, ohne jedes Gewicht einzeln abzuleiten?

Dafür verwenden wir die Matrixdarstellung aus Kapitel 2.

### Eine vollständig verbundene Schicht

Wir betrachten eine Schicht mit drei Eingaben und zwei Neuronen.

Der Forward Pass lautet:

$$
\mathbf{z}=W\mathbf{x}+\mathbf{b}
$$

Die Gewichtsmatrix besitzt zwei Zeilen und drei Spalten:

$$
W\in\mathbb{R}^{2\times3}
$$

Der Eingabevektor enthält drei Werte:

$$
\mathbf{x}\in\mathbb{R}^{3}
$$

Da die Schicht zwei Neuronen besitzt, enthält der Bias-Vektor zwei Werte:

$$
\mathbf{b}\in\mathbb{R}^{2}
$$

Für die Gewichtsmatrix verwenden wir:

$$
W=
\begin{bmatrix}
0.4 & -0.2 & 0.6\\
-0.3 & 0.5 & 0.2
\end{bmatrix}
$$

### Der Delta-Vektor

Beim Backward Pass benötigen wir die Ableitung des Loss nach den gewichteten Summen der Schicht.

Diesen Gradienten bezeichnen wir als **Delta-Vektor**:

$$
\boxed{
\boldsymbol{\delta} = \frac{\partial L}{\partial\mathbf{z}}
}
$$

Der Delta-Vektor enthält für jedes Neuron einen Wert.

Für unsere Beispielberechnung verwenden wir:

$$
\boldsymbol{\delta} =
\begin{bmatrix}
0.5\\
-0.2
\end{bmatrix}
$$

Der erste Wert beschreibt die lokale Änderung des Loss bezüglich der gewichteten Summe des ersten Neurons. Der zweite Wert beschreibt entsprechend den Einfluss der gewichteten Summe des zweiten Neurons.

### Die Gewichtsgradienten berechnen

Für eine einzelne Verbindung von Eingabe $x_j$ zu Neuron $i$ gilt:

$$
z_i=\sum_j w_{ij}x_j+b_i
$$

Die Ableitung der gewichteten Summe nach dem zugehörigen Gewicht lautet:

$$
\frac{\partial z_i}{\partial w_{ij}}=x_j
$$

Mithilfe der Kettenregel erhalten wir:

$$
\frac{\partial L}{\partial w_{ij}}
= \frac{\partial L}{\partial z_i}
\cdot \frac{\partial z_i}{\partial w_{ij}}
$$

Daher:

$$
\boxed{
\frac{\partial L}{\partial w_{ij}}=\delta_i x_j
}
$$

Die Gradienten aller Gewichte lassen sich somit durch ein äusseres Produkt (*Outer Product*) berechnen:

$$
\boxed{
\frac{\partial L}{\partial W} = \boldsymbol{\delta}\mathbf{x}^{T}
}
$$

Wir verwenden den Eingabevektor:

$$
\mathbf{x}=
\begin{bmatrix}
2\\
3\\
4
\end{bmatrix}
$$

Daraus ergibt sich:

$$
\begin{aligned}
\frac{\partial L}{\partial W}
&=
\begin{bmatrix}
0.5\\
-0.2
\end{bmatrix}
\begin{bmatrix}
2 & 3 & 4
\end{bmatrix}\\
&=
\begin{bmatrix}
1 & 1.5 & 2\\
-0.4 & -0.6 & -0.8
\end{bmatrix}
\end{aligned}
$$

Die Gradientenmatrix besitzt dieselbe Dimension wie die Gewichtsmatrix:

$$
\frac{\partial L}{\partial W}
\in\mathbb{R}^{2\times3}
$$

Das ist notwendig, weil jedes Gewicht seinen eigenen Gradienten besitzt.

### Die Bias-Gradienten berechnen

Für den Bias des Neurons $i$ gilt:

$$
\frac{\partial z_i}{\partial b_i}=1
$$

Deshalb ergibt sich:

$$
\frac{\partial L}{\partial b_i}
= \frac{\partial L}{\partial z_i}\cdot1
= \delta_i
$$

In Vektorschreibweise:

$$
\boxed{
\frac{\partial L}{\partial\mathbf{b}} = \boldsymbol{\delta}
}
$$

Für unser Beispiel:

$$
\frac{\partial L}{\partial\mathbf{b}} =
\begin{bmatrix}
0.5\\
-0.2
\end{bmatrix}
$$

Damit sind die Gradienten aller Gewichte und Bias-Werte der Schicht bekannt.

### Den Gradienten zur vorherigen Schicht zurückführen

Neben den Parametergradienten benötigen wir den Einfluss der Schichteingaben auf den Loss.

Das ist notwendig, weil die Eingaben einer Schicht häufig aus einer vorherigen neuronalen Schicht stammen.

Für eine Eingabe $x_j$ gilt:

$$
\frac{\partial L}{\partial x_j}
= \sum_i\frac{\partial L}{\partial z_i}w_{ij}
$$

In Matrixschreibweise lässt sich diese Berechnung zusammenfassen:

$$
\boxed{
\frac{\partial L}{\partial\mathbf{x}} = W^T\boldsymbol{\delta}
}
$$

Dafür wird die Gewichtsmatrix transponiert:

$$
W^T=
\begin{bmatrix}
0.4 & -0.3\\
-0.2 & 0.5\\
0.6 & 0.2
\end{bmatrix}
$$

Anschliessend erfolgt eine Matrix-Vektor-Multiplikation:

$$
\begin{aligned}
\frac{\partial L}{\partial\mathbf{x}}
&=
\begin{bmatrix}
0.4 & -0.3\\
-0.2 & 0.5\\
0.6 & 0.2
\end{bmatrix}
\begin{bmatrix}
0.5\\
-0.2
\end{bmatrix}\\
&=
\begin{bmatrix}
0.26\\
-0.20\\
0.26
\end{bmatrix}
\end{aligned}
$$

Der resultierende Gradient besitzt drei Elemente.

Das entspricht der Anzahl der Eingaben unserer Schicht.

### Python-Implementierung

Die Berechnungen wurden mit NumPy in `matrix_gradients.py` umgesetzt:

```python
import numpy as np

x = np.array([2.0, 3.0, 4.0])
delta = np.array([0.5, -0.2])

W = np.array([
    [0.4, -0.2, 0.6],
    [-0.3, 0.5, 0.2]
])

dL_dW = np.outer(delta, x)
dL_db = delta.copy()
dL_dx = W.T @ delta
```

Die drei Operationen erfüllen unterschiedliche Aufgaben:

| Berechnung | NumPy | Shape |
|---|---|---|
| Gewichtsgradienten | `np.outer(delta, x)` | `(2, 3)` |
| Bias-Gradienten | `delta.copy()` | `(2,)` |
| Eingabegradienten | `W.T @ delta` | `(3,)` |

Das äussere Produkt kombiniert jeden Delta-Wert mit jedem Eingabewert. Die Matrixmultiplikation mit der transponierten Gewichtsmatrix berechnet dagegen die Gradienten der Eingaben.

Alle Ergebnisse wurden zuvor von Hand berechnet und mit Python überprüft.

**Erkenntnis:** Mithilfe von Matrixoperationen lassen sich die Gradienten einer ganzen neuronalen Schicht effizient berechnen. Die Gewichtsgradienten besitzen dieselbe Form wie die Gewichtsmatrix, während die Eingabegradienten an die vorherige Schicht weitergegeben werden können.

---

## 5.4 Die Ableitung der ReLU-Aktivierungsfunktion

Bisher haben wir die Gradienten für die lineare Transformation einer neuronalen Schicht betrachtet:

$$
\mathbf{z}=W\mathbf{x}+\mathbf{b}
$$

Unser Netzwerk verwendet jedoch zusätzlich die Aktivierungsfunktion ReLU.

Der vollständige Forward Pass einer Schicht lautet:

$$
\mathbf{a}=\operatorname{ReLU}(\mathbf{z})
$$

Da ReLU die Ausgabe beeinflusst, muss sie auch bei der Backpropagation berücksichtigt werden.

### Die ReLU-Ableitung

Die ReLU-Funktion ist definiert als:

$$
\operatorname{ReLU}(z)=\max(0,z)
$$

Positive Werte werden unverändert weitergegeben. Negative Werte werden auf null gesetzt.

Die Ableitung lautet für $z\neq0$:

$$
\operatorname{ReLU}'(z)=
\begin{cases}
0 & \text{für } z<0\\
1 & \text{für } z>0
\end{cases}
$$

Bei $z=0$ ist ReLU mathematisch nicht differenzierbar. In unserer Python-Implementierung verwenden wir dort den Subgradienten null.

### Beispiel mit drei Neuronen

Wir betrachten die gewichteten Summen:

$$
\mathbf{z}=
\begin{bmatrix}
0.5\\
-0.3\\
1.2
\end{bmatrix}
$$

Nach Anwendung von ReLU ergibt sich:

$$
\operatorname{ReLU}(\mathbf{z})=
\begin{bmatrix}
0.5\\
0\\
1.2
\end{bmatrix}
$$

Die Ableitung besitzt dagegen folgende Werte:

$$
\operatorname{ReLU}'(\mathbf{z})=
\begin{bmatrix}
1\\
0\\
1
\end{bmatrix}
$$

Hier ist zwischen der Aktivierungsfunktion und ihrer Ableitung zu unterscheiden.

ReLU liefert für positive Eingaben deren ursprünglichen Wert zurück. Die Ableitung beträgt dort jedoch eins.

### Den Gradienten durch ReLU zurückführen

Angenommen, aus der nachfolgenden Berechnung erhalten wir den Gradienten:

$$
\frac{\partial L}{\partial\mathbf{a}} =
\begin{bmatrix}
0.4\\
-0.6\\
0.2
\end{bmatrix}
$$

Gesucht ist der Gradient nach den gewichteten Summen:

$$
\frac{\partial L}{\partial\mathbf{z}}
$$

Mit der Kettenregel berechnen wir:

$$
\boxed{
\boldsymbol{\delta}
= \frac{\partial L}{\partial\mathbf{a}}
\odot \operatorname{ReLU}'(\mathbf{z})
}
$$

Das Symbol $\odot$ bezeichnet die elementweise Multiplikation.

Einsetzen:

$$
\begin{aligned}
\boldsymbol{\delta}
&=
\begin{bmatrix}
0.4\\
-0.6\\
0.2
\end{bmatrix}
\odot
\begin{bmatrix}
1\\
0\\
1
\end{bmatrix}\\
&=
\begin{bmatrix}
0.4\\
0\\
0.2
\end{bmatrix}
\end{aligned}
$$

Der zweite Gradient wird auf null gesetzt, weil das zugehörige Neuron einen negativen Wert vor der ReLU-Aktivierung besitzt.

### Python-Implementierung

Die Ableitung wurde in einer wiederverwendbaren Funktion implementiert:

```python
def relu_derivative(z):
    return (z > 0).astype(float)
```

Der Ausdruck `z > 0` prüft jeden Wert eines NumPy-Arrays.

Mit `.astype(float)` werden die Wahrheitswerte in `1.0` und `0.0` umgewandelt.

Die Kettenregel lässt sich anschliessend durch eine elementweise Multiplikation umsetzen:

```python
delta = dL_da * relu_derivative(z)
```

**Erkenntnis:** Die ReLU-Ableitung bestimmt, wie der Gradient durch die Aktivierungsfunktion zurückgeführt wird. Bei einer negativen gewichteten Summe wird der Gradient auf diesem Rechenweg blockiert. Bei einer positiven gewichteten Summe bleibt er unverändert.

---

## 5.5 Backpropagation durch mehrere Schichten

Nachdem wir die Gewichts-, Bias- und Eingabegradienten sowie die ReLU-Ableitung verstanden haben, können wir die Berechnungen zu einer wiederverwendbaren Funktion zusammenfassen.

### Eine Backward-Funktion implementieren

Die Funktion benötigt den Eingabevektor, die Gewichtsmatrix, die gewichteten Summen vor ReLU und den eingehenden Gradienten nach der Schichtausgabe.

```python
def backward_layer(x, W, z, dL_da):
    delta = dL_da * relu_derivative(z)

    dL_dW = np.outer(delta, x)
    dL_db = delta.copy()
    dL_dx = W.T @ delta

    return dL_dW, dL_db, dL_dx
```

Die Funktion führt vier Berechnungen durch:

1. Den eingehenden Gradienten durch ReLU zurückführen.
2. Die Gewichtsgradienten berechnen.
3. Die Bias-Gradienten bestimmen.
4. Die Eingabegradienten für die vorherige Schicht berechnen.

Für diese Implementierung wird ein einzelnes Trainingsbeispiel verarbeitet. Die Schicht verwendet ReLU als Aktivierungsfunktion.

### Zwei neuronale Schichten verbinden

Wir betrachten ein Netzwerk mit der Architektur:

$$
2\rightarrow3\rightarrow2
$$

Die erste Schicht verarbeitet zwei Eingaben und besitzt drei Neuronen.

Die zweite Schicht erhält drei Eingabewerte und besitzt zwei Neuronen.

Für die erste Schicht verwenden wir:

$$
\mathbf{x}=
\begin{bmatrix}
1\\
2
\end{bmatrix}
$$

$$
W_1=
\begin{bmatrix}
0.5 & 0\\
-0.3 & 0\\
0 & 0.6
\end{bmatrix}
$$

Die Bias-Werte sind zunächst null:

$$
\mathbf{b}_1=
\begin{bmatrix}
0\\
0\\
0
\end{bmatrix}
$$

Der Forward Pass liefert:

$$
\begin{aligned}
\mathbf{z}_1
&=W_1\mathbf{x}+\mathbf{b}_1\\
&=
\begin{bmatrix}
0.5\\
-0.3\\
1.2
\end{bmatrix}
\end{aligned}
$$

Nach ReLU:

$$
\mathbf{a}_1=
\begin{bmatrix}
0.5\\
0\\
1.2
\end{bmatrix}
$$

Die zweite Schicht verwendet:

$$
W_2=
\begin{bmatrix}
0.4 & -0.2 & 0.6\\
-0.3 & 0.5 & 0.2
\end{bmatrix}
$$

Auch hier setzen wir die Bias-Werte zunächst auf null.

Die Berechnung ergibt:

$$
\mathbf{z}_2=
\begin{bmatrix}
0.92\\
0.09
\end{bmatrix}
$$

Da beide Werte positiv sind, bleiben sie nach ReLU unverändert:

$$
\boxed{
\mathbf{a}_2=
\begin{bmatrix}
0.92\\
0.09
\end{bmatrix}
}
$$

### Den Gradienten rückwärts weitergeben

Zunächst betrachten wir einen vorgegebenen Gradienten der zweiten Schicht:

$$
\frac{\partial L}{\partial\mathbf{a}_2} =
\begin{bmatrix}
0.4\\
-0.6
\end{bmatrix}
$$

Da beide gewichteten Summen positiv sind, beträgt die ReLU-Ableitung für beide Neuronen eins.

Damit gilt:

$$
\boldsymbol{\delta}_2=
\begin{bmatrix}
0.4\\
-0.6
\end{bmatrix}
$$

Die Eingabegradienten der zweiten Schicht berechnen wir durch:

$$
\frac{\partial L}{\partial\mathbf{x}_2} = W_2^T\boldsymbol{\delta}_2
$$

Daraus ergibt sich:

$$
\boxed{
\frac{\partial L}{\partial\mathbf{x}_2} =
\begin{bmatrix}
0.34\\
-0.38\\
0.12
\end{bmatrix}
}
$$

Diese drei Werte können nun an die erste Schicht weitergegeben werden.

Warum ist das möglich?

Die Eingabe der zweiten Schicht ist gleichzeitig die Ausgabe der ersten Schicht:

$$
\mathbf{x}_2=\mathbf{a}_1
$$

Deshalb gilt:

$$
\boxed{
\frac{\partial L}{\partial\mathbf{x}_2} = \frac{\partial L}{\partial\mathbf{a}_1}
}
$$

Der Eingabegradient der zweiten Schicht ist somit der benötigte eingehende Gradient für die erste Schicht.

### Backpropagation der ersten Schicht

Für die erste Schicht gilt:

$$
\mathbf{z}_1=
\begin{bmatrix}
0.5\\
-0.3\\
1.2
\end{bmatrix}
$$

Ihre ReLU-Ableitung lautet:

$$
\operatorname{ReLU}'(\mathbf{z}_1)=
\begin{bmatrix}
1\\
0\\
1
\end{bmatrix}
$$

Der Delta-Vektor wird berechnet durch:

$$
\begin{aligned}
\boldsymbol{\delta}_1
&=
\begin{bmatrix}
0.34\\
-0.38\\
0.12
\end{bmatrix}
\odot
\begin{bmatrix}
1\\
0\\
1
\end{bmatrix}\\
&=
\begin{bmatrix}
0.34\\
0\\
0.12
\end{bmatrix}
\end{aligned}
$$

Daraus ergeben sich die Gewichtsgradienten:

$$
\begin{aligned}
\frac{\partial L}{\partial W_1}
&=\boldsymbol{\delta}_1\mathbf{x}^T\\
&=
\begin{bmatrix}
0.34\\
0\\
0.12
\end{bmatrix}
\begin{bmatrix}
1 & 2
\end{bmatrix}\\
&=
\begin{bmatrix}
0.34 & 0.68\\
0 & 0\\
0.12 & 0.24
\end{bmatrix}
\end{aligned}
$$

Die Bias-Gradienten lauten:

$$
\frac{\partial L}{\partial\mathbf{b}_1} =
\begin{bmatrix}
0.34\\
0\\
0.12
\end{bmatrix}
$$

Die Eingabegradienten ergeben sich aus:

$$
\frac{\partial L}{\partial\mathbf{x}} = W_1^T\boldsymbol{\delta}_1
$$

$$
\boxed{
\frac{\partial L}{\partial\mathbf{x}} =
\begin{bmatrix}
0.17\\
0.072
\end{bmatrix}
}
$$

Damit wurde der Gradient durch beide neuronalen Schichten zurückgeführt.

### Python-Implementierung

In `matrix_gradients.py` verwenden wir dieselbe Backward-Funktion für beide Schichten:

```python
dW2, db2, dx2 = backward_layer(
    a1, W2, z2, dL_da2
)

dW1, db1, dx1 = backward_layer(
    x, W1, z1, dx2
)
```

Die zweite Schicht wird zuerst berechnet.

Ihr Eingabegradient `dx2` wird anschliessend als eingehender Gradient der ersten Schicht verwendet.

**Erkenntnis:** Backpropagation funktioniert über mehrere Schichten, weil die Ausgabe einer Schicht gleichzeitig die Eingabe der nächsten Schicht ist. Dadurch können die Gradienten mithilfe der Kettenregel systematisch rückwärts durch das Netzwerk weitergegeben werden.

---

## 5.6 Backpropagation mit der MSE-Loss-Funktion verbinden

Bisher haben wir den Startgradienten teilweise manuell vorgegeben, um die einzelnen Berechnungen nachvollziehen zu können.

Für das tatsächliche Training soll dieser Gradient jedoch direkt aus der Loss Function entstehen.

### Den Loss berechnen

Wir verwenden die bereits berechnete Vorhersage unseres Netzwerks:

$$
\hat{\mathbf{y}}=
\begin{bmatrix}
0.92\\
0.09
\end{bmatrix}
$$

Der Zielvektor lautet:

$$
\mathbf{y}=
\begin{bmatrix}
1\\
0
\end{bmatrix}
$$

Für den Mean Squared Error gilt:

$$
L=\frac{1}{n}\sum_{i=1}^{n}(\hat y_i-y_i)^2
$$

Da unser Netzwerk zwei Ausgabewerte besitzt, berechnen wir den Mittelwert der beiden quadrierten Fehler:

$$
\begin{aligned}
L
&=\frac{(0.92-1)^2+(0.09-0)^2}{2}\\
&=\frac{0.0064+0.0081}{2}\\
&=\boxed{0.00725}
\end{aligned}
$$

### Den MSE nach der Vorhersage ableiten

Um Backpropagation beim Loss zu starten, benötigen wir die Ableitung nach den Vorhersagen.

Für den MSE gilt:

$$
\boxed{
\frac{\partial L}{\partial\hat y_i} = \frac{2}{n}(\hat y_i-y_i)
}
$$

Bei zwei Ausgabewerten ist $n=2$.

Damit vereinfacht sich die Ableitung zu:

$$
\frac{\partial L}{\partial\hat y_i}=\hat y_i-y_i
$$

Für unsere beiden Vorhersagen:

$$
\begin{aligned}
\frac{\partial L}{\partial\hat{\mathbf{y}}}
&=
\begin{bmatrix}
0.92-1\\
0.09-0
\end{bmatrix}\\
&=
\begin{bmatrix}
-0.08\\
0.09
\end{bmatrix}
\end{aligned}
$$

Der erste Gradient ist negativ, weil die Vorhersage unter ihrem Zielwert liegt. Der zweite Gradient ist positiv, weil die Vorhersage über ihrem Zielwert liegt.

Da die zweite Schicht die endgültige Vorhersage liefert, kann dieser Vektor direkt als Startgradient für ihren Backward Pass verwendet werden.

### Python-Implementierung

```python
y_true = np.array([1.0, 0.0])

loss = np.mean((a2 - y_true) ** 2)

dL_da2 = (2 / a2.size) * (a2 - y_true)
```

Die berechneten Werte lauten:

```text
MSE-Loss: 0.0072500000000000064
MSE-Gradient: [-0.08  0.09]
```

Die zusätzlichen Nachkommastellen beim Loss entstehen durch die begrenzte Genauigkeit der Fliesskommadarstellung.

### Gradienten beider Schichten aus dem Loss berechnen

Mit dem tatsächlichen MSE-Gradienten wird der Backward Pass erneut durchgeführt:

```python
dW2_loss, db2_loss, dx2_loss = backward_layer(
    a1, W2, z2, dL_da2
)

dW1_loss, db1_loss, dx1_loss = backward_layer(
    x, W1, z1, dx2_loss
)
```

Die Gradientenmatrix der zweiten Schicht lautet:

$$
\frac{\partial L}{\partial W_2} =
\begin{bmatrix}
-0.04 & 0 & -0.096\\
0.045 & 0 & 0.108
\end{bmatrix}
$$

Für die erste Schicht ergibt sich:

$$
\frac{\partial L}{\partial W_1} =
\begin{bmatrix}
-0.059 & -0.118\\
0 & 0\\
-0.03 & -0.06
\end{bmatrix}
$$

Die zweite Zeile der ersten Gradientenmatrix enthält ausschliesslich Nullen.

Das liegt daran, dass das zweite Neuron der ersten Schicht eine negative gewichtete Summe besitzt und seine ReLU-Ableitung deshalb null ist.

Damit wurden die Gradienten beider Schichten erstmals direkt aus einer tatsächlich berechneten Loss Function bestimmt.

**Erkenntnis:** Die Ableitung der Loss Function bildet den Ausgangspunkt der Backpropagation. Von dort werden die Gradienten durch die Aktivierungsfunktionen und Gewichtsmatrizen zurückgeführt, bis die Gradienten aller trainierbaren Parameter bekannt sind.

---

## 5.7 Gewichte aktualisieren und den Loss überprüfen

Nachdem die Gradienten aller Gewichte und Bias-Werte berechnet wurden, können die Parameter mit Gradient Descent aktualisiert werden.

Aus Kapitel 4 kennen wir die Aktualisierungsregel:

$$
W_{\text{neu}} = W_{\text{alt}} - \eta\frac{\partial L}{\partial W}
$$

Für den Bias entsprechend:

$$
\mathbf{b}_{\text{neu}} = \mathbf{b}_{\text{alt}} - \eta\frac{\partial L}{\partial\mathbf{b}}
$$

### Ein vollständiger Trainingsschritt

Wir verwenden eine Lernrate von:

$$
\eta=0.1
$$

Die Gewichte und Bias-Werte beider Schichten werden aktualisiert:

```python
learning_rate = 0.1

W1 -= learning_rate * dW1_loss
b1 -= learning_rate * db1_loss

W2 -= learning_rate * dW2_loss
b2 -= learning_rate * db2_loss
```

Nach der Aktualisierung besitzt die erste Schicht folgende Gewichtsmatrix:

$$
W_{1,\text{neu}}=
\begin{bmatrix}
0.5059 & 0.0118\\
-0.3 & 0\\
0.003 & 0.606
\end{bmatrix}
$$

Die zweite Gewichtsmatrix lautet:

$$
W_{2,\text{neu}}=
\begin{bmatrix}
0.404 & -0.2 & 0.6096\\
-0.3045 & 0.5 & 0.1892
\end{bmatrix}
$$

Mit diesen aktualisierten Parametern wird ein neuer Forward Pass durchgeführt.

### Vorhersagen und Loss vergleichen

Vor der Aktualisierung betrug die Vorhersage:

$$
\hat{\mathbf{y}}_{\text{alt}}=
\begin{bmatrix}
0.92\\
0.09
\end{bmatrix}
$$

Nach dem Gradient-Descent-Schritt erhielten wir:

$$
\hat{\mathbf{y}}_{\text{neu}}=
\begin{bmatrix}
0.9667944\\
0.0584163
\end{bmatrix}
$$

Die Ergebnisse im Vergleich:

| Grösse | Vorher | Nachher |
|---|---:|---:|
| Erste Vorhersage | 0.92 | 0.9667944 |
| Zweite Vorhersage | 0.09 | 0.0584163 |
| MSE-Loss | 0.00725 | 0.00225754 |

Beide Vorhersagen haben sich ihren jeweiligen Zielwerten angenähert.

Der Loss sank um ungefähr 68.9 %.

Damit wurde erstmals der vollständige Ablauf erfolgreich umgesetzt:

**Forward Pass → Loss → Backpropagation → Gradient Descent → neuer Forward Pass**

### Experiment: Eine zu grosse Lernrate

In Kapitel 4 wurde bereits untersucht, wie die Lernrate die Grösse der Parameteraktualisierungen beeinflusst.

Nun wiederholen wir dieses Experiment mit unserem mehrschichtigen Netzwerk.

Dafür erhöhen wir die Lernrate von $0.1$ auf $10.0$.

Die Ergebnisse:

| Lernrate | Loss vorher | Loss nachher |
|---|---:|---:|
| 0.1 | 0.00725 | 0.00225754 |
| 10.0 | 0.00725 | 29.737472 |

Bei der Lernrate $10.0$ ergab sich folgende Vorhersage:

$$
\hat{\mathbf{y}}=
\begin{bmatrix}
8.712\\
0
\end{bmatrix}
$$

Obwohl der Zielwert der ersten Ausgabe nur $1$ beträgt, wurde die Vorhersage durch die grosse Parameteraktualisierung weit darüber hinaus verschoben.

Der Loss stieg dadurch massiv an.

Das Experiment bestätigt, dass eine lokal richtige Gradientenrichtung allein keine erfolgreiche Aktualisierung garantiert. Die Schrittgrösse muss ebenfalls geeignet sein.

**Erkenntnis:** Backpropagation liefert die Gradienten, während Gradient Descent die tatsächliche Parameteraktualisierung durchführt. Mit einer geeigneten Lernrate kann der Loss reduziert werden. Eine zu grosse Lernrate kann dagegen dazu führen, dass der Loss stark ansteigt.

---

## 5.8 Training über mehrere Epochen

Bisher wurde jeweils nur ein einzelner Gradient-Descent-Schritt durchgeführt.

Beim tatsächlichen Training eines neuronalen Netzwerks wird dieser Ablauf wiederholt.

Nach jeder Parameteraktualisierung müssen ein neuer Forward Pass, eine neue Loss-Berechnung und ein neuer Backward Pass durchgeführt werden.

Das ist notwendig, weil die Gradienten von den aktuellen Gewichten und Aktivierungen abhängen.

### Python-Implementierung

Für das Training wurde die Datei `training.py` erstellt.

Wir verwenden ein Netzwerk mit der Architektur:

$$
2\rightarrow3\rightarrow2
$$

Der Eingabevektor lautet:

$$
\mathbf{x}=
\begin{bmatrix}
1\\
2
\end{bmatrix}
$$

Der Zielvektor lautet:

$$
\mathbf{y}=
\begin{bmatrix}
1\\
0
\end{bmatrix}
$$

Die Lernrate beträgt $0.1$ und das Training wird über 100 Epochen durchgeführt.

Der zentrale Trainingsablauf lautet:

```python
for epoch in range(100):
    # Forward Pass
    z1 = W1 @ x + b1
    a1 = relu(z1)

    z2 = W2 @ a1 + b2
    a2 = relu(z2)

    # Loss berechnen
    loss = np.mean((a2 - y_true) ** 2)

    # MSE-Gradient
    dL_da2 = (2 / a2.size) * (a2 - y_true)

    # Backpropagation
    dW2, db2, dx2 = backward_layer(
        a1, W2, z2, dL_da2
    )

    dW1, db1, dx1 = backward_layer(
        x, W1, z1, dx2
    )

    # Gradient Descent
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    if (epoch + 1) % 10 == 0:
        print(f"Epoche {epoch + 1}: Loss = {loss:.12e}")
```

Jeder Schleifendurchlauf berechnet zunächst die Vorhersage mit den aktuellen Parametern.

Anschliessend wird der Loss berechnet, rückwärts abgeleitet und zur Aktualisierung der Gewichte und Bias-Werte verwendet.

Da wir momentan nur ein einziges Trainingsbeispiel verwenden, entspricht ein Trainingsschritt einer Epoche.

### Ergebnisse nach 100 Epochen

Mit der Lernrate $0.1$ wurde folgender Loss-Verlauf beobachtet:

| Epoche | MSE-Loss |
|---|---:|
| 10 | $1.382586767327\times10^{-6}$ |
| 20 | $1.977674017661\times10^{-10}$ |
| 30 | $2.831506493046\times10^{-14}$ |
| 40 | $4.054002337410\times10^{-18}$ |
| 50 | $5.804288342949\times10^{-22}$ |
| 60 | $8.310531982045\times10^{-26}$ |
| 70 | $1.158622602656\times10^{-29}$ |
| 80 | $2.600607278030\times10^{-32}$ |
| 90 | $2.465190328816\times10^{-32}$ |
| 100 | $0$ |

Bereits nach zehn Epochen war der Loss auf ungefähr $1.38\times10^{-6}$ gesunken.

In den folgenden Epochen wurde er nochmals deutlich kleiner.

### Genauigkeit der Python-Ausgabe

Bei einer Ausgabe mit acht Nachkommastellen wurde ab einem bestimmten Zeitpunkt nur noch `0.00000000` angezeigt.

Dies bedeutet nicht automatisch, dass der Loss exakt null ist.

Deshalb wurde die wissenschaftliche Schreibweise verwendet:

```python
print(f"Epoche {epoch + 1}: Loss = {loss:.12e}")
```

Damit lassen sich auch sehr kleine Werte darstellen.

Ab ungefähr Epoche 80 lagen die beobachteten Werte im Bereich von $10^{-32}$.

Bei der letzten Epoche gab Python einen Loss von null aus. Aufgrund der begrenzten Genauigkeit von Fliesskommazahlen bedeutet dies, dass die berechnete Vorhersage für dieses Trainingsbeispiel numerisch mit dem Zielwert übereinstimmt.

### Reproduzierbarkeit des Trainings

Das Training wurde zweimal mit identischen Anfangsgewichten und Eingaben ausgeführt.

Beide Durchläufe lieferten dieselben Loss-Werte.

Auch die Vorhersage für eine zusätzliche Eingabe war identisch.

Das liegt daran, dass unser Experiment feste Anfangsgewichte verwendet und keine zufälligen Operationen enthält.

**Erkenntnis:** Eine Trainingsschleife wiederholt Forward Pass, Loss-Berechnung, Backpropagation und Parameteraktualisierung. Bei unserem konkreten Beispiel konnten die Gewichte über 100 Epochen so angepasst werden, dass der Trainings-Loss praktisch auf null sank.

---

## 5.9 Grenzen unseres bisherigen Trainings

Unser Netzwerk konnte den Loss für das verwendete Trainingsbeispiel nahezu vollständig reduzieren.

Allerdings wurde das Modell bisher nur mit einem einzigen Eingabevektor trainiert:

$$
\mathbf{x}=
\begin{bmatrix}
1\\
2
\end{bmatrix}
$$

Der zugehörige Zielvektor lautet:

$$
\mathbf{y}=
\begin{bmatrix}
1\\
0
\end{bmatrix}
$$

Das Netzwerk hat seine Parameter so angepasst, dass diese Eingabe den gewünschten Zielwert erzeugt.

Daraus lässt sich jedoch noch nicht ableiten, ob das Netzwerk einen allgemeinen Zusammenhang gelernt hat.

### Test mit einer unbekannten Eingabe

Nach dem Training wurde eine neue Eingabe verwendet:

$$
\mathbf{x}_{\text{test}}=
\begin{bmatrix}
2\\
1
\end{bmatrix}
$$

Die Gewichte wurden dabei nicht erneut angepasst.

Der Forward Pass lieferte:

$$
\hat{\mathbf{y}}_{\text{test}}=
\begin{bmatrix}
0.82647139\\
0
\end{bmatrix}
$$

Das Netzwerk kann somit auch für eine andere Eingabe eine Vorhersage berechnen.

Ob diese Vorhersage korrekt ist, können wir allerdings nicht beurteilen, da für die neue Eingabe kein Zielwert definiert wurde.

### Generalisierung und Overfitting

Unter **Generalisierung** verstehen wir die Fähigkeit eines Modells, auch bei bisher ungesehenen Daten sinnvolle Vorhersagen zu liefern.

Ein niedriger Trainings-Loss reicht nicht aus, um diese Fähigkeit nachzuweisen.

Ein Modell kann seine Trainingsdaten sehr gut reproduzieren und dennoch Schwierigkeiten mit neuen Eingaben haben.

Wenn ein Modell seine Trainingsdaten besonders gut lernt, aber bei unbekannten Daten deutlich schlechter abschneidet, spricht man von **Overfitting**.

Bei unserem Experiment lässt sich Overfitting noch nicht zuverlässig beurteilen, weil uns ein geeigneter Testdatensatz mit bekannten Zielwerten fehlt.

Ein weiteres Merkmal unserer bisherigen Architektur ist die Verwendung von ReLU in der Ausgabeschicht.

Dadurch kann das Netzwerk ausschliesslich nichtnegative Werte ausgeben:

$$
\hat y_i\geq0
$$

Für Lernprobleme mit möglichen negativen Zielwerten wäre eine andere Ausgabefunktion erforderlich, beispielsweise eine lineare Aktivierung.

Diese Fragen werden bei der Weiterentwicklung unseres Netzwerks wichtig.

**Erkenntnis:** Ein nahezu null betragender Trainings-Loss bestätigt, dass das Netzwerk das verwendete Trainingsbeispiel sehr gut reproduzieren kann. Für die Beurteilung der Generalisierung benötigen wir jedoch weitere Daten mit bekannten Zielwerten.

---

## 5.10 Zusammenfassung und Erkenntnisse

In diesem Kapitel wurde untersucht, wie sich die Gradienten eines mehrschichtigen neuronalen Netzwerks mithilfe von Backpropagation berechnen lassen.

Ausgehend von einem einfachen Netzwerk mit zwei Gewichten wurde zunächst die Kettenregel angewendet, um den Einfluss der einzelnen Gewichte auf den Loss zu bestimmen.

Anschliessend wurden die Berechnungen auf ganze neuronale Schichten übertragen. Mithilfe von Matrixoperationen konnten die Gewichts-, Bias- und Eingabegradienten effizient berechnet werden.

Durch die ReLU-Ableitung und die Weitergabe der Eingabegradienten wurde Backpropagation über mehrere Schichten implementiert.

Schliesslich wurde der Backward Pass mit der MSE-Loss-Funktion und Gradient Descent verbunden. Dadurch konnte ein mehrschichtiges neuronales Netz über 100 Epochen trainiert werden.

Die wichtigsten Erkenntnisse:

- Backpropagation berechnet die Gradienten eines neuronalen Netzwerks mithilfe der Kettenregel.
- Die Berechnung beginnt beim Loss und verläuft rückwärts durch die einzelnen Schichten.
- Die Gewichtsgradienten einer Dense-Schicht lassen sich mit einem äusseren Produkt bestimmen.
- Die Bias-Gradienten entsprechen dem Delta-Vektor der jeweiligen Schicht.
- Die Eingabegradienten werden mithilfe der transponierten Gewichtsmatrix berechnet.
- Die ReLU-Ableitung beeinflusst, welche Gradienten rückwärts weitergegeben werden.
- Der Eingabegradient einer Schicht dient als eingehender Gradient der vorherigen Schicht.
- Die Ableitung der Loss Function liefert den Startgradienten für Backpropagation.
- Gradient Descent verwendet die berechneten Gradienten, um Gewichte und Bias-Werte zu aktualisieren.
- Bei einer zu grossen Lernrate kann der Loss trotz korrekt berechneter Gradienten stark ansteigen.
- Bei unserem Netzwerk konnte der Trainings-Loss über 100 Epochen praktisch auf null reduziert werden.
- Ein niedriger Trainings-Loss bedeutet jedoch noch nicht, dass das Netzwerk gut generalisiert.

**Wichtig:** Backpropagation ist nicht dasselbe wie Gradient Descent. Backpropagation berechnet die benötigten Gradienten. Gradient Descent verwendet diese Gradienten anschliessend zur Parameteroptimierung.

Damit wurde der vollständige Trainingsablauf eines mehrschichtigen neuronalen Netzes selbst implementiert:

$$
\boxed{
\text{Forward Pass}
\rightarrow
\text{Loss}
\rightarrow
\text{Backpropagation}
\rightarrow
\text{Gradient Descent}
}
$$

Die bisherigen Berechnungen wurden mit NumPy umgesetzt und anhand der mathematisch hergeleiteten Ergebnisse überprüft.

**Implementierung:** `backpropagation.py`, `matrix_gradients.py` und `training.py` im lokalen Projekt `neural-network-from-scratch`.

Das Netzwerk besitzt nun einen funktionierenden Lernmechanismus. Bisher wurde jedoch nur ein einzelnes Trainingsbeispiel verwendet.

Damit ist die Grundlage geschaffen, um im nächsten Kapitel das Training auf mehrere Beispiele zu erweitern und zu untersuchen, ob das neuronale Netzwerk auch allgemeine Zusammenhänge lernen kann. 