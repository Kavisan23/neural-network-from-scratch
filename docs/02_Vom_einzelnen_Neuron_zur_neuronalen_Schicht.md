## 2.1 Warum mehrere Neuronen?

Bisher wurde ein einzelnes Neuron mit zwei Eingaben betrachtet:

$$  
z=w_1x_1+w_2x_2+b  
$$

Nach Anwendung der Aktivierungsfunktion entsteht ein einzelner Ausgabewert:

$$  
y=f(z)  
$$

Ein einzelnes Neuron liefert somit für einen Eingabevektor genau einen Ausgabewert.

Was passiert aber, wenn aus denselben Eingaben mehrere unterschiedliche Ausgaben berechnet werden sollen?

Dafür lassen sich mehrere Neuronen zu einer **neuronalen Schicht (Layer)** zusammenfassen.

In diesem Beispiel erhalten drei Neuronen dieselben Eingaben $x_1$ und $x_2$. Jedes Neuron besitzt jedoch eigene Gewichte und einen eigenen Bias. Dadurch können unterschiedliche Ausgabewerte entstehen.

Mathematisch werden drei Berechnungen durchgeführt:

$$  
\begin{aligned}  
z_1 &= w_{11}x_1+w_{12}x_2+b_1\  
z_2 &= w_{21}x_1+w_{22}x_2+b_2\  
z_3 &= w_{31}x_1+w_{32}x_2+b_3  
\end{aligned}  
$$

Anschliessend wird auf jeden Wert eine Aktivierungsfunktion angewendet:

$$  
y_1=f(z_1),\qquad y_2=f(z_2),\qquad y_3=f(z_3)  
$$

**Erkenntnis:** Mehrere Neuronen können dieselben Eingaben unterschiedlich verarbeiten. Die Ausgaben lassen sich wiederum als Vektor zusammenfassen.

---

## 2.2 Von einzelnen Gewichten zur Gewichtsmatrix

Bisher wurden die Gewichte eines Neurons als Vektor dargestellt. Bei mehreren Neuronen lassen sich die Gewichte zu einer **Gewichtsmatrix** zusammenfassen.

Für drei Neuronen mit jeweils zwei Eingaben ergibt sich beispielsweise:

$$  
W^{(1)}=  
\begin{bmatrix}  
0.5 & -0.4\  
0.2 & 0.7\  
-0.3 & 0.6  
\end{bmatrix}  
$$

Jede Zeile enthält die beiden Gewichte eines Neurons.

Die Gewichtsmatrix besitzt somit drei Zeilen und zwei Spalten:

$$  
W^{(1)}\in\mathbb{R}^{3\times2}  
$$

Der Eingabevektor bleibt unverändert:

$$  
\mathbf{x}=  
\begin{bmatrix}  
0.8\  
0.3  
\end{bmatrix}  
$$

Nun lassen sich die gewichteten Summen aller drei Neuronen mit einer einzigen Matrixmultiplikation berechnen:

$$  
\begin{aligned}  
\mathbf{s}^{(1)}  
&=W^{(1)}\mathbf{x}\  
&=  
\begin{bmatrix}  
0.5 & -0.4\  
0.2 & 0.7\  
-0.3 & 0.6  
\end{bmatrix}  
\begin{bmatrix}  
0.8\  
0.3  
\end{bmatrix}\  
&=  
\begin{bmatrix}  
0.28\  
0.37\  
-0.06  
\end{bmatrix}  
\end{aligned}  
$$

Die Dimensionen stimmen überein:

$$  
(3\times2)\cdot(2\times1)=(3\times1)  
$$

Das Ergebnis enthält drei Werte, also einen pro Neuron.

### Bias-Werte ergänzen

Jedes Neuron besitzt einen eigenen Bias. Diese Werte lassen sich ebenfalls als Vektor darstellen:

$$  
\mathbf{b}^{(1)}=  
\begin{bmatrix}  
0.2\  
-0.1\  
0.3  
\end{bmatrix}  
$$

Die Bias-Werte werden elementweise zu den gewichteten Summen addiert:

$$  
\begin{aligned}  
\mathbf{z}^{(1)}  
&=W^{(1)}\mathbf{x}+\mathbf{b}^{(1)}\  
&=  
\begin{bmatrix}  
0.28\  
0.37\  
-0.06  
\end{bmatrix}  
+  
\begin{bmatrix}  
0.2\  
-0.1\  
0.3  
\end{bmatrix}\  
&=  
\begin{bmatrix}  
0.48\  
0.27\  
0.24  
\end{bmatrix}  
\end{aligned}  
$$

Anschliessend wird die Aktivierungsfunktion ReLU elementweise angewendet:

$$  
\begin{aligned}  
\mathbf{y}^{(1)}  
&=\operatorname{ReLU}(\mathbf{z}^{(1)})\  
&=  
\begin{bmatrix}  
0.48\  
0.27\  
0.24  
\end{bmatrix}  
\end{aligned}  
$$

Alle drei Werte sind positiv und bleiben deshalb unverändert.

**Erkenntnis:** Mithilfe von Matrizen lässt sich eine gesamte neuronale Schicht berechnen, ohne jedes Neuron einzeln programmieren zu müssen.

---

## 2.3 Mehrere Schichten miteinander verbinden

Die drei Ausgabewerte der ersten Schicht können als Eingaben für eine zweite Schicht verwendet werden.

Die zweite Schicht besteht aus zwei Neuronen. Jedes dieser Neuronen erhält die drei Ausgaben der ersten Schicht.

Damit benötigt die zweite Schicht sechs Gewichte und zwei Bias-Werte.

Die Gewichtsmatrix lautet:

$$  
W^{(2)}=  
\begin{bmatrix}  
0.4 & -0.2 & 0.6\  
-0.3 & 0.5 & 0.2  
\end{bmatrix}  
$$

Der Bias-Vektor lautet:

$$  
\mathbf{b}^{(2)}=  
\begin{bmatrix}  
0.1\  
-0.1  
\end{bmatrix}  
$$

Die Berechnung erfolgt nach demselben Prinzip wie bei der ersten Schicht:

$$  
\mathbf{z}^{(2)}  
=W^{(2)}\mathbf{y}^{(1)}+\mathbf{b}^{(2)}  
$$

Mit den bisherigen Ausgabewerten ergibt sich:

$$  
\begin{aligned}  
\mathbf{z}^{(2)}  
&=  
\begin{bmatrix}  
0.4 & -0.2 & 0.6\  
-0.3 & 0.5 & 0.2  
\end{bmatrix}  
\begin{bmatrix}  
0.48\  
0.27\  
0.24  
\end{bmatrix}  
+  
\begin{bmatrix}  
0.1\  
-0.1  
\end{bmatrix}\  
&=  
\begin{bmatrix}  
0.382\  
-0.061  
\end{bmatrix}  
\end{aligned}  
$$

Nach Anwendung von ReLU:

$$  
\begin{aligned}  
\mathbf{y}^{(2)}  
&=\operatorname{ReLU}(\mathbf{z}^{(2)})\  
&=  
\begin{bmatrix}  
0.382\  
0  
\end{bmatrix}  
\end{aligned}  
$$

Das zweite Neuron liefert den Wert null, weil seine gewichtete Summe negativ ist.

**Erkenntnis:** Die Anzahl der Ausgaben einer Schicht bestimmt die Anzahl der Eingaben der nächsten Schicht.

---

## 2.4 Ein Netzwerk mit drei Schichten

Eine weitere Schicht mit nur einem Neuron wird ergänzt. Sie erhält die beiden Ausgabewerte der zweiten Schicht.

Dafür werden zwei Gewichte und ein Bias benötigt:

$$  
W^{(3)}=  
\begin{bmatrix}  
0.6 & -0.2  
\end{bmatrix}  
$$

$$  
\mathbf{b}^{(3)}=  
\begin{bmatrix}  
0.1  
\end{bmatrix}  
$$

Die Berechnung ergibt:

$$  
\begin{aligned}  
z^{(3)}  
&=0.6\cdot0.382+(-0.2)\cdot0+0.1\  
&=0.2292+0.1\  
&=0.3292  
\end{aligned}  
$$

Nach Anwendung von ReLU bleibt der Wert unverändert:

$$  
\boxed{y^{(3)}=0.3292}  
$$

Das Netzwerk besitzt somit folgende Architektur:

$$  
\boxed{2\rightarrow3\rightarrow2\rightarrow1}  
$$

Die Architektur besteht aus zwei Eingabewerten, zwei versteckten Schichten (_Hidden Layers_) mit drei beziehungsweise zwei Neuronen und einer Ausgabeschicht (_Output Layer_) mit einem Neuron.

Die Eingabeschicht wird dabei nicht als trainierbare neuronale Schicht gezählt.

### Forward Propagation

Die Berechnung vom Eingabevektor bis zum endgültigen Ausgabewert wird als **Forward Propagation** bezeichnet.

Dabei wird der Output jeder Schicht als Input der nächsten Schicht verwendet:

$$  
\begin{aligned}  
\mathbf{y}^{(1)}  
&=f(W^{(1)}\mathbf{x}+\mathbf{b}^{(1)})\  
\mathbf{y}^{(2)}  
&=f(W^{(2)}\mathbf{y}^{(1)}+\mathbf{b}^{(2)})\  
\mathbf{y}^{(3)}  
&=f(W^{(3)}\mathbf{y}^{(2)}+\mathbf{b}^{(3)})  
\end{aligned}  
$$

In diesem Beispiel wird in allen Schichten ReLU verwendet. In anderen Anwendungen kann insbesondere die Ausgabeschicht eine andere Aktivierungsfunktion besitzen.

---

## 2.5 Anzahl der Parameter

Die trainierbaren Parameter eines vollständig verbundenen neuronalen Netzes bestehen aus den Gewichten und Bias-Werten.

Für eine einzelne Schicht gilt:

$$  
P=n_{\text{in}}\cdot n_{\text{out}}+n_{\text{out}}  
$$

Dabei bezeichnet $n_{\text{in}}$ die Anzahl der Eingaben und $n_{\text{out}}$ die Anzahl der Neuronen.

|Schicht|Gewichte|Bias-Werte|Parameter|
|---|---|---|---|
|1: 2 → 3|6|3|9|
|2: 3 → 2|6|2|8|
|3: 2 → 1|2|1|3|
|**Gesamt**|**14**|**6**|**20**|

Das Netzwerk besitzt somit insgesamt:

$$  
\boxed{20\text{ trainierbare Parameter}}  
$$

Die Parameter wurden bisher manuell festgelegt. Sie können bei einem späteren Training angepasst werden.

---

## 2.6 Python-Implementierung

Die Berechnung einer neuronalen Schicht erfolgt unabhängig von ihrer Grösse nach demselben Prinzip:

$$  
\mathbf{y}=f(W\mathbf{x}+\mathbf{b})  
$$

Deshalb lässt sich der Forward Pass in einer wiederverwendbaren Funktion implementieren:

```
def forward_layer(x, W, b):
    z = W @ x + b
    return relu(z)
```

Diese Funktion übernimmt die Eingaben, die Gewichtsmatrix und den Bias-Vektor. Anschliessend berechnet sie die gewichteten Summen und wendet ReLU an.

Die drei Schichten können damit nacheinander berechnet werden:

```
y1 = forward_layer(x, W, b)
y2 = forward_layer(y1, W2, b2)
y3 = forward_layer(y2, W3, b3)

print(y3)
```

Die Python-Ausgabe lautet:

```
[0.3292]
```

Damit wurde der Forward Pass eines mehrschichtigen neuronalen Netzes mit NumPy erfolgreich implementiert.

Ein wichtiger Unterschied zur mathematischen Darstellung besteht bei den Array-Dimensionen. Beispielsweise besitzt der Eingabevektor in NumPy die Form `(2,)` und nicht `(2, 1)`. NumPy kann die Matrix-Vektor-Multiplikation trotzdem durchführen.

**Implementierung:** `layer.py` im lokalen Projekt `neural-network-from-scratch`.

---

## 2.7 Zusammenfassung und Erkenntnisse

Ausgehend von einem einzelnen künstlichen Neuron wurde ein Netzwerk mit mehreren vollständig verbundenen Schichten aufgebaut.

Die wichtigsten Erkenntnisse:

- Mehrere Neuronen können dieselben Eingaben mit unterschiedlichen Gewichten verarbeiten.
- Die Gewichte einer Schicht lassen sich als Matrix darstellen.
- Eine Matrixmultiplikation ermöglicht die gleichzeitige Berechnung mehrerer Neuronen.
- Der Output einer Schicht dient als Input für die nächste Schicht.
- Die Anzahl der Parameter hängt von der Anzahl der Eingaben und Neuronen jeder Schicht ab.
- Durch eine wiederverwendbare Python-Funktion können mehrere Schichten nach demselben Prinzip berechnet werden.

Das bisherige Netzwerk besteht aus drei berechnenden Schichten und besitzt insgesamt 20 trainierbare Parameter.

**Wichtig:** Das Netzwerk kann bereits einen Forward Pass durchführen. Es besitzt jedoch noch keinen Lernmechanismus. Die Gewichte und Bias-Werte wurden bisher manuell definiert.

Damit ist die mathematische Grundlage geschaffen, um zu untersuchen, wie ein neuronales Netz seine Parameter anhand von Trainingsdaten selbstständig anpassen kann.