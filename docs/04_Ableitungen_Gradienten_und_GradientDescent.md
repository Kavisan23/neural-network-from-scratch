## 4.1 Warum benötigt ein neuronales Netz Ableitungen?

In den bisherigen Kapiteln wurde ein neuronales Netz mit mehreren Schichten aufgebaut und mithilfe von Loss Functions der Vorhersagefehler berechnet.

Der Forward Pass liefert eine Vorhersage:

$$  
\hat y=0.3292  
$$

Für einen angenommenen Zielwert von $y=0.8$ ergibt sich der quadratische Fehler:

$$  
L=(0.3292-0.8)^2=0.22165264  
$$

Damit ist bekannt, wie gross der Loss ist. Allerdings lässt sich daraus allein nicht bestimmen, wie die Gewichte und Bias-Werte verändert werden müssen, um den Loss zu reduzieren.

Dafür werden **Ableitungen** benötigt.

Eine Ableitung beschreibt die lokale Änderungsrate einer Funktion. Anschaulich entspricht sie der Steigung der Tangente an einem bestimmten Punkt.

Ist die Ableitung positiv, steigt die Funktion bei einer kleinen Erhöhung der Eingabe. Ist sie negativ, fällt die Funktion. Bei einer Ableitung von null ist die Tangente waagrecht.

### Beispiel: Die Funktion (f(x)=x^2)

Betrachten wir die Funktion:

$$  
f(x)=x^2  
$$

Ihre Ableitung lautet:

$$  
f'(x)=2x  
$$

An der Stelle $x=2$ ergibt sich:

$$  
f'(2)=2\cdot2=4  
$$

An der Stelle $x=-2$:

$$  
f'(-2)=2\cdot(-2)=-4  
$$

Die negative Steigung bei $x=-2$ bedeutet, dass der Funktionswert bei einer kleinen Erhöhung von $x$ zunächst abnimmt.

**Erkenntnis:** Die Ableitung beschreibt nicht den Funktionswert selbst, sondern wie sich dieser bei einer kleinen Veränderung der Eingabe verhält.

---
## 4.2 Die Ableitung mathematisch herleiten

Die Ableitung einer Funktion lässt sich mithilfe des **Differenzenquotienten** herleiten.

Dieser beschreibt zunächst die durchschnittliche Steigung zwischen zwei Punkten:

$$  
\frac{f(x+h)-f(x)}{h}  
$$

Dabei ist $h$ eine kleine Veränderung der Eingabe $x$.

Um die Steigung an einem einzelnen Punkt zu bestimmen, wird der Grenzwert für $h\rightarrow0$ betrachtet:

$$  
\boxed{f'(x)=\lim_{h\to0}\frac{f(x+h)-f(x)}{h}}  
$$

### Herleitung für (f(x)=x^2)

Zunächst wird die Funktion eingesetzt:

$$  
f'(x)=\lim_{h\to0}\frac{(x+h)^2-x^2}{h}  
$$

Mit der binomischen Formel gilt:

$$  
(x+h)^2=x^2+2xh+h^2  
$$

Damit lässt sich der Ausdruck umformen:

$$  
\begin{aligned}  
f'(x)  
&=\lim_{h\to0}\frac{x^2+2xh+h^2-x^2}{h}\  
&=\lim_{h\to0}\frac{2xh+h^2}{h}\  
&=\lim_{h\to0}\frac{h(2x+h)}{h}\  
&=\lim_{h\to0}(2x+h)  
\end{aligned}  
$$

Wenn $h$ gegen null geht, bleibt:

$$  
\boxed{f'(x)=2x}  
$$

Wichtig ist, dass $h$ nicht direkt im ursprünglichen Bruch auf null gesetzt werden darf, da eine Division durch null nicht definiert ist.

Erst nach dem Vereinfachen lässt sich der Grenzwert berechnen.

### Annäherung an die tatsächliche Steigung

Für $x=3$ ergibt sich der vereinfachte Differenzenquotient:

$$  
2x+h=6+h  
$$

|Veränderung (h)|Berechnete Steigung|
|---|---|
|1|7|
|0.1|6.1|
|0.01|6.01|
|0.001|6.001|
|(h\rightarrow0)|6|

Die durchschnittliche Steigung nähert sich der tatsächlichen Steigung am Punkt $x=3$ an.

**Erkenntnis:** Die Ableitung entsteht aus dem Grenzwert des Differenzenquotienten. Je kleiner der Abstand zwischen den beiden Punkten wird, desto näher liegt die berechnete Steigung an der lokalen Steigung.

---

## 4.3 Die Kettenregel

Beim Training neuronaler Netze hängen Funktionen häufig voneinander ab.

Beispielsweise wird zuerst eine Vorhersage berechnet. Aus dieser Vorhersage entsteht anschliessend der Loss.

Um solche zusammengesetzten Funktionen abzuleiten, wird die **Kettenregel** verwendet.

### Beispiel mit unserer Loss Function

Für ein einzelnes Trainingsbeispiel lautet der quadratische Fehler:

$$  
L=(\hat y-y)^2  
$$

Mit unserem Zielwert $y=0.8$:

$$  
L=(\hat y-0.8)^2  
$$

Der Ausdruck lässt sich in zwei Funktionen zerlegen:

$$  
u=\hat y-0.8  
$$

$$  
L=u^2  
$$

Die Ableitung des Loss nach $u$ lautet:

$$  
\frac{dL}{du}=2u  
$$

Die Ableitung von $u$ nach der Vorhersage ist:

$$  
\frac{du}{d\hat y}=1  
$$

Mithilfe der Kettenregel ergibt sich:

$$\frac{dL}{du}\cdot\frac{du}{d\hat y}  
$$

Einsetzen:

$$  
\begin{aligned}  
\frac{dL}{d\hat y}  
&=2u\cdot1\  
&=2(\hat y-0.8)  
\end{aligned}  
$$

Allgemein, bei einem konstanten Zielwert $y$:

$$  
\boxed{\frac{\partial L}{\partial\hat y}=2(\hat y-y)}  
$$

Für die bisherige Vorhersage von $0.3292$ ergibt sich:

$$  
\begin{aligned}  
\frac{\partial L}{\partial\hat y}  
&=2(0.3292-0.8)\  
&=\boxed{-0.9416}  
\end{aligned}  
$$

Die negative Ableitung zeigt, dass eine kleine Erhöhung der Vorhersage den Loss verringern würde.

**Erkenntnis:** Die Kettenregel ermöglicht es, die Ableitung einer zusammengesetzten Funktion zu berechnen. Dadurch lässt sich bestimmen, wie sich Veränderungen innerhalb des Netzwerks auf den Loss auswirken.

---

## 4.4 Den Einfluss eines Gewichts auf den Loss berechnen

Die Vorhersage eines neuronalen Netzes wird durch seine Gewichte und Bias-Werte bestimmt.

Deshalb reicht es nicht aus, den Loss nach der Vorhersage abzuleiten. Entscheidend ist, wie sich der Loss verändert, wenn ein bestimmter Parameter angepasst wird.

### Beispiel mit einem einzelnen Neuron

Wir betrachten ein Neuron ohne Aktivierungsfunktion:

$$  
\hat y=wx+b  
$$

Die Ausgangswerte lauten:

$$  
x=2,\qquad w=0.5,\qquad b=0.1  
$$

Daraus ergibt sich:

$$  
\hat y=0.5\cdot2+0.1=1.1  
$$

Angenommen, der Zielwert beträgt:

$$  
y=1.5  
$$

Der quadratische Fehler lautet:

$$  
L=(1.1-1.5)^2=0.16  
$$

### Wie beeinflusst das Gewicht die Vorhersage?

Wird das Gewicht von $0.5$ auf $0.6$ erhöht, ergibt sich:

$$  
\hat y=0.6\cdot2+0.1=1.3  
$$

Der Loss sinkt dadurch auf:

$$  
L=(1.3-1.5)^2=0.04  
$$

Die Gewichtsänderung hat den Loss somit reduziert.

Allerdings wurde die Richtung bisher durch Ausprobieren ermittelt. Mithilfe von Ableitungen lässt sie sich mathematisch bestimmen.

### Den Gewichtsgradienten herleiten

Gesucht ist die Ableitung des Loss nach dem Gewicht:

$$  
\frac{\partial L}{\partial w}  
$$

Mit der Kettenregel:
$$
\frac{\partial L}{\partial\hat y}  
\cdot  
\frac{\partial\hat y}{\partial w}  
$$

Die erste Ableitung ist bereits bekannt:

$$  
\frac{\partial L}{\partial\hat y}=2(\hat y-y)  
$$

Für unser Neuron gilt:

$$  
\hat y=wx+b  
$$

Beim Ableiten nach $w$ werden $x$ und $b$ als Konstanten behandelt:

$$  
\frac{\partial\hat y}{\partial w}=x  
$$

Damit folgt:

$$  
\boxed{\frac{\partial L}{\partial w}=2(\hat y-y)x}  
$$

Für unsere Ausgangswerte:

$$  
\begin{aligned}  
\frac{\partial L}{\partial w}  
&=2(1.1-1.5)\cdot2\  
&=\boxed{-1.6}  
\end{aligned}  
$$

Der negative Gradient zeigt, dass eine kleine Erhöhung des Gewichts den Loss zunächst reduziert.

### Den Bias-Gradienten herleiten

Auch der Bias beeinflusst die Vorhersage und kann deshalb trainiert werden.

Mit der Kettenregel gilt:
$$
\frac{\partial L}{\partial\hat y}  
\cdot  
\frac{\partial\hat y}{\partial b}  
$$

Da

$$  
\frac{\partial\hat y}{\partial b}=1  
$$

ergibt sich:

$$  
\boxed{\frac{\partial L}{\partial b}=2(\hat y-y)}  
$$

Für unsere Ausgangswerte:

$$  
\begin{aligned}  
\frac{\partial L}{\partial b}  
&=2(1.1-1.5)\  
&=\boxed{-0.8}  
\end{aligned}  
$$

Damit sind die beiden benötigten Gradienten bekannt:

$$  
\frac{\partial L}{\partial w}=-1.6  
\qquad  
\frac{\partial L}{\partial b}=-0.8  
$$

**Erkenntnis:** Die Gradienten beschreiben die lokale Veränderung des Loss bei einer Änderung des jeweiligen Parameters. Mit der Kettenregel lassen sich diese Einflüsse berechnen, ohne verschiedene Parameterwerte ausprobieren zu müssen.

---

## 4.5 Gradient Descent – Parameter aktualisieren

Mit den Gradienten ist bekannt, in welche Richtung die Parameter verändert werden sollten, um den Loss lokal zu reduzieren.

Der Algorithmus **Gradient Descent** verwendet diese Informationen, um die Parameter schrittweise zu aktualisieren.

Für ein Gewicht gilt:

$$  
\boxed{w_{\text{neu}}=w_{\text{alt}}-\eta\frac{\partial L}{\partial w}}  
$$

Für den Bias entsprechend:

$$  
\boxed{b_{\text{neu}}=b_{\text{alt}}-\eta\frac{\partial L}{\partial b}}  
$$

Dabei bezeichnet $\eta$ die **Learning Rate (Lernrate)**.

Sie bestimmt, wie gross die Aktualisierung ausfällt.

### Ein vollständiger Gradient-Descent-Schritt

Wir verwenden:

$$  
w=0.5,\qquad b=0.1,\qquad\eta=0.1  
$$

Die berechneten Gradienten lauten:

$$  
\frac{\partial L}{\partial w}=-1.6  
\qquad  
\frac{\partial L}{\partial b}=-0.8  
$$

Das neue Gewicht ergibt sich aus:

$$  
\begin{aligned}  
w_{\text{neu}}  
&=0.5-0.1\cdot(-1.6)\  
&=\boxed{0.66}  
\end{aligned}  
$$

Der neue Bias:

$$  
\begin{aligned}  
b_{\text{neu}}  
&=0.1-0.1\cdot(-0.8)\  
&=\boxed{0.18}  
\end{aligned}  
$$

Nun wird mit beiden aktualisierten Parametern eine neue Vorhersage berechnet:

$$  
\hat y=0.66\cdot2+0.18=1.5  
$$

Der neue Loss beträgt:

$$  
L=(1.5-1.5)^2=\boxed{0}  
$$

|Grösse|Vorher|Nachher|
|---|---|---|
|Gewicht|0.5|0.66|
|Bias|0.1|0.18|
|Vorhersage|1.1|1.5|
|Loss|0.16|0|

Bei diesem einfachen Beispiel wurde der Zielwert nach einem einzigen Gradient-Descent-Schritt erreicht.

Das liegt an den gewählten Zahlen und der Lernrate. Bei komplexeren Problemen ist ein solcher Verlauf nicht garantiert.

**Erkenntnis:** Gradient Descent verändert die Parameter in die entgegengesetzte Richtung ihrer Gradienten. Dadurch soll der Loss schrittweise reduziert werden.

---

## 4.6 Die Bedeutung der Lernrate

Die Lernrate bestimmt, wie stark die Parameter bei jedem Gradient-Descent-Schritt verändert werden.

Eine kleine Lernrate führt zu kleineren Aktualisierungen. Eine grosse Lernrate führt zu grösseren Schritten.

### Vergleich zweier Lernraten

Für unser Beispiel wurden zwei Lernraten getestet:

|Lernrate|Neues Gewicht|Neuer Bias|Neuer Loss|
|---|---|---|---|
|0.1|0.66|0.18|≈ 0|
|0.01|0.516|0.108|0.1296|

Mit der kleineren Lernrate nähert sich die Vorhersage langsamer dem Zielwert an.

Eine grössere Lernrate bedeutet jedoch nicht automatisch schnelleres oder besseres Training.

Ist die Lernrate zu gross, kann Gradient Descent über das Minimum hinausschiessen. Bei wiederholten Aktualisierungen kann der Loss dadurch schwanken oder sogar wachsen.

**Erkenntnis:** Die Lernrate beeinflusst die Schrittgrösse und damit die Stabilität und Geschwindigkeit des Trainings. Sie muss zur jeweiligen Problemstellung passen.

---

## 4.7 Training über mehrere Schritte

Bisher wurde jeweils nur ein Gradient-Descent-Schritt durchgeführt.

Beim Training wird dieser Vorgang wiederholt. Nach jeder Parameteraktualisierung erfolgt ein neuer Forward Pass mit den aktuellsten Gewichten und Bias-Werten.

### Python-Implementierung

Die Trainingsschleife wurde in `gradient_descent.py` implementiert:

```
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
```

Bei jedem Trainingsschritt werden die Vorhersage, der Loss und die Gradienten neu berechnet.

Das ist notwendig, weil sich die Parameter nach jeder Aktualisierung verändern.

### Ergebnisse nach 100 Trainingsschritten

Mit einer Lernrate von $0.01$ wurde folgender Verlauf beobachtet:

|Schritt|Loss|
|---|---|
|1|0.160000000000|
|10|0.024015141648|
|20|0.002919680581|
|50|0.000005246696|
|100|0.000000000139|

Der Loss nähert sich kontinuierlich der null an.

Dieses Verhalten wird als **Konvergenz** bezeichnet.

### Warum werden die Aktualisierungen immer kleiner?

Die Gradienten hängen direkt vom Vorhersagefehler ab:

$$  
\frac{\partial L}{\partial w}=2(\hat y-y)x  
$$

$$  
\frac{\partial L}{\partial b}=2(\hat y-y)  
$$

Je näher die Vorhersage am Zielwert liegt, desto kleiner wird die Differenz $(\hat y-y)$.

Dadurch werden auch die Gradienten und somit die Parameteränderungen kleiner, obwohl die Lernrate unverändert bleibt.

Bei diesem konkreten Modell wird der Vorhersagefehler nach jeder Aktualisierung mit dem Faktor $0.9$ multipliziert.

Da der Loss der quadrierte Fehler ist, gilt:

$$  
\boxed{L_{k+1}=0.81L_k}  
$$

Der Loss beträgt damit nach jeder Aktualisierung 81 % des vorherigen Wertes.

Das ist ein Beispiel für **geometrische beziehungsweise exponentielle Konvergenz**.

Bei komplexeren neuronalen Netzen muss der Loss nicht mit einem konstanten Faktor abnehmen.

### Genauigkeit der Python-Ausgabe

Bei einer Ausgabe mit sechs Nachkommastellen wurde ab einem bestimmten Trainingsschritt `0.000000` angezeigt.

Das bedeutet nicht zwingend, dass der Loss exakt null beträgt.

Mit zwölf Nachkommastellen lassen sich kleinere Werte erkennen:

```
print(f"Schritt {step + 1}: Loss = {loss:.12f}")
```

Die Anzeige rundet den Wert lediglich auf die gewählte Anzahl Nachkommastellen.

**Erkenntnis:** Eine Trainingsschleife wiederholt Forward Pass, Loss-Berechnung, Gradientenberechnung und Parameteraktualisierung. Bei geeigneter Lernrate können sich die Parameter einer Lösung mit geringem Loss annähern.

---

## 4.8 Zusammenfassung und Erkenntnisse

In diesem Kapitel wurde untersucht, wie sich der Fehler eines neuronalen Netzes mithilfe von Ableitungen und Gradienten reduzieren lässt.

Ausgehend von der Funktion $f(x)=x^2$ wurde die Ableitung mithilfe des Differenzenquotienten hergeleitet. Anschliessend wurde die Kettenregel verwendet, um den Einfluss von Gewicht und Bias auf den Loss eines einzelnen Neurons zu bestimmen.

Die wichtigsten Erkenntnisse:

- Eine Ableitung beschreibt die lokale Änderungsrate einer Funktion.
- Die Kettenregel ermöglicht die Ableitung zusammengesetzter Funktionen.
- Partielle Ableitungen zeigen, wie einzelne Parameter den Loss beeinflussen.
- Gradient Descent aktualisiert Gewichte und Bias-Werte in die entgegengesetzte Richtung ihrer Gradienten.
- Die Lernrate bestimmt die Grösse der Parameteraktualisierung.
- Eine zu grosse Lernrate kann zu instabilem Training führen.
- Durch wiederholte Aktualisierungen kann sich der Loss schrittweise einem Minimum annähern.
- Bei unserem einfachen Neuron konnte dieser Lernprozess mit Python erfolgreich nachvollzogen werden.

**Wichtig:** Bisher wurden die Gradienten für ein einzelnes Neuron ohne Aktivierungsfunktion manuell hergeleitet.

Das grundlegende Prinzip lässt sich auch auf mehrschichtige neuronale Netze übertragen. Allerdings müssen dort die Ableitungen durch mehrere aufeinanderfolgende Schichten berechnet werden.

Dafür wird **Backpropagation** verwendet.

**Implementierung:** `gradient_descent.py` im Projekt `neural-network-from-scratch`.