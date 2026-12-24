Historischer Hintergrund, biologische Inspiration, mathematisches Modell, Eingaben, Gewichte, Bias und Aktivierung.
### Was ist ein künstliches Neuron?
Ein künstliches Neuron ist eine mathematische Recheneinheit, die aus einer oder mehreren Eingaben einen Ausgabewert berechnet. 

Es ist ein grundlegender Baustein künstlicher neuronaler Netze (Artificial Neural Networks, ANN).

Die ursprüngliche Idee wurde von biologischen Nervenzellen inspiriert. Allerdings bildet ein künstliches Neuron nur bestimmte Aspekte biologischer Neuronen stark vereinfacht nach. 

Ein künstliches Neuron besteht typischerweise aus vier Komponenten:
- Eingaben (x): Die Informationen, die verarbeitet werden
- Gewichte (w): Bestimmen, wie stark und in welcher Richtung einzelne Eingaben zur Berechnung beitragen.
- Bias (b): Ein zusätzlicher Parameter, der die gewichtete Summe verschiebt.
- Aktivierungsfunktion (f): Wandelt die gewichtete Summe in den Ausgabewert um.

Die mathematische Darstellung lautet:
$$\boxed{y=f\left(\sum_{i=1}^{n}w_ix_i+b\right)}$$
#### Eine wichtige Unterscheidung
**Ein künstliches Neuron ist nicht automatisch lernfähig.**

Es kann mit festgelegten Gewichten und einem Bias bereits Ausgaben berechnen. Von _Lernen_ sprechen wir erst, wenn seine Parameter anhand von Daten uns einem Lernverfahren angepasst werden. 

Diese Unterscheidung wird später für das Verständnis von Training und Backpropagation entscheidend sein. 

---
### 1.2 Biologische Inspiration und Entstehung des künstlichen Neurons

Die Entwicklung künstlicher neuronaler Netze wurde ursprünglich durch die Funktionsweise des menschlichen Gehirns inspiriert. Um diese Verbindung zu verstehen, betrachten wir zunächst eine biologische Nervenzelle.

#### 1.2.1 Das biologische Neuron
Ein biologisches Neuron ist eine spezialisierte Zelle des Nervensystems, die Informationen empfängt, verarbeitet und an andere Zellen weiterleitet. 
![Pasted image 20261110180050](images/Pasted%20image%2020261110180050.png)
https://socialsci.libretexts.org/Bookshelves/Psychology/Biological_Psychology/Behavioral_Neuroscience_%28OpenStax%29/01%3A_Structure_and_Function_of_the_Nervous_System-_Cells_and_Anatomy/1.02%3A_Building_a_Nervous_System?utm_source=chatgpt.com

Ein vereinfachtes biologisches Neuron besitzt folgende Bestandteile:
- Dendriten: Empfangen Signale von anderen Nervenzellen.
- Zellköper (Soma): Verarbeitet die eintreffenden Signale durch komplexe elektrische und chemische Vorgänge.
- Axon: Leitet elektrische Signale, sogenannte Aktionspotenziale, weiter.
- Synapsen: Ermöglichen die Signalübertragung zwischen Nervenzellen, meistens mithilfe chemischer Botenstoffe.

Ein Neuron empfängt häufig Signale von vielen anderen Neuronen. Das Zusammenspiel erregender und hemmender Einflüsse entscheidet mit darüber, ob ein Aktionspotenzial ausgelöst wird.

#### 1.2.2 Die Übertragung auf ein künstliches Neuron
Die grundlegende Idee war, bestimmte Eigenschaften biologischer Nervenzellen mathematisch nachzubilden. 

| Biologisches Neuron                    | Künstliches Neuron   |
| -------------------------------------- | -------------------- |
| Eingehende Signale                     | Eingabewerte ($x_i$) |
| Unterschiedliche synaptische Einflüsse | Gewichte ($w_i$)     |
| Integration eingehender Signale        | Gewichtete Summe     |
| Auslösung einer Reaktion               | Aktivierungsfunktion |
| Weiterleitung des Signals              | Ausgabewert ($y$)    |
Diese Gegenüberstellung ist eine vereinfachte Analogie, keine exakte biologische Abbildung.

Künstliche Neuronen berücksichtigen beispielsweise nicht automatisch die zeitliche Dynamik von Aktionspotenzial oder die komplexen biochemischen Prozesse  biologischer Nervenzellen.

#### 1.2.3 Die historische Entwicklung

**1943 - McCulloch-Pitts-Neuron**
Warren McCulloch und Walter Pitts entwickelten ein frühes mathematisches Modell künstlicher Nervenzellen.
Es verwendete binäre Eingaben und Ausgaben sowie eine Schwellenwertentscheidung. Damit zeigten sie, wie sich logische Operationen durch miteinander verbundene künstliche Neuronen darstellen lassen.

**1958 - Das Perzeptron**
Frank Rosenblatt stellte das Perzeptron vor. Anders als beim ursprünglichen McCulloch-Pitts-Modell konnten die Gewichte mithilfe eines Lernalgorithmus angepasst werden. 
Das war ein entscheidender Fortschritt: Ein Modell konnte anhand von Trainingsbeispielen lernen, bestimmte Eingaben zu klassifizieren.

Ein wichtiger Unterschied besteht darin, dass ein einzelnes klassisches Perzeptron nur linar separierbare Klassifikationsprobleme lösen kann. 

Diese Einschränkung motiviert später die Verwendung mehrerer Schichten und nichtlinearer Aktivierungsfunktionen. 

#### 1.2.4 Vom biologischen Vorbild zum mathematischen Modell
Moderne künstliche neuronale Netze sind keine detaillierten Simulationen des Gehirns. Sie sind mathematische Modelle, deren Parameter anhand von Daten optimiert werden. 

Ihre Leistungsfähigkeit ergibt sich insbesondere aus dem Zusammenspiel von:
- vielen miteinander verbundenen Recheneinheiten,
- einstellbaren Gewichten und Bias-Werten,
- geeigneten nichtlinearen Aktivierungsfunktionen,
- mathematische Optimierungsverfahren.

**Die zentrale Erkenntnis:** Die Biologie lieferte die ursprüngliche Inspiration. Die heutige Funktionsweise künstlicher neuronaler Netze basiert jedoch wesentlich auf Mathematik, Statistik und Optimierung.

---
### 1.3 Das mathematische Modell eines künstlichen Neurons

Ein künstliches Neuron verarbeitet numerische Eingaben und berechnet daraus einen Ausgabewert.

Die allgemeine Gleichung lautet:
$$\boxed{y=f\left(\sum_{i=1}^{n}w_ix_i+b\right)}$$
Bevor wir die vollständige Berechnung durchführen, untersuchen wir zunächst die einzelnen Bestandteile. 

#### 1.3.1 Die Eingaben eines Neurons 
Ein künstliches Neuron enthält eine oder mehrere Eingaben, die mathematisch durch $x_1, x_2,..., x_n$ dargestellt werden. 

Jede Eingabe ist ein numerischer Wert, beispielsweise:
- ein Temperaturwert,
- der Preis eines Finanzinstruments, 
- ein Pixelwert eine Bildes,
- ein Merkmal aus einem Datensatz.
Die Eingaben können unterschiedliche Grössen und Bedeutungen besitzen. 

##### Beispiel: Zwei Eingaben

Nehmen wir an, ein Neuron erhält zwei Merkmale eines Finanzinstruments:
$$x_1 = 0.8, x_2 = 0.3$$
Dabei könnte $x_1$ für ein skaliertes Trendsignal und $x_2$ für ein skaliertes Volatilitätsmerkmal stehen.
![Neuron mit zwei Eingaben](images/download1.svg)

Wichtig: Die Eingaben sind zunächst nur Zahlen. Ihre Bedeutung ergibt sich aus dem jeweiligen Anwendungsproblem und der Datenaufbereitung.

#### 1.3.2 Von einzelnen Eingaben zum Vektor
Bei zwei Eingaben können wir die Werte einzeln beschreiben. 
$$x_1 = 0.8, x_2 = 0.3$$
Alternativ können wir sie zu einem Vektor zusammenfassen:
$$\mathbf{x}= \begin{bmatrix} 0.8\\ 0.3 \end{bmatrix}$$
Ein Vektor ist in diesem Zusammenhang eine geordnete Sammlung numerischer Werte.

Unsere Eingabevektor besitzt zwei Elemente und die Dimension 2:
$$\mathbf{x}\in\mathbb{R}^{2}$$
Das bedeutet, dass $\mathbf{x}$ ein Vektor mit zwei reellen Komponenten ist.

Bei $n$ Eingaben lautet die allgemeine Darstellung:
$$\mathbf{x}= \begin{bmatrix} x_1\\ x_2\\ \vdots\\ x_n \end{bmatrix} \in\mathbb{R}^{n}$$
**Warum verwendet man Vektoren?**
Die Vektorschreibweise ermöglicht es uns, Berechnungen mit vielen Eingaben kompakt und systematisch darzustellen. 

Später werden wir damit die gewichtete Summe als Skalarprodukt schreiben:
$$\mathbf{w}^{T}\mathbf{x}$$
Ausserdem bildet die Vektorschreibweise die Grundlage für die Berechnung ganzer neuronaler Schichten mithilfe von Matrizen.

**Wichtige Unterscheidung:** Ein Vektor beschreibt hier die Struktur unserer Eingabewerte. Er legt noch nicht fest, wie das Neuron diese Werte verarbeitet.

#### 1.3.3 Die Gewichte eines Neurons
Jede Eingabe $x_i$ eines künstlichen Neurons besitzt ein zugehöriges **Gewicht** $w_i$. Dieses bestimmt, wie stark und in welcher Richtung die Eingabe zur gewichteten Summe beiträgt. 

Dazu wird jede Eingabe mit ihrem Gewicht multipliziert:
$$w_ix_i$$
Die Gewichte sind zentrale Parameter eines künstlichen Neurons. Während des Trainings können sie angepasst werden, damit das Modell die gewünschte Zusammenhänge aus den Daten lernt. 
##### Positive, negative und neutrale Gewichte
Die Wirkung eines Gewichts hängt von seinem Betrag ab.
- Positives Gewicht $(w_i>0)$: Eine Erhöhung der Eingabe erhöht die gewichtete Summe.
- Negatives Gewicht $(w_i<0)$: Eine Erhöhung der Eingabe verringert die gewichtete Summe.
- Gewicht gleich null $(w_i=0)$: Die entsprechende Eingabe trägt nichts zur gewichteten Summe bei.
Je grösser der Betrag eines Gewichts, desto stärker reagiert die gewichtete Summe auf eine Änderung der zugehörigen Eingabe, sofern die anderen Eingaben konstant bleiben.

Wichtig: Ein grosses Gewicht bedeutet nicht automatisch, dass ein Merkmal insgesamt wichtiger ist. Dafür müssen wir unter anderem die Skalierung der Eingaben berücksichtigen. 

###### Beispiel: Zwei Eingaben mit unterschiedlichen Gewichten 
Wir verwenden dieselben Eingabewerte aus Abschnitt 1.3.1:
$$x_1 = 0.8, x_2 = 0.3$$
Nun weisen wir ihnen zwei Gewichte zu:
$$w_1 = 0.5, w_2 = -0.4$$
![Neuron mit gewichteten Verbindungen](images/download2.svg)
Ein positives und ein negatives Gewicht beeinflussen die gewichtete Summe unterschiedlich. 

Die einzelnen Beiträge berechnen wir durch Multiplikation:
$$w_1x_1=0.5\cdot0.8=0.40$$
$$w_2x_2=-0.4\cdot0.3=-0.12$$
Anschliessend addieren wir die Beiträge:
$$\begin{aligned} s&=w_1x_1+w_2x_2\\ &=0.40-0.12\\ &=\boxed{0.28} \end{aligned}$$
Die **gewichtete Summe beträgt 0.28.** Den Bias und die Aktivierungsfunktion wurde bewusst noch nicht berücksichtigt. 
#### Die Gewichte als Vektor
Genau wie die Eingaben können wir auch die Gewichte zu einem Vektor zusammenfassen:

$$\mathbf{w}= \begin{bmatrix} 0.5\\ -0.4 \end{bmatrix}$$
Damit ergibt sich:
$$\mathbf{w}^{T}\mathbf{x} = \begin{bmatrix}0.5&-0.4\end{bmatrix} \begin{bmatrix}0.8\\0.3\end{bmatrix} =0.28$$
Diese Berechnung bezeichnet man als **Skalarprodukt** zweier Vektoren. 

``` python
import numpy as np

# Eingaben und Gewichte als NumPy-Arrays
x_np = np.array(x)
w_np = np.array(w)

# Skalarprodukt berechnen
weighted_sum_np = np.dot(w_np, x_np)

print("Python:", weighted_sum)
print("NumPy:", weighted_sum_np)

```

Das Ergebnis ist eine einzelne Zahl, also ein Skalar. Für das Skalarprodukt müssen die beiden Vektoren hier dieselbe Anzahl an Komponenten besitzen.

**Wichtige Erkenntnis**
Gewichte bestimmen, wie ein Neuron seine Eingaben kombiniert. Sie beeinflussen die Berechnung und können während des Trainings verändert werden. 

Dabei ist zwischen zwei Vorgängen zu unterscheiden:
- **Forward Propagation:** Das Neuron berechnet mit seinen aktuellen Gewichten einen Ausgabewert.
- **Training:** Ein Lernalgorithmus passt die Gewichte anhand eines Optimierungsziels an. 
##### Matrixmultiplikation und Dimensionen

Die gewichtete Summe lässt sich auch mithilfe der Matrixmultiplikation berechnen.

Dabei spielt die Reihenfolge der Matrizen eine entscheidende Rolle.
$$\underbrace{\begin{bmatrix}0.28\end{bmatrix}}_{1\times1}$$
Bei einer Matrixmultiplikation müssen die inneren Dimensionen übereinstimmen.

Allgemein gilt:
$$(m\times n)\cdot(n\times p)=(m\times p)$$
Dabei bestimmen die inneren Dimensionen, wie viele Produkte pro Ergebniseintrag berechnet werden. Die äusseren Dimensionen bestimmen die Form des Ergebnisses.

Wird die Reihenfolge der beiden Vektoren umgekehrt, ergibt sich:
$$
\begin{bmatrix}  
0.40&-0.32\  
0.15&-0.12  
\end{bmatrix}$$

Das Ergebnis ist nun eine $(2\times2)$-Matrix statt einer einzelnen gewichteten Summe.

**Erkenntnis:** Matrixmultiplikation ist im Allgemeinen nicht kommutativ. Die Reihenfolge beeinflusst sowohl die Form als auch die Werte des Ergebnisses.

Die vollständigen Berechnungen sollten lauten:

Gewichte × Eingaben

$$\underbrace{\begin{bmatrix}0.5&-0.4\end{bmatrix}}_{1\times2} \underbrace{\begin{bmatrix}0.8\\0.3\end{bmatrix}}_{2\times1} = \underbrace{\begin{bmatrix}0.28\end{bmatrix}}_{1\times1}$$

Eingaben × Gewichte
$$\underbrace{\begin{bmatrix}0.8\\0.3\end{bmatrix}}_{2\times1} \underbrace{\begin{bmatrix}0.5&-0.4\end{bmatrix}}_{1\times2} = \underbrace{\begin{bmatrix} 0.40&-0.32\\ 0.15&-0.12 \end{bmatrix}}_{2\times2}$$
### 1.3.4 Der Bias eines Neurons
Bisher wurde die gewichtete Summe ausschliesslich aus Eingaben und Gewichten berechnet. 
$$s=\sum_{i=1}^{n}w_ix_i$$
Ein künstliches Neuron besitzt jedoch üblicherweise einen weiteren Parameter: den **Bias** $b$.

Der Bias ist ein zusätzlicher, lernbarer Parameter, der unabhängig von den Eingabewerten zur gewichteten Summe addiert wird. 

Damit ergibt sich:
$$\boxed{z=\sum_{i=1}^{n}w_ix_i+b}$$
**Weshalb benötigt man einen Bias?**
Ohne Bias ergibt sich bei Eingaben, die alle null sind, zwangsläufig eine gewichtete Summe von null. 

Mit einem Bias lässt sich dieser Ausgangswert verschieben. 

Das wird anhand eines einzelnen Eingabewerts besonders deutlich:
$$z = wx + b$$
Diese Gleichung entspricht einer Geraden.
- Das **Gewicht** $w$ bestimmt ihre Steigung.
- Der **Bias** $b$ bestimmt ihren Schnittpunkt mit der vertikalen Achse.

**Beispiel: Mein bisheriges Neuron**
Die Eingaben und Gewichte bleiben unverändert:
$$\mathbf{x}=\begin{bmatrix}0.8\\0.3\end{bmatrix}, \qquad \mathbf{w}=\begin{bmatrix}0.5\\-0.4\end{bmatrix}$$
Die gewichtete Summe betrug:
$$s=0.5\cdot0.8+(-0.4)\cdot0.3=0.28$$
Nun wird ein Bias von \(b=-0.10\) ergänzt:
$$\begin{aligned} z&=s+b\\ &=0.28-0.10\\ &=\boxed{0.18} \end{aligned}$$
Der Bias verändert die gewichtete Summe also von $0.28$ auf $0.18$, ohne dass sich die Eingaben oder Gewichte ändern.

**Zentrale Erkenntnis:** Gewichte bestimmen, wie die Eingaben zur Berechnung beitragen. Der Bias ermöglicht zusätzlich eine Verschiebung der gewichteten Summe. Beide sind Parameter, die beim Training angepasst werden können.

Der Wert z = 0.18 ist noch nicht zwingend der endgültige Output des Neurons, da die Aktivierungsfunktion noch nicht angewendet wurde. 

#### 1.3.5 Die Aktivierungsfunktion
Bisher wurde aus den Eingaben, Gewichten und dem Bias die gewichtete Summe $z$ berechnet:
$$z=\sum_{i=1}^{n}w_ix_i+b$$
Eine Aktivierungsfunktion $f$ verarbeitet diesen Wert und erzeugt daraus den Output $y$ des Neurons.
$$\boxed{y=f(z)}$$
Die Aktivierungsfunktion bestimmt somit, wie das Neuron auf seine gewichtete Summe reagiert. 

**Weshalb benötigt man eine Aktivierungsfunktion?**
Ohne nichtlineare Aktivierungsfunktionen könnte ein mehrschichtiges neuronales Netz nur affine Zusammenhänge darstellen. Auch mehrere hintereinanderliegende affine Schichten lassen sich mathematisch zu einer einzigen affinen Transformation zusammenfassen.

Nichtlineare Aktivierungsfunktionen ermöglichen dagegen, komplexere Zusammenhänge zwischen Eingaben und Ausgaben zu modellieren. 

Dabei gibt es unterschiedliche Aktivierungsfunktionen, die den Wert $z$ auf verschiedene Weise verändern.

#### Drei wichtige Aktivierungsfunktionen

**1. ReLU (Rectified Linear Unit)**
$$f(z)=\max(0,z)$$
Negative werte werden auf null gesetzt. Positive Werte bleiben unverändert. 
![download 4](images/download%204.svg)
**2. Sigmoid**
$$\sigma(z)=\frac{1}{1+e^{-z}}$$
Wandelt jeden reellen Wert in einen Wert zwischen 0 und 1 um. Wird beispielsweise bei binärer Klassifikation als Output-Aktivierung verwendet
![download 5](images/download%205.svg)
**3. Tanh (Tangens hyperbolicus)**
$$\tanh(z)=\frac{e^z-e^{-z}}{e^z+e^{-z}}$$
Wandelt jeden reellen in einen Wert zwischen -1 und 1 um. Im Gegensatz zu Sigmoid ist die Funktion um null zentriert. 
![download 6](images/download%206.svg)

Für unser erstes Neuron verwenden wir **ReLU**, weil die Berechnung einfach nachvollziehbar ist. 

**Beispiel: Unserg bisheriges Neuron mit ReLU**
Aus Abschnitt 1.3.4 haben wir bereits:
$$z = 0.18$$
Nun wird ReLU angewendet:
$$\begin{aligned} y&=\max(0,z)\\ &=\max(0,0.18)\\ &=\boxed{0.18} \end{aligned}$$
Da $z$ positiv ist, verändert ReLU diesen Wert nicht.

Wäre dagegen $z = -0.18$, ergäbe sich:
$$ y = max(0,-0.18) = 0 $$

**Zentrale Erkenntnis**
Ein künstliches Neuron führt damit zwei grundlegende Berechnungsschritte aus:
$$\underbrace{z=\mathbf{w}^{T}\mathbf{x}+b}_{\text{Affine Transformation}}$$
$$\underbrace{y=f(z)}_{\text{Aktivierung}}$$
**Damit ist die Vorwärtsberechnung (Forward Pass) unseres ersten künstlichen Neurons vollständig**

### 1.4 Zusammenfassung: Mein erstes künstliches Neuron

Ein künstliches Neuron verarbeitet numerische Eingaben in zwei Schritten: Zuerst wird eine gewichtete Summe inklusive Bias berechnet. Anschliessend wird eine Aktivierungsfunktion angewendet.

$$z=\mathbf{w}^{T}\mathbf{x}+b$$
$$y=f(z)$$

Für die erste Implementierung wurden zwei Eingaben, zwei Gewichte und die Aktivierungsfunktion ReLU verwendet.


$$
\mathbf{x} =
\begin{bmatrix}
0.8 \\
0.3
\end{bmatrix},
\qquad
\mathbf{w} =
\begin{bmatrix}
0.5 \\
-0.4
\end{bmatrix}
$$


Mit einem Bias von $b=0.2$ ergibt sich:

$$z=0.8\cdot0.5+0.3\cdot(-0.4)+0.2=0.48$$

Da der Wert positiv ist, bleibt er durch ReLU unverändert:

$$y=\max(0,0.48)=0.48$$

Bei einem Bias von $b=-0.5$ ergibt sich dagegen $z=-0.22$. ReLU setzt diesen negativen Wert auf null.

Beide Fälle wurden in Python mit NumPy erfolgreich überprüft.

**Meine wichtigsten Erkenntnisse:**

- Gewichte und Bias beeinflussen die Berechnung des Neurons.
- Vektoren und Matrixmultiplikation ermöglichen eine kompakte Darstellung.
- Die Dimensionen der Arrays müssen bei Matrixoperationen zusammenpassen.
- Die Aktivierungsfunktion bestimmt, wie die gewichtete Summe verarbeitet wird.
- Der Forward Pass berechnet einen Output, verändert aber noch keine Parameter.

Damit lässt sich ein einzelnes künstliches Neuron mathematisch beschreiben und selbst implementieren. Das Neuron besitzt allerdings noch keinen Lernalgorithmus. Seine Gewichte und sein Bias wurden bisher manuell festgelegt.