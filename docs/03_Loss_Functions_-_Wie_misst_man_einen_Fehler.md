## 3.1 Von der Vorhersage zum Fehler

Unser bisheriges neuronales Netz besitzt die Architektur:

$$  
2\rightarrow3\rightarrow2\rightarrow1  
$$

Es berechnet für unseren Eingabevektor den Output:

$$  
\hat{y}=0.3292  
$$

Das Symbol $\hat{y}$ bezeichnet eine **Vorhersage** des Modells.

Allerdings lässt sich anhand dieses Wertes allein nicht beurteilen, ob die Vorhersage gut oder schlecht ist.

Dafür benötigt man einen **Zielwert (Target)**, mit dem die Vorhersage verglichen werden kann.

Angenommen, der gewünschte Zielwert beträgt:

$$  
y=0.8  
$$

Dann unterscheiden sich Vorhersage und Zielwert:

$$  
e=\hat{y}-y  
$$

$$  
e=0.3292-0.8=\boxed{-0.4708}  
$$

Dieser Unterschied wird als Vorhersagefehler beziehungsweise _Residual_ bezeichnet.

Das negative Vorzeichen zeigt, dass die Vorhersage unter dem Zielwert liegt.

### Weshalb reicht der einfache Fehler nicht aus?

Bei mehreren Vorhersagen können positive und negative Fehler einander aufheben.

Beispielsweise:

$$  
e_1=-0.5,\qquad e_2=+0.5  
$$

Der durchschnittliche Fehler wäre:

$$  
\frac{-0.5+0.5}{2}=0  
$$

Obwohl beide Vorhersagen vom jeweiligen Zielwert abweichen, ergibt sich ein durchschnittlicher Fehler von null.

Deshalb verwendet man **Loss Functions (Verlustfunktionen)**, die die Abweichungen auf geeignete Weise bewerten.

Eine solche Funktion bildet die Vorhersage und den Zielwert auf einen numerischen Verlust ab, den man beim Training minimieren möchte.

Allgemein lässt sich dies darstellen als:

$$  
L(y,\hat{y})  
$$

Dabei bezeichnet $L$ die Verlustfunktion, $y$ den tatsächlichen Zielwert und $\hat{y}$ die Vorhersage des Netzwerks.

**Erkenntnis:** Der Forward Pass berechnet eine Vorhersage. Die Loss Function bewertet anschliessend, wie stark diese Vorhersage vom gewünschten Zielwert abweicht. Sie verändert dabei noch keine Gewichte oder Bias-Werte.

---
## 3.2 Mean Squared Error (MSE)
Der _Mean Squared Error_ (mittlerer quadratischer Fehler) ist eine häufig verwendete Verlustfunktion für Regressionsprobleme, bei denen ein Modell numerische Werte vorhersagt.

Die Grundidee besteht darin, die Differenz zwischen Vorhersage und Zielwert zu quadrieren.

### **Warum wird der Fehler quadriert?**

Aus Abschnitt 3.1 kennen wir bereits unseren Vorhersagefehler:

$$e=\hat y-y=-0.4708$$

Quadrieren wir diesen Wert, erhalten wir:
$$e^2=(-0.4708)^2=0.22165264 $$

Dadurch ergeben sich zwei wichtige Eigenschaften:

1. **Negative und positive Fehler können sich nicht mehr gegenseitig aufheben.** Durch das Quadrieren werden beide positiv oder null.
2. **Grosse Fehler werden stärker bestraft als kleine Fehler.** Ein Fehler von $0.8$ ergibt beispielsweise $0.64$, während ein Fehler von $0.2$ nur $0.04$ ergibt.

### **Die mathematische Formel**

Für eine einzelne Vorhersage lautet der quadratische Fehler:

$$L(y,\hat y)=(\hat y-y)^2$$

Bei mehreren Vorhersagen berechnet man den Durchschnitt dieser quadrierten Fehler:

$$\boxed{\operatorname{MSE}=\frac{1}{n}\sum_{i=1}^{n}(\hat y_i-y_i)^2}$$

Dabei gilt:

- $n$: Anzahl der Vorhersagen beziehungsweise Trainingsbeispiele.
- $y_i$: Tatsächlicher Zielwert des Beispiels $i$.
- $\hat y_i$: Vorhersage des Modells für Beispiel $i$.
- $\sum$: Alle quadrierten Fehler werden addiert.

Das Wort _Mean_ bedeutet also, dass der Durchschnitt über mehrere Beispiele gebildet wird.

### **Unser bisheriges neuronales Netz**

Für unseren einzelnen Eingabevektor haben wir:

$$\hat y=0.3292,\qquad y=0.8$$

Daraus ergibt sich:

$$\boxed{L=(0.3292-0.8)^2=0.22165264}$$

Dieser Wert beschreibt, wie gross der quadratische Fehler unserer Vorhersage ist.

### Beispiel mit mehreren Vorhersagen

Bisher wurde der quadratische Fehler für eine einzelne Vorhersage berechnet. Bei mehreren Trainingsbeispielen wird der Durchschnitt der quadrierten Fehler gebildet.

Angenommen, ein Modell liefert drei Vorhersagen:

| Beispiel | Zielwert $y_i$ | Vorhersage $\hat{y}_i$ |
| -------- | -------------- | ---------------------- |
| 1        | 1.0            | 0.8                    |
| 2        | 0.5            | 0.9                    |
| 3        | 0.2            | 0.3                    |

Zuerst werden die einzelnen Fehler berechnet:

$$  
\begin{aligned}  
e_1 &= 0.8-1.0=-0.2\  
e_2 &= 0.9-0.5=0.4\  
e_3 &= 0.3-0.2=0.1  
\end{aligned}  
$$

Anschliessend werden die Fehler quadriert und deren Mittelwert berechnet:

$$  
\begin{aligned}  
\operatorname{MSE}  
&=\frac{(-0.2)^2+(0.4)^2+(0.1)^2}{3}\  
&=\frac{0.04+0.16+0.01}{3}\  
&=\boxed{0.07}  
\end{aligned}  
$$

### Warum der Mittelwert?

Würden die quadrierten Fehler lediglich addiert, wäre das Ergebnis von der Anzahl der Trainingsbeispiele abhängig.

Für unsere drei Beispiele beträgt die Summe:

$$  
0.04+0.16+0.01=0.21  
$$

Würden dieselben drei Beispiele verdoppelt, ergäbe sich eine Summe von $0.42$. Die durchschnittliche Abweichung hätte sich jedoch nicht verändert.

Der MSE berücksichtigt die Anzahl der Beispiele und bleibt in diesem Fall bei $0.07$.

**Erkenntnis:** Der Mittelwert ermöglicht es, den durchschnittlichen quadratischen Fehler unabhängig von der Anzahl der betrachteten Beispiele auszudrücken.

### Python-Implementierung

Mit NumPy lassen sich die Fehler mehrerer Vorhersagen elementweise berechnen:

```
import numpy as np

y_pred = np.array([0.8, 0.9, 0.3])
y_true = np.array([1.0, 0.5, 0.2])

errors = y_pred - y_true
squared_errors = errors ** 2

mse_value = np.mean(squared_errors)

print("Mean Squared Error:", mse_value)
```

Ausgabe:

```
Mean Squared Error: 0.07
```

Da diese Berechnung wiederholt benötigt wird, lässt sie sich in einer Funktion zusammenfassen:

```
def mse(y_true, y_pred):
    errors = y_pred - y_true
    squared_errors = errors ** 2
    return np.mean(squared_errors)
```

Die Funktion berechnet die Differenz zwischen Vorhersagen und Zielwerten, quadriert die Fehler und gibt anschliessend deren Mittelwert zurück.

**Implementierung:** `loss.py` im Projekt `neural-network-from-scratch`.

**Erkenntnis:** Der MSE misst die durchschnittliche quadrierte Abweichung zwischen Vorhersagen und Zielwerten. Je kleiner der MSE, desto näher liegen die Vorhersagen im quadratischen Fehlersinn an den Zielwerten. Ein MSE von null bedeutet, dass alle betrachteten Vorhersagen exakt mit ihren Zielwerten übereinstimmen.

---
## 3.3 Mean Absolute Error (MAE)

Der _Mean Absolute Error_ (mittlerer absoluter Fehler) ist eine weitere häufig verwendete Verlustfunktion für Regressionsprobleme.

Im Gegensatz zum MSE werden die Fehler beim MAE nicht quadriert. Stattdessen wird der **Absolutbetrag** der Differenz zwischen Vorhersage und Zielwert berechnet.

### Warum verwendet man den Absolutbetrag?

Aus Abschnitt 3.1 kennen wir den Vorhersagefehler unseres neuronalen Netzes:

$$  
e=\hat{y}-y=0.3292-0.8=-0.4708  
$$

Der Absolutbetrag entfernt das negative Vorzeichen:

$$  
|e|=|-0.4708|=0.4708  
$$

Dadurch können sich positive und negative Fehler nicht mehr gegenseitig aufheben.

Anders als beim Quadrieren wächst der absolute Fehler linear mit der Grösse der Abweichung.

### Die mathematische Formel

Für eine einzelne Vorhersage lautet der absolute Fehler:

$$  
L(y,\hat{y})=|\hat{y}-y|  
$$

Bei mehreren Vorhersagen wird der Mittelwert aller absoluten Fehler berechnet:

$$  
\boxed{\operatorname{MAE}=\frac{1}{n}\sum_{i=1}^{n}|\hat{y}_i-y_i|}  
$$

Dabei bezeichnet $n$ die Anzahl der betrachteten Beispiele, $y_i$ den jeweiligen Zielwert und $\hat{y}_i$ die Vorhersage.

### Beispiel mit drei Vorhersagen

Wir verwenden dieselben Werte wie beim MSE:

|Beispiel|Zielwert $y_i$|Vorhersage $\hat{y}_i$|
|---|---|---|
|1|1.0|0.8|
|2|0.5|0.9|
|3|0.2|0.3|

Die absoluten Fehler betragen:

$$  
\begin{aligned}  
|e_1|&=|0.8-1.0|=0.2\  
|e_2|&=|0.9-0.5|=0.4\  
|e_3|&=|0.3-0.2|=0.1  
\end{aligned}  
$$

Anschliessend wird der Mittelwert berechnet:

$$  
\begin{aligned}  
\operatorname{MAE}  
&=\frac{0.2+0.4+0.1}{3}\  
&=\frac{0.7}{3}\  
&\approx\boxed{0.2333}  
\end{aligned}  
$$

Der durchschnittliche absolute Vorhersagefehler beträgt somit ungefähr $0.2333$.

### Vergleich zwischen MSE und MAE

Beide Verlustfunktionen messen die Abweichung zwischen Vorhersagen und Zielwerten, unterscheiden sich jedoch darin, wie sie grosse Fehler bewerten.

|Eigenschaft|MSE|MAE|
|---|---|---|
|Berechnung|Fehler quadrieren|Absolutbetrag|
|Grosse Fehler|Überproportional gewichtet|Linear gewichtet|
|Ausreisser|Empfindlicher|Robuster|
|Differenzierbarkeit|Überall differenzierbar|Bei Fehler null nicht differenzierbar|
|Typischer Einsatz|Training von Regressionsmodellen|Robuste Regression und Evaluation|

Für unsere drei Beispiele ergeben sich:

$$  
\operatorname{MSE}=0.07  
$$

$$  
\operatorname{MAE}\approx0.2333  
$$

Die beiden Zahlen lassen sich nicht unmittelbar als besser oder schlechter vergleichen, da MSE quadrierte Abweichungen und MAE absolute Abweichungen misst.

Welche Verlustfunktion geeigneter ist, hängt von der jeweiligen Problemstellung ab.

### Python-Implementierung

Mit NumPy lässt sich der MAE durch die Kombination von `np.abs()` und `np.mean()` berechnen:

```
absolute_errors = np.abs(y_pred - y_true)
mae_value = np.mean(absolute_errors)

print("Absolute Fehler:", absolute_errors)
print("Mean Absolute Error:", mae_value)
```

Ausgabe:

```
Absolute Fehler: [0.2 0.4 0.1]
Mean Absolute Error: 0.2333333333333333
```

Die Berechnung lässt sich ebenfalls in einer wiederverwendbaren Funktion zusammenfassen:

```
def mae(y_true, y_pred):
    absolute_errors = np.abs(y_pred - y_true)
    return np.mean(absolute_errors)
```

Die Funktion berechnet die absoluten Abweichungen und gibt deren Mittelwert zurück.

**Implementierung:** `loss.py` im Projekt `neural-network-from-scratch`.

**Erkenntnis:** MSE und MAE bieten zwei unterschiedliche Möglichkeiten, Vorhersagefehler zu bewerten. Während MSE grosse Abweichungen stärker gewichtet, behandelt MAE die absolute Fehlergrösse linear. Die Wahl der Verlustfunktion beeinflusst später, wie das neuronale Netz seine Parameter beim Training anpasst.

---
## 3.4 Zusammenhang zwischen Loss Function und Training

Mit MSE und MAE lässt sich berechnen, wie stark die Vorhersagen eines neuronalen Netzes von den tatsächlichen Zielwerten abweichen.

Allerdings reicht es für das Training nicht aus, lediglich den Fehler zu kennen.

Entscheidend ist die Frage: **Wie müssen die Gewichte und Bias-Werte verändert werden, damit der Loss kleiner wird?**

Dafür werden Ableitungen benötigt.

### Die Ableitung der Loss Function

Eine Ableitung beschreibt, wie sich der Wert einer Funktion verändert, wenn ihre Eingabe geringfügig verändert wird.

Für den quadratischen Fehler eines einzelnen Beispiels gilt:

$$  
L=(\hat y-y)^2  
$$

Die Ableitung nach der Vorhersage lautet:

$$  
\frac{\partial L}{\partial\hat y}=2(\hat y-y)  
$$

Für unser bisheriges neuronales Netz ergibt sich:

$$  
\begin{aligned}  
\frac{\partial L}{\partial\hat y}  
&=2(0.3292-0.8)\  
&=\boxed{-0.9416}  
\end{aligned}  
$$

Die negative Ableitung zeigt, dass eine kleine Erhöhung der Vorhersage den Loss verringern würde.

Bei einer positiven Ableitung würde dagegen eine kleine Verringerung der Vorhersage den Loss reduzieren.

### Von der Vorhersage zu den Gewichten

Die Vorhersage wird durch die Gewichte und Bias-Werte des neuronalen Netzes bestimmt.

Deshalb müssen die Ableitungen des Loss nach diesen Parametern berechnet werden.

Dabei spielen zwei Konzepte eine wichtige Rolle:

- **Backpropagation:** Berechnet mithilfe der Kettenregel, wie die einzelnen Parameter den Loss beeinflussen.
- **Gradient Descent:** Verwendet die berechneten Gradienten, um die Parameter schrittweise anzupassen.

Dieser Vorgang wird während des Trainings wiederholt, um den Loss möglichst zu reduzieren.

**Erkenntnis:** Eine Loss Function beschreibt nicht nur den Vorhersagefehler. Ihre Ableitungen liefern die Grundlage dafür, dass ein neuronales Netz seine Gewichte und Bias-Werte gezielt optimieren kann.