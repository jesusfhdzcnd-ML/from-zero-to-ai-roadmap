[← Módulo 01B: Bases de datos y tipos de datos](01b_databases_and_data_types.md) | [Portada](../../README.es.md) | [Siguiente: Módulo 03 — Análisis de datos y EDA →](03_data_analysis_and_wrangling.md) | [English](../02_math_for_data_and_ml.md)

# Módulo 02: Matemáticas esenciales para datos y Machine Learning

No hace falta un doctorado en matemáticas puras para trabajar bien en análisis de datos, ML o IA, pero sí necesitas soltura operativa en tres pilares:

1. **Álgebra lineal:** lenguaje de tablas, features, embeddings y capas neuronales.
2. **Cálculo multivariable y optimización:** cómo ajustan sus parámetros los modelos a partir del error.
3. **Probabilidad y estadística:** cómo cuantificar incertidumbre, ruido y generalización.

Cada ecuación se conecta directamente con [`src/lab01_math_gradient_descent.py`](../../src/lab01_math_gradient_descent.py).

---

## 1. Álgebra lineal: geometría de los datos

### 1.1 Vectores como puntos y embeddings

Una fila de $d$ variables numéricas es un vector $x \in \mathbb{R}^d$. Un *embedding* de texto generado por un LLM también es un vector (frecuentemente $d = 768$ o $1536$).

- **Norma euclidiana ($L_2$):** $\|x\|_2 = \sqrt{\sum_{i=1}^d x_i^2}$
- **Norma Manhattan ($L_1$):** $\|x\|_1 = \sum_{i=1}^d |x_i|$
- **Producto punto:** $x^\top y = \sum_{i=1}^d x_i y_i = \|x\|_2 \|y\|_2 \cos\theta$
- **Similitud coseno** (base de búsqueda semántica y RAG):
  $$\operatorname{cos\_sim}(x, y) = \frac{x^\top y}{\|x\|_2 \|y\|_2} \in [-1, 1]$$

### 1.2 Matrices como datasets y transformaciones

Una matriz de diseño $X \in \mathbb{R}^{n \times d}$ contiene $n$ observaciones y $d$ variables. La multiplicación $\hat{y} = Xw + b$ produce las $n$ predicciones lineales de golpe.

- **Rango:** número de columnas linealmente independientes. Si tienes `precio_usd` y `precio_eur = 0.92 * precio_usd`, no añades rango nuevo y creas **multicolinealidad**.
- **Matriz ortogonal ($Q^\top Q = I$):** rotación/reflexión pura; preserva normas y ángulos.
- **Inversa ($A^{-1}$):** en código numérico evita `np.linalg.inv(A)` y usa `np.linalg.solve(A, b)`.

### 1.3 Valores propios, vectores propios y SVD (base de PCA)

Para una matriz cuadrada, $Av = \lambda v$ define direcciones que $A$ solo estira sin rotar. Para *cualquier* matriz rectangular $X \in \mathbb{R}^{n \times d}$, la **descomposición en valores singulares (SVD)** factoriza:

$$X = U \Sigma V^\top$$

Con columnas centradas, la matriz de covarianza es $C = \frac{1}{n-1} X^\top X = V \left(\frac{\Sigma^2}{n-1}\right) V^\top$. Por tanto, **PCA es exactamente la SVD de los datos centrados**.

---

## 2. Cálculo multivariable y optimización

Entrenar un modelo equivale a resolver:

$$w^* = \arg\min_w \; L(w)$$

### 2.1 Derivadas parciales, gradiente y regla de la cadena

- $\frac{\partial L}{\partial w_j}$ mide cuánto cambia la pérdida al mover ligeramente $w_j$.
- El **gradiente** $\nabla L(w) = [\frac{\partial L}{\partial w_1}, \dots, \frac{\partial L}{\partial w_d}]^\top$ apunta hacia el **mayor crecimiento**; $-\nabla L(w)$ apunta hacia el **descenso más empinado**.
- **Regla de la cadena:** si $L = f(g(h(w)))$, entonces $\frac{dL}{dw} = \frac{df}{dg}\frac{dg}{dh}\frac{dh}{dw}$. *Backpropagation* en redes neuronales es simplemente aplicar esta regla de forma sistemática desde la pérdida hasta cada peso.

### 2.2 Descenso de gradiente

$$w^{(t+1)} = w^{(t)} - \eta \, \nabla L(w^{(t)})$$

| Tasa de aprendizaje $\eta$ | Comportamiento |
| :--- | :--- |
| Muy pequeña | Convergencia muy lenta |
| Adecuada | Descenso suave hacia el mínimo |
| Muy grande | Oscila sobre las paredes del valle o diverge a `NaN` |

### 2.3 Derivación breve: regresión lineal y ecuaciones normales

Para $L(w) = \frac{1}{2n}\|Xw - y\|_2^2$, el gradiente es $\nabla_w L(w) = \frac{1}{n}X^\top(Xw - y)$. Al igualar a cero se obtienen las **ecuaciones normales**:

$$(X^\top X) w^* = X^\top y$$

Al añadir regularización **Ridge ($L_2$)** con $\frac{\lambda}{2n}\|w\|_2^2$, la matriz $X^\top X + \lambda I$ siempre es invertible incluso con multicolinealidad.

### 2.4 Verificación numérica de gradientes

Cada vez que derives un gradiente a mano, contrástalo con diferencias finitas centrales:

$$\frac{\partial L}{\partial w_j} \approx \frac{L(w + \epsilon e_j) - L(w - \epsilon e_j)}{2\epsilon}, \quad \epsilon = 10^{-6}$$

```python
import numpy as np


def numerical_gradient(f, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    grad = np.zeros_like(w, dtype=float)
    for j in range(len(w)):
        e = np.zeros_like(w, dtype=float)
        e[j] = eps
        grad[j] = (f(w + e) - f(w - e)) / (2.0 * eps)
    return grad
```

### 2.5 Paisajes convexos vs. no convexos

- **Regresión lineal/logística, Ridge, Lasso, SVM:** **convexos** (todo mínimo local es el mínimo global único).
- **Redes neuronales:** **no convexos** (llenos de puntos silla y múltiples mínimos locales).

---

## 3. Probabilidad y estadística

### 3.1 Probabilidad condicional y teorema de Bayes

$$P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}$$

**Negligencia de tasa base:** si una enfermedad afecta a `1%` de la población ($P(D)=0.01$) y una prueba tiene sensibilidad `95%` y especificidad `95%`, un resultado positivo implica:

$$P(D \mid +) = \frac{0.95 \times 0.01}{0.95 \times 0.01 + 0.05 \times 0.99} \approx \mathbf{16.1\%}$$

Esta misma intuición explica por qué la **precisión** cae con clases muy desbalanceadas (Módulo 06).

### 3.2 Distribuciones esenciales

| Distribución | Tipo | Parámetros | Aparición típica |
| :--- | :--- | :--- | :--- |
| **Bernoulli** | Discreta $\{0,1\}$ | $p$ | Clic/no clic, etiqueta binaria |
| **Binomial** | Discreta $\{0..n\}$ | $n, p$ | Conversiones en $n$ visitas (A/B tests) |
| **Poisson** | Discreta $\{0,1,\dots\}$ | $\lambda$ | Conteos por unidad de tiempo |
| **Normal** | Continua $\mathbb{R}$ | $\mu, \sigma^2$ | Errores, medias muestrales (TLC) |
| **Exponencial** | Continua $[0,\infty)$ | $\lambda$ | Tiempos de espera entre eventos |

### 3.3 Esperanza, varianza y correlación

- $\mathbb{E}[aX + bY] = a\mathbb{E}[X] + b\mathbb{E}[Y]$
- $\operatorname{Var}(X) = \mathbb{E}[(X - \mu)^2]$, $\operatorname{Var}(aX) = a^2\operatorname{Var}(X)$
- **Correlación de Pearson:** $\rho(X, Y) = \frac{\operatorname{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1]$. Solo detecta relación **lineal**: $Y = X^2$ simétrico puede tener $\rho = 0$.

### 3.4 Ley de los grandes números y Teorema del Límite Central (TLC)

La media muestral $\bar{X}_n$ converge a $\mu$ y su distribución se aproxima a una Normal con error estándar:

$$\operatorname{SE}(\bar{X}_n) = \frac{\sigma}{\sqrt{n}}$$

Reducir el error de estimación a la mitad requiere **4 veces más datos**, no el doble.

### 3.5 MLE frente a MAP

- **MLE:** maximiza $\sum_i \log P(y_i \mid x_i; \theta)$. Bajo ruido gaussiano equivale a minimizar **MSE**; bajo etiquetas Bernoulli equivale a minimizar **Log-Loss (entropía cruzada binaria)**.
- **MAP:** añade un *prior* $\log P(\theta)$: un *prior* gaussiano produce **Ridge ($L_2$)**; uno de Laplace produce **Lasso ($L_1$)**.

---

## 4. Laboratorio ejecutable

```bash
MPLBACKEND=Agg python src/lab01_math_gradient_descent.py
```

[`src/lab01_math_gradient_descent.py`](../../src/lab01_math_gradient_descent.py) verifica gradientes analíticos contra diferencias finitas (`< 1e-6`), convergencia exacta a ecuaciones normales y contracción monotónica L2.

![Descenso de gradiente y regularización L2](../../outputs/lab01_gradient_descent.png)

---

## 5. Ejercicios prácticos

1. **Búsqueda por similitud coseno:** crea 5 vectores normalizados en $\mathbb{R}^4$ y encuentra el más cercano a un vector consulta usando solo multiplicación matriz-vector.
2. **Geometría del escalado:** multiplica una columna por `100` en `lab01` sin estandarizar y observa qué le pasa a los contornos y a la convergencia.
3. **Gradiente logístico:** demuestra que el gradiente de la entropía cruzada binaria se simplifica a $\frac{1}{n}X^\top(\hat{p}-y)$.
4. **TLC empírico:** toma 10,000 medias muestrales de tamaño $n = 5, 30, 100$ de una distribución exponencial y compara sus histogramas.
5. **Simulación de Bayes:** reproduce en NumPy el `16.1%` de valor predictivo positivo sobre 1,000,000 de personas simuladas.

---

## Lista de verificación

- [ ] Calculo normas, producto punto y similitud coseno y entiendo su uso en embeddings.
- [ ] Entiendo geométricamente qué son rango, multicolinealidad y SVD/PCA.
- [ ] Sé verificar cualquier gradiente analítico contra diferencias finitas centrales.
- [ ] Aplico el teorema de Bayes sin caer en negligencia de tasa base.
- [ ] Conecto MSE y Log-Loss con MLE gaussiano/Bernoulli, y Ridge/Lasso con priors MAP.

---

[← Módulo 01B: Bases de datos y tipos de datos](01b_databases_and_data_types.md) | [Portada](../../README.es.md) | [Siguiente: Módulo 03 — Análisis de datos y EDA →](03_data_analysis_and_wrangling.md) | [English](../02_math_for_data_and_ml.md)
