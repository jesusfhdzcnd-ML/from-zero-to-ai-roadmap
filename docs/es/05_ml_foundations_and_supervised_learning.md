[← Módulo 04: Estadística y pruebas A/B](04_statistical_thinking_and_experimentation.md) | [Portada](../../README.es.md) | [Siguiente: Módulo 06 — Ensambles y evaluación →](06_ensembles_feature_engineering_and_evaluation.md) | [English](../05_ml_foundations_and_supervised_learning.md)

# Módulo 05: Fundamentos de Machine Learning clásico y algoritmos principales

![Ilustración editorial: contornos de superficie de pérdida convexa con descenso de gradiente y curva de sesgo-varianza](../../assets/illustration_ml_foundations.png)

Con las bases de bases de datos, tipos de datos, inferencia estadística y geometría listas, este módulo presenta el **marco formal del aprendizaje automático**: teoría de aprendizaje estadístico, derivación algebraica exacta de sesgo-varianza, objetivos matemáticos de los algoritmos clásicos y la matriz maestra que conecta cada **tipo de dato** (Módulo 01B) con la pérdida, el split y el modelo adecuados.

---

## 1. Planteamiento formal de aprendizaje estadístico

Suponemos pares $(X_i, Y_i) \in \mathcal{X} \times \mathcal{Y}$ extraídos de una distribución conjunta desconocida $P(X, Y)$. Dada una función de pérdida $\ell : \hat{\mathcal{Y}} \times \mathcal{Y} \to \mathbb{R}_{\ge 0}$, el **riesgo poblacional** es:

$$R(f) = \mathbb{E}_{(X, Y) \sim P}\big[\,\ell(f(X), Y)\,\big]$$

### 1.1 Predictor Bayes-óptimo $f^*$ y riesgo Bayesiano $R^*$

| Pérdida $\ell(\hat{y}, y)$ | Fórmula | Predictor Bayes-óptimo $f^*(x)$ | Consecuencia |
| :--- | :--- | :--- | :--- |
| **Error cuadrático (MSE)** | $(\hat{y} - y)^2$ | $\mathbb{E}[Y \mid X = x]$ | Sensible a outliers; óptimo bajo ruido gaussiano |
| **Error absoluto (MAE)** | $|\hat{y} - y|$ | $\operatorname{median}(Y \mid X = x)$ | Robusto frente a colas pesadas |
| **Pinball (cuantil $\tau$)** | $\max(\tau(y-\hat{y}), (\tau-1)(y-\hat{y}))$ | $Q_\tau(Y \mid X = x)$ | Intervalos predictivos y costos asimétricos |
| **0–1 clasificación** | $\mathbb{I}[\hat{y} \neq y]$ | $\arg\max_k P(Y=k \mid X=x)$ | No convexa ni continua (usamos sustitutos suaves) |
| **Entropía cruzada binaria** | $-[y\ln p + (1-y)\ln(1-p)]$ | $P(Y=1 \mid X=x)$ | Regla estrictamente propia: produce probabilidades calibradas |
| **Devianza Poisson** | $\hat{y} - y\ln\hat{y}$ | $\mathbb{E}[Y \mid X = x]$ ($\hat{y} > 0$) | Pérdida natural para conteos no negativos |

### 1.2 ERM, SRM y descomposición del exceso de riesgo

Como no conocemos $P$, minimizamos el riesgo empírico (**ERM**), y para evitar memorizar ruido añadimos una penalización de complejidad (**SRM**):

$$\hat{f}_{\text{SRM}} = \arg\min_{f \in \mathcal{H}} \; \frac{1}{n}\sum_{i=1}^n \ell(f(x_i), y_i) + \lambda \, \Omega(f)$$

$$\underbrace{R(\hat{f}) - R^*}_{\text{Exceso de riesgo}} = \underbrace{\Big(\inf_{f \in \mathcal{H}} R(f) - R^*\Big)}_{\text{Error de aproximación}} + \underbrace{\Big(R(\hat{f}) - \inf_{f \in \mathcal{H}} R(f)\Big)}_{\text{Error de estimación}}$$

---

## 2. Derivación exacta de la descomposición sesgo-varianza

Supón $Y = f(x) + \varepsilon$ con $\mathbb{E}[\varepsilon]=0$, $\operatorname{Var}(\varepsilon)=\sigma^2$ y $\varepsilon$ independiente de la muestra de entrenamiento $\mathcal{D}$. Sea $\bar{f}(x) = \mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(x)]$:

$$\begin{aligned}
\mathbb{E}_{\mathcal{D},\varepsilon}\big[(Y - \hat{f}_{\mathcal{D}}(x))^2\big]
&= \mathbb{E}\big[(f(x) - \hat{f}_{\mathcal{D}}(x))^2\big] + \underbrace{\mathbb{E}[\varepsilon^2]}_{\sigma^2} + \underbrace{2\,\mathbb{E}[\varepsilon]\,\mathbb{E}[f(x)-\hat{f}_{\mathcal{D}}(x)]}_{=\,0} \\
&= \mathbb{E}\big[((f(x) - \bar{f}(x)) + (\bar{f}(x) - \hat{f}_{\mathcal{D}}(x)))^2\big] + \sigma^2 \\
&= \underbrace{(f(x) - \bar{f}(x))^2}_{\operatorname{Bias}^2[\hat{f}(x)]} + \underbrace{\mathbb{E}_{\mathcal{D}}\big[(\hat{f}_{\mathcal{D}}(x) - \bar{f}(x))^2\big]}_{\operatorname{Var}[\hat{f}_{\mathcal{D}}(x)]} + \underbrace{\sigma^2}_{\text{Ruido irreducible}}
\end{aligned}$$

El término cruzado se anula porque $\mathbb{E}_{\mathcal{D}}[\bar{f}(x)-\hat{f}_{\mathcal{D}}(x)]=0$.

| Régimen | Error train | Error validación | Causa | Corrección típica |
| :--- | :--- | :--- | :--- | :--- |
| **Sesgo alto (underfitting)** | Alto | Alto | Clase $\mathcal{H}$ demasiado simple | Mejores features, mayor capacidad, menor $\lambda$ |
| **Ajuste equilibrado** | Bajo | Bajo (cercano a train) | Complejidad acorde a señal y $n$ | Confirmar estabilidad entre folds |
| **Varianza alta (overfitting)** | Muy bajo | Muy superior a train | El modelo memoriza ruido | Más datos, regularización, bagging |

---

## 3. Partición de datos y fuga (*data leakage*)

- **`StratifiedKFold` aleatorio:** solo válido si las filas son i.i.d. y no hay orden temporal.
- **`TimeSeriesSplit`:** obligatorio en pronóstico, churn o logs; entrenar en el pasado y evaluar en el futuro (con joins Point-in-Time de [Módulo 01B](01b_databases_and_data_types.md)).
- **`StratifiedGroupKFold`:** obligatorio cuando varias filas comparten entidad (`patient_id`, `user_id`, `slide_id`; ver [caso Cellpose](10_case_study_cellpose_cell_modeling.md)).
- **Spatial Block CV:** obligatorio en datos geoespaciales para evitar memorizar vecinos cercanos.

Formas clásicas de leakage:
1. Preprocesamiento (`StandardScaler`, imputadores) ajustado antes del split.
2. Selección de variables antes de validación cruzada (en `lab04` inventa `~79%` de exactitud en ruido puro).
3. Fuga temporal o de objetivo (columnas posteriores al evento o `tx_day >= as_of_day` en SQL; ver `lab08`).
4. Fuga por grupo o duplicados repartidos entre train y test.

---

## 4. Formulaciones matemáticas de los algoritmos clásicos

### 4.1 Modelos lineales regularizados (convexos)

Sobre $X \in \mathbb{R}^{n \times d}$ estandarizada (nunca penalices el intercepto $b$):
- **OLS:** $\min_{w,b} \frac{1}{2n}\|Xw + b\mathbf{1} - y\|_2^2$
- **Ridge ($L_2$):** añade $\frac{\lambda}{2n}\|w\|_2^2$; solución cerrada $(X^\top X + \lambda I)^{-1}X^\top y$. Eleva todos los autovalores en $\lambda$ y estabiliza colinealidad.
- **Lasso ($L_1$):** añade $\frac{\lambda}{n}\|w\|_1$; las esquinas del rombo $L_1$ llevan pesos irrelevantes exactamente a cero.
- **ElasticNet:** combina $\lambda_1 \|w\|_1 + \frac{\lambda_2}{2}\|w\|_2^2$.

### 4.2 Regresión logística y Softmax (estrictamente convexa)

Modela el log-odds linealmente: $\ln\frac{p_i}{1-p_i} = w^\top x_i + b$. Con penalización $L_2$:

$$L(w, b) = -\frac{1}{n}\sum_{i=1}^n [y_i \ln p_i + (1-y_i)\ln(1-p_i)] + \frac{\lambda}{2n}\|w\|_2^2$$

Su Hessiana $H_w = \frac{1}{n}X^\top\operatorname{diag}(p_i(1-p_i))X + \frac{\lambda}{n}I \succ 0$ garantiza un **mínimo global único**. Para $K > 2$ clases se generaliza con Softmax.

### 4.3 Árboles de decisión (CART)

Eligen el corte `(variable j, umbral s)` que maximiza la reducción ponderada de impureza:

$$\Delta I(t; j, s) = I(t) - \frac{n_L}{n_t} I(t_L) - \frac{n_R}{n_t} I(t_R)$$

con Gini ($1-\sum_k p_{tk}^2$), entropía ($-\sum_k p_{tk}\log_2 p_{tk}$) o varianza MSE. Al depender solo del **orden**, CART es invariante a transformaciones monótonas (no necesita escalado).

### 4.4 Máquinas de vectores de soporte (SVM y kernel RBF)

Con etiquetas $y_i \in \{-1, +1\}$:

$$\min_{w,b,\xi}\;\frac{1}{2}\|w\|_2^2 + C\sum_{i=1}^n \xi_i \quad \text{s.a.} \quad y_i(w^\top x_i + b) \ge 1 - \xi_i,\;\xi_i \ge 0$$

Equivale a minimizar *hinge loss* regularizada con $L_2$. El truco del kernel reemplaza $\phi(x_i)^\top\phi(x_j)$ por $K(x_i, x_j)$, por ejemplo RBF: $K_{\text{RBF}}(x, x') = \exp(-\gamma\|x - x'\|_2^2)$.

### 4.5 Clasificadores generativos vs. discriminativos

- **Discriminativos** (Logística, SVM, árboles, redes): modelan $P(Y \mid X)$ directamente.
- **Generativos** (Naive Bayes, LDA/QDA): modelan $P(X \mid Y)P(Y)$ e invierten por Bayes; útiles con muy pocos datos, aunque Naive Bayes tiende a dar probabilidades demasiado extremas.

---

## 5. Matriz maestra: tipo de dato → pérdida → split → modelo

| Tipo de dato / objetivo | Pérdida / métrica | Split adecuado | Modelo inicial sólido |
| :--- | :--- | :--- | :--- |
| **Continuo de razón (ruido gaussiano)** | MSE / RMSE, $R^2$ | `KFold` (o Grupo/Tiempo) | Ridge → `HistGradientBoostingRegressor` |
| **Colas pesadas / outliers** | MAE / Huber | `KFold` (o Grupo/Tiempo) | `HuberRegressor` / GBDT (`absolute_error`) |
| **Conteos ($\mathbb{Z}_{\ge 0}$)** | Devianza Poisson / Tweedie | `KFold` (o Grupo/Tiempo) | `PoissonRegressor` → GBDT (`poisson`) |
| **Binario desbalanceado** | BCE + **PR-AUC**, Brier | `Stratified(Group)KFold` | Logística → GBDT + ajuste de umbral |
| **Ordinal** | QWK / MAE / ordinal | `StratifiedKFold` | Modelo ordinal / GBDT |
| **Composicional ($\sum x_j = 1$)** | Según objetivo | Unidad independiente | **CLR** + Ridge/Logística o GBDT |
| **Series de tiempo / panel** | MAE / WAPE / Pinball | **`TimeSeriesSplit`** | Naive estacional → GBDT con lags |
| **Entidades repetidas / láminas** | PR-AUC, ROC-AUC, Brier | **`StratifiedGroupKFold`** | Normalización por grupo + Logística/GBDT |
| **Geoespacial `(lat, lon)`** | Métrica de dominio | **Spatial Block CV** | Distancias proyectadas + GBDT / Kriging |
| **Supervivencia censurada $(T,\delta)$** | Verosimilitud parcial / C-index | Estratificado en $\delta$ | Kaplan-Meier → Cox PH / RSF |
| **Texto / Imágenes** | Entropía cruzada / macro-F1 | Por entidad/tiempo | TF-IDF + Logística / `regionprops` → Transformers / CNNs |

Empieza siempre por un baseline trivial (*Dummy*) y un baseline convexo (Ridge / Logística) dentro de un `Pipeline`.

---

## 6. Laboratorios ejecutables

```bash
MPLBACKEND=Agg python src/lab01_math_gradient_descent.py
MPLBACKEND=Agg python src/lab04_bias_variance_and_leakage.py
```

[`src/lab04_bias_variance_and_leakage.py`](../../src/lab04_bias_variance_and_leakage.py) muestra la curva en U polinomial con rescate Ridge y prueba cómo seleccionar variables antes de CV inventa `~79%` de exactitud en ruido puro frente a `~52%` honesto en un `Pipeline`.

![Curva sesgo-varianza y fuga de datos](../../outputs/lab04_bias_variance_leakage.png)

---

## 7. Ejercicios prácticos

1. Demuestra que el minimizador de $\mathbb{E}[(Y - a)^2]$ es $\mathbb{E}[Y]$ y el de $\mathbb{E}[|Y - a|]$ es la mediana.
2. Calcula en NumPy la Hessiana logística $H_w$ y verifica que todos sus autovalores son estrictamente positivos.
3. Ajusta OLS frente a Ridge (`alpha = [0.01, 1, 100]`) sobre variables colineales estandarizadas.
4. Barre `max_depth` de `1` a `20` en un `DecisionTreeClassifier` y comprueba que aplicar `np.exp(x)` no cambia su exactitud.

---

## Lista de verificación

- [ ] Conozco los predictores Bayes-óptimos de MSE, MAE, BCE y 0–1.
- [ ] Puedo derivar $\operatorname{Bias}^2 + \operatorname{Var} + \sigma^2$.
- [ ] Conozco las formulaciones y propiedades de convexidad de OLS/Ridge/Lasso, Logística, CART y SVM.
- [ ] Elijo correctamente splits i.i.d., temporales, por grupo y espaciales.
- [ ] Uso la matriz maestra para conectar tipo de dato, pérdida, validación y modelo.

---

[← Módulo 04: Estadística y pruebas A/B](04_statistical_thinking_and_experimentation.md) | [Portada](../../README.es.md) | [Siguiente: Módulo 06 — Ensambles y evaluación →](06_ensembles_feature_engineering_and_evaluation.md) | [English](../05_ml_foundations_and_supervised_learning.md)
