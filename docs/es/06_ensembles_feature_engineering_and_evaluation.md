[← Módulo 05: Fundamentos de ML](05_ml_foundations_and_supervised_learning.md) | [Portada](../../README.es.md) | [Siguiente: Módulo 07 — Aprendizaje no supervisado →](07_unsupervised_learning_and_dimensionality.md) | [English](../06_ensembles_feature_engineering_and_evaluation.md)

# Módulo 06: Ingeniería de variables, ensambles y evaluación rigurosa

En datos tabulares reales (finanzas, salud, logística, fraude, retención), **buenas variables, pipelines sin fuga, árboles con boosting y la métrica correcta** superan de forma consistente a modelos profundos complejos.

---

## 1. Ingeniería de variables

| Tipo de dato | Transformación | Por qué ayuda |
| :--- | :--- | :--- |
| **Numérica sesgada** | `np.log1p(x)` o Yeo-Johnson | Reduce colas extremas para modelos lineales y redes |
| **Escalas distintas** | `StandardScaler` / `RobustScaler` | Obligatorio en Ridge/Lasso, Logística, k-NN, SVM y redes |
| **Categórica baja cardinalidad** | `OneHotEncoder(handle_unknown="ignore")` | Evita inventar orden falso |
| **Categórica alta cardinalidad** | *Target encoding* out-of-fold / frecuencia | Evita matrices gigantes; debe calcularse **dentro de CV** |
| **Fecha y hora** | Hora, día, fin de semana, `sin`/`cos`, **recencia** | Captura periodicidad; el tiempo desde el último evento suele dominar en churn/fraude |
| **Valores faltantes** | Imputación + `add_indicator=True` | Conserva la señal MNAR |
| **Interacciones de dominio** | Razones y diferencias (`deuda / ingreso`) | Aporta señal directa de negocio |

Codificación cíclica: $\sin(2\pi \cdot \text{hora}/24)$ y $\cos(2\pi \cdot \text{hora}/24)$.

---

## 2. Pipelines sin fuga con `scikit-learn`

Encapsula cada paso aprendido dentro de `ColumnTransformer` + `Pipeline`:

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("scaler", StandardScaler()),
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocess = ColumnTransformer([
    ("num", numeric_pipe, num_cols),
    ("cat", categorical_pipe, cat_cols),
])

model = Pipeline([
    ("prep", preprocess),
    ("clf", LogisticRegression(max_iter=1000)),
])
```

Cada fold ajusta imputadores, escaladores y codificadores **exclusivamente sobre su propio `X_train_fold`**.

---

## 3. Ensambles: Bagging y Gradient Boosting

### 3.1 Bagging y Random Forest (reducen varianza)
Entrenan $B$ árboles profundos en paralelo sobre muestras bootstrap, eligiendo un subconjunto aleatorio de columnas por corte (`max_features="sqrt"`) para decorrelacionarlos. Promediar sus salidas baja la varianza sin subir el sesgo.

### 3.2 Gradient Boosting / GBDTs (reducen sesgo)
Construyen árboles pequeños **en secuencia**, cada uno ajustando el gradiente negativo (pseudo-residuos) de la pérdida actual con una tasa de aprendizaje $\eta$:

$$F_m(x) = F_{m-1}(x) + \eta \, h_m(x)$$

Implementaciones principales: **`HistGradientBoostingClassifier`/`Regressor`** (integrado en `scikit-learn`), **XGBoost**, **LightGBM** y **CatBoost**.

---

## 4. Métricas rigurosas de evaluación

### Regresión
- **MAE:** interpretable en unidades reales; robusto a extremos.
- **RMSE:** castiga errores grandes con fuerza.
- **MAPE:** falla cuando $y \approx 0$.
- **$R^2$:** puede ser **negativo** si el modelo predice peor que la media.

### Clasificación (especialmente desbalanceada)
- **Precisión:** $\frac{TP}{TP+FP}$ (*cuando activo la alerta, ¿cuántas veces es real?*).
- **Recall:** $\frac{TP}{TP+FN}$ (*de todos los positivos reales, ¿cuántos detecté?*).
- **$F_1$:** media armónica de precisión y recall.
- **ROC-AUC:** puede verse engañosamente alta con muchos negativos (`TN`).
- **PR-AUC (Average Precision):** **métrica clave en eventos raros**; su línea base aleatoria es la prevalencia (ej. `0.05`), no `0.50`.
- **Log-Loss y Brier Score:** miden la calidad real de las probabilidades.

### Calibración y umbral por costo
Si perder un fraude (`FN`) cuesta `$500` y una falsa alarma (`FP`) cuesta `$10`, el umbral óptimo teórico está muy lejos de `0.5`:

$$t^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{10}{510} \approx \mathbf{0.02}$$

Verifica calibración con `calibration_curve` y corrige si hace falta usando `CalibratedClassifierCV`.

---

## 5. Validación, ajuste y análisis de errores

Prefiere `RandomizedSearchCV` u **Optuna** frente a búsquedas en malla enormes. Pero el mayor retorno casi siempre viene del **análisis manual de errores**: inspecciona los 20 peores falsos positivos y 20 peores falsos negativos para descubrir variables faltantes, ruido de etiquetas o segmentos rotos.

---

## 6. Laboratorio ejecutable

```bash
MPLBACKEND=Agg python src/lab05_classification_ensembles_calibration.py
```

[`src/lab05_classification_ensembles_calibration.py`](../../src/lab05_classification_ensembles_calibration.py) compara `LogisticRegression`, `RandomForest` y `HistGradientBoosting` al `5%` de prevalencia, contrastando ROC vs. PR-AUC, calibración Brier y valor esperado según umbral.

![Ensambles desbalanceados, calibración y umbral](../../outputs/lab05_ensembles_calibration.png)

---

## 7. Ejercicios prácticos

1. Cambia `COST_FN` de `500` a `100` en `lab05` y compara el valor obtenido en `t=0.50` frente al umbral óptimo.
2. Quita `add_indicator=True` del imputador y mide cuánto cae el PR-AUC cuando hay faltantes MNAR.
3. Imprime los 10 errores de mayor confianza de `HistGradientBoostingClassifier` y propón una hipótesis de mejora.
4. Compara *permutation importance* en validación frente a la importancia Gini del árbol.

---

## Lista de verificación

- [ ] Encapsulo todo el preprocesamiento en `ColumnTransformer` + `Pipeline`.
- [ ] Distingo Bagging (varianza) de Boosting (sesgo).
- [ ] Uso PR-AUC en problemas muy desbalanceados y reviso calibración (Brier + curva de fiabilidad).
- [ ] Optimizo el umbral con la matriz de costos en lugar de usar `0.50` por costumbre.
- [ ] Hago análisis manual de errores antes de sobre-ajustar hiperparámetros.

---

[← Módulo 05: Fundamentos de ML](05_ml_foundations_and_supervised_learning.md) | [Portada](../../README.es.md) | [Siguiente: Módulo 07 — Aprendizaje no supervisado →](07_unsupervised_learning_and_dimensionality.md) | [English](../06_ensembles_feature_engineering_and_evaluation.md)
