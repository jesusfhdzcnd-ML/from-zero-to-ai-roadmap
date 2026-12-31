[← Módulo 06: Ensambles y evaluación](06_ensembles_feature_engineering_and_evaluation.md) | [Portada](../../README.es.md) | [Siguiente: Módulo 08 — Puente a Deep Learning e IA moderna →](08_bridge_to_deep_learning_and_modern_ai.md) | [English](../07_unsupervised_learning_and_dimensionality.md)

# Módulo 07: Aprendizaje no supervisado, reducción de dimensionalidad y anomalías

No todo problema llega con etiquetas $y$. Muchas veces necesitas **descubrir estructura, comprimir variables, explorar agrupamientos o detectar eventos raros**.

---

## 1. La maldición de la dimensionalidad

En alta dimensión, el volumen crece exponencialmente y las distancias se concentran: el cociente entre la distancia al vecino más lejano y al más cercano tiende a `1`. Por eso métodos basados en distancia (k-NN, K-Means) se vuelven frágiles sin reducir dimensiones o sin una estructura de variedad clara.

---

## 2. Reducción de dimensionalidad

### 2.1 PCA (lineal y exacto)
1. **Estandariza siempre las variables primero.**
2. Calcula la SVD de $X$ centrada y conserva las primeras $k$ componentes principales.
3. Revisa la **varianza explicada acumulada** (*scree plot*) para elegir $k$.

### 2.2 t-SNE y UMAP (visualización no lineal)

| Método | Uso ideal | Advertencia |
| :--- | :--- | :--- |
| **PCA** | Compresión rápida, denoising, modelos lineales | Solo captura relaciones lineales |
| **t-SNE** | Visualización 2D de vecindarios locales | **No interpretes distancias globales ni tamaños de grupo** |
| **UMAP** | Más rápido que t-SNE; conserva algo más de estructura global | Sigue siendo no lineal; sensible a `n_neighbors` y `min_dist` |

No uses una gráfica bonita de t-SNE/UMAP como única prueba de que existen clusters reales: valida cuantitativamente (silhouette, estabilidad entre semillas y utilidad de negocio).

---

## 3. Clustering

| Algoritmo | Geometría que asume | ¿Pide $k$? | Maneja ruido | Caso típico |
| :--- | :--- | :--- | :--- | :--- |
| **K-Means** | Esferas de tamaño similar | Sí | No | Segmentación rápida a escala |
| **Jerárquico** | Depende del enlace (`ward`, `complete`, etc.) | Corte de dendrograma | Parcial | Taxonomías en muestras pequeñas/medianas |
| **DBSCAN / HDBSCAN** | Regiones densas de forma arbitraria | **No** (`eps`, `min_samples`) | **Sí** (etiqueta `-1`) | Datos espaciales, formas curvas |
| **GMM** | Elipses gaussianas | Sí | Probabilidades suaves | Grupos traslapados |

Métricas: curva de codo (*inertia*), **Silhouette Score** $\in [-1, 1]$ y, cuando existen etiquetas de prueba, **Adjusted Rand Index (ARI)**.

---

## 4. Detección de anomalías

- **Isolation Forest:** aísla puntos con cortes aleatorios; las anomalías requieren **muchos menos cortes** para quedar solas. Excelente punto de partida tabular.
- **Local Outlier Factor (LOF):** compara la densidad local de un punto frente a la de sus vecinos.
- **One-Class SVM:** aprende una frontera alrededor de la región normal (sensible a escalado y kernel).

Aun en problemas no supervisados, conviene etiquetar una muestra pequeña (50–100 anomalías confirmadas) para medir *Precision@K*.

---

## 5. Laboratorio ejecutable

```bash
MPLBACKEND=Agg python src/lab06_unsupervised_and_mlp_from_scratch.py
```

[`src/lab06_unsupervised_and_mlp_from_scratch.py`](../../src/lab06_unsupervised_and_mlp_from_scratch.py) muestra el *scree plot* de PCA, la comparación DBSCAN (`ARI = 1.00`) vs. K-Means (`ARI = 0.49`) en dos lunas y una red neuronal de dos capas entrenada desde cero en NumPy (Módulo 08).

![PCA, K-Means vs DBSCAN y MLP desde cero](../../outputs/lab06_unsupervised_and_mlp.png)

---

## 6. Ejercicios prácticos

1. Corre PCA con y sin `StandardScaler()` cuando una variable de ruido está multiplicada por `1,000`.
2. Barre `eps` entre `0.05` y `0.50` en DBSCAN dentro de `lab06`.
3. Inyecta `2%` de anomalías en 1,000 filas y mide cuántas atrapa `IsolationForest` en el top 50.

---

## Lista de verificación

- [ ] Entiendo la maldición de la dimensionalidad y la concentración de distancias.
- [ ] Escalo antes de aplicar PCA y evito sobreinterpretar distancias globales en t-SNE/UMAP.
- [ ] Sé cuándo K-Means falla frente a DBSCAN o GMM.
- [ ] Explico cómo funciona Isolation Forest y por qué ayuda tener un conjunto pequeño de evaluación.

---

[← Módulo 06: Ensambles y evaluación](06_ensembles_feature_engineering_and_evaluation.md) | [Portada](../../README.es.md) | [Siguiente: Módulo 08 — Puente a Deep Learning e IA moderna →](08_bridge_to_deep_learning_and_modern_ai.md) | [English](../07_unsupervised_learning_and_dimensionality.md)
