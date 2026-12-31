[← Módulo 02: Matemáticas para datos y ML](02_math_for_data_and_ml.md) | [Portada](../../README.es.md) | [Siguiente: Módulo 04 — Estadística y pruebas A/B →](04_statistical_thinking_and_experimentation.md) | [English](../03_data_analysis_and_wrangling.md)

# Módulo 03: Análisis de datos, limpieza y EDA

En proyectos reales, el cuello de botella rara vez es el algoritmo: casi siempre son **datos sucios o mal entendidos**. Este módulo cubre cómo convertir tablas caóticas en insumos confiables usando **NumPy**, **Pandas**, **Matplotlib** y **Seaborn**.

---

## 1. NumPy: pensar en vectores

Los ciclos en Python sobre millones de números son lentos por el overhead del intérprete. NumPy almacena datos homogéneos contiguos en memoria y opera en C compilado.

### 1.1 Formas, ejes y *broadcasting*

Revisa siempre `arr.shape`. Un bug frecuente es sumar un vector `(n,)` a una columna `(n, 1)`: el *broadcasting* lo convierte silenciosamente en una matriz `(n, n)`.

```python
import numpy as np

X = np.array([[10.0, 200.0],
              [20.0, 300.0],
              [30.0, 400.0]])  # shape: (3, 2)

col_mean = X.mean(axis=0)      # shape: (2,)
col_std = X.std(axis=0)        # shape: (2,)
X_scaled = (X - col_mean) / col_std
assert X_scaled.shape == X.shape
```

**Regla de broadcasting:** compara dimensiones de **derecha a izquierda**. Dos ejes son compatibles si son iguales o alguno vale `1`.

---

## 2. Pandas: transformación limpia

- **Indexación explícita:** usa `.loc[filtro, cols]` por etiqueta/booleano y `.iloc[pos_fila, pos_col]` por posición. Evita encadenar `df[mask]["col"] = val`.
- **Encadenamiento legible:** facilita revisar paso por paso cada transformación.
- **Verifica cada merge:** comprueba `len(merged)` antes y después y pasa `validate="many_to_one"` cuando esperes unicidad.

```python
import pandas as pd

summary = (
    orders
    .query("status == 'completed' and amount_usd > 0")
    .assign(order_month=lambda d: pd.to_datetime(d["order_ts"]).dt.to_period("M"))
    .groupby(["order_month", "segment"], observed=True)
    .agg(
        revenue=("amount_usd", "sum"),
        orders=("order_id", "nunique"),
        median_order=("amount_usd", "median"),
    )
    .reset_index()
)
```

En distribuciones sesgadas a la derecha (ingresos, montos, tiempos de respuesta), reporta siempre **mediana + IQR** junto a la media.

---

## 3. Auditoría de calidad de datos en 6 puntos

Ejecútala en cada dataset nuevo antes de modelar:

1. **Forma y grano:** ¿qué representa **una fila** (un usuario, una orden, una célula, un usuario-día)?
2. **Tipos y esquema:** fechas como `datetime64`, IDs como texto, números sin `$` ni comas.
3. **Duplicados:** filas exactas y llaves primarias repetidas.
4. **Valores faltantes:** en qué columnas aparecen y *por qué*.
5. **Valores imposibles o centinelas:** edades negativas, fechas futuras, códigos `-999` disfrazados de dato real.
6. **Sanidad de objetivo y segmentos:** balance de clases y saltos bruscos en el tiempo (a menudo bugs de registro).

### 3.1 Taxonomía de datos faltantes: MCAR, MAR y MNAR

| Mecanismo | Significado | Ejemplo | Tratamiento |
| :--- | :--- | :--- | :--- |
| **MCAR** | Falta totalmente al azar | Paquete de sensor perdido aleatoriamente | Eliminar si es raro o imputación simple |
| **MAR** | Depende de *otras variables observadas* | Versiones antiguas de la app no guardaban RAM | Imputación por grupo / iterativa + indicador |
| **MNAR** | Depende del *propio valor faltante* | Personas de ingreso alto dejan el campo vacío | **Añadir columna `was_missing`** — la ausencia es señal |

*Regla:* ajusta imputadores **solo con datos de entrenamiento**, nunca sobre toda la tabla antes de dividir.

### 3.2 Valores atípicos (outliers)

No borres outliers a ciegas: separa **errores de captura** (edad `999`) de **eventos extremos reales** (fraude de `$50,000`).

Detectores robustos (no dependen de media ni desviación estándar):
- **Cerca IQR:** fuera de $[Q_1 - 1.5 \cdot \text{IQR},\; Q_3 + 1.5 \cdot \text{IQR}]$.
- **Z-score modificado (MAD):**
  $$M_i = \frac{0.6745\,(x_i - \operatorname{median}(x))}{\text{MAD}}, \quad \text{alerta si } |M_i| > 3.5$$

---

## 4. Flujo estructurado de EDA en 5 pasos

1. **Univariado:** distribución de cada columna (histogramas, boxplots, escala log si hay sesgo, conteos).
2. **Bivariado:** cada variable frente a la variable objetivo.
3. **Multivariado y temporal:** interacciones, colinealidad y evolución por semana/mes.
4. **Segmentación:** desglosa por subgrupos (región, plan, dispositivo). Los promedios esconden tendencias opuestas.
5. **Generación de hipótesis:** preguntas concretas para probar en el Módulo 04 y features para el Módulo 06.

Reglas visuales básicas: eje `y` en cero para barras, indicar unidades y tamaño de muestra (`n = ...`), paleta legible y títulos que resuman el hallazgo.

---

## 5. Falacias analíticas frecuentes

1. **Paradoja de Simpson:** una tendencia aparece en los datos agregados y **se invierte dentro de cada subgrupo** (normalmente por una variable de confusión que cambia las proporciones).
2. **Sesgo de supervivencia:** analizar solo casos que sobrevivieron o siguen activos.
3. **Sesgo de selección:** generalizar a todos los usuarios a partir de una muestra autoseleccionada.
4. **Deriva de instrumentación:** confundir un cambio de medición o un bug de logging con un cambio real de comportamiento.

---

## 6. Laboratorio ejecutable

```bash
MPLBACKEND=Agg python src/lab02_eda_and_data_cleaning.py
```

[`src/lab02_eda_and_data_cleaning.py`](../../src/lab02_eda_and_data_cleaning.py) simula duplicados, edades imposibles, faltantes MNAR y una paradoja de Simpson viva donde la campaña B gana en el agregado mientras la campaña A gana dentro de **cada segmento**.

![EDA, limpieza y paradoja de Simpson](../../outputs/lab02_eda_cleaning.png)

---

## 7. Ejercicios prácticos

1. Escribe `audit_dataframe(df)` devolviendo dtype, faltantes, `%` faltante, valores únicos, mínimo, mediana, máximo y duplicados.
2. Inserta un valor extremo (`10000`) en 100 muestras normales y compara z-score clásico contra z-score modificado (MAD).
3. Centra cada columna y normaliza cada fila de una matriz `(100, 5)` a norma $L_2 = 1$ sin ciclos `for`.
4. Ejecuta el flujo de 5 pasos sobre un dataset tabular público y documenta 5 hallazgos y 3 riesgos de calidad.

---

## Lista de verificación

- [ ] Entiendo *broadcasting* en NumPy y evito ciclos innecesarios.
- [ ] Uso `.loc`/`.iloc`, encadenamiento y `merge(..., validate=...)` en Pandas.
- [ ] Aplico la auditoría de 6 puntos y distingo MCAR, MAR y MNAR.
- [ ] Uso IQR/MAD para detectar atípicos sin eliminar eventos legítimos por error.
- [ ] Segmento siempre las métricas antes de concluir para no caer en la paradoja de Simpson.

---

[← Módulo 02: Matemáticas para datos y ML](02_math_for_data_and_ml.md) | [Portada](../../README.es.md) | [Siguiente: Módulo 04 — Estadística y pruebas A/B →](04_statistical_thinking_and_experimentation.md) | [English](../03_data_analysis_and_wrangling.md)
