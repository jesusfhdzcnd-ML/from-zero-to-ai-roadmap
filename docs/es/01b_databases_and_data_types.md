[← Módulo 01: Python, SQL y Git](01_python_and_developer_foundations.md) | [Portada](../../README.es.md) | [Siguiente: Módulo 02 — Matemáticas para datos y ML →](02_math_for_data_and_ml.md) | [English](../01b_databases_and_data_types.md)

# Módulo 01B: Bases de datos, arquitecturas de almacenamiento y taxonomía rigurosa de tipos de datos

> **Por qué existe este módulo:** Casi todos los tutoriales arrancan con `pd.read_csv("titanic.csv")` y dan por sentado que los datos viven en hojas limpias. En sistemas reales, los datos residen en **bases de datos con reglas estrictas de consistencia**, llegan en **tipos matemáticos muy distintos** y se corrompen en silencio en cuanto confundes el tipo de almacenamiento con la escala de medición o la modalidad.

---

# Parte I — Ingeniería de bases de datos para analítica y ML

## 1. OLTP vs. OLAP y organización física

La división más importante en sistemas de datos separa las cargas **transaccionales (OLTP)** de las **analíticas (OLAP)**:

| Dimensión | OLTP (Transaccional) | OLAP (Analítico / Warehouse) |
| :--- | :--- | :--- |
| **Carga principal** | Miles o millones de lecturas/escrituras puntuales por segundo | Agregaciones complejas sobre millones o miles de millones de filas |
| **Distribución física** | **Por fila** (todas las columnas de un registro juntas) | **Columnar** (todos los valores de una columna contiguos) |
| **Por qué importa** | Actualizar un usuario toca una sola página de disco | `SELECT AVG(price)` lee *solo* la columna `price` y comprime mucho mejor (RLE, diccionario, delta) |
| **Prioridad** | Transacciones **ACID** y bloqueos finos | Particiones inmutables y ejecución vectorizada |
| **Motores típicos** | PostgreSQL, MySQL, SQL Server | DuckDB, BigQuery, Snowflake, ClickHouse, Redshift |

```mermaid
flowchart LR
    A["BD OLTP de aplicación<br/>(PostgreSQL)<br/>Filas, ACID"] -->|"CDC / ETL"| B["Lakehouse / Warehouse<br/>(Parquet + Iceberg / DuckDB / BigQuery)<br/>Columnar, particionado"]
    B -->|"SQL Point-in-Time<br/>(ASOF Joins)"| C["Tabla de features<br/>(sin fuga futura)"]
    C --> D["Entrenamiento offline<br/>(scikit-learn / PyTorch)"]
    A -->|"Actualizaciones"| E["Feature Store online<br/>(Redis clave-valor, <5ms)"]
    D --> F["API de inferencia"]
    E --> F
```

**Nunca lances consultas pesadas de entrenamiento directamente contra la base OLTP de producción.** Un solo `GROUP BY` sin índice sobre millones de filas puede bloquear operaciones reales.

---

## 2. Teoría relacional, ACID y diseño de esquemas

### 2.1 Restricciones de integridad y garantías ACID

Una base relacional impone **contratos de datos al escribir**, mucho más confiable que esperar a que un script en Python detecte filas rotas después:

- **Primary Key (`PK`):** identifica cada fila de manera única (`NOT NULL` + `UNIQUE`).
- **Foreign Key (`FK`):** asegura integridad referencial (sin órdenes huérfanas apuntando a un usuario inexistente).
- **Restricciones de dominio:** `NOT NULL`, `UNIQUE`, `CHECK (amount_cents >= 0)`.

**ACID** resume lo que garantiza una transacción:
1. **Atomicidad:** todo ocurre junto o *todo* se revierte.
2. **Consistencia:** cada estado confirmado cumple todas las restricciones del esquema.
3. **Aislamiento (*Isolation*):** transacciones concurrentes se ejecutan según un nivel explícito (`READ COMMITTED`, `REPEATABLE READ`, `SERIALIZABLE`) sin pisarse en silencio.
4. **Durabilidad:** una vez confirmada, la escritura sobrevive a fallos de energía mediante *write-ahead logging* (WAL).

### 2.2 Normalización (3NF) frente a modelado dimensional (Star Schema)

- **Normalización (OLTP — elimina redundancia y anomalías de actualización):**
  - **1NF:** valores atómicos (nada de listas separadas por comas en una celda) y llave primaria única.
  - **2NF:** 1NF y cada atributo no llave depende de la llave compuesta *completa*.
  - **3NF:** 2NF y sin dependencias transitivas (la tabla `orders` referencia `product_id`; los datos de catálogo viven en `products`).
- **Star Schema / Modelado dimensional (OLAP — lecturas rápidas):**
  - **Tabla de hechos (`fact_orders`):** eventos inmutables, llaves foráneas y métricas aditivas (`amount_cents`, `qty`).
  - **Tablas de dimensiones (`dim_users`, `dim_products`, `dim_date`):** atributos descriptivos para filtrar y agrupar.
  - Para atributos que cambian con el tiempo, usa **SCD Tipo 2** (`valid_from`, `valid_to`, `is_current`) para reconstruir exactamente qué plan tenía un cliente en el pasado.

### 2.3 Lógica trivaluada (`TRUE`, `FALSE`, `UNKNOWN`) — errores silenciosos

SQL no usa lógica booleana clásica de dos valores. `NULL` significa *"ausente o desconocido"*, así que comparar contra `NULL` produce **`UNKNOWN`**:

| Expresión | Resultado | Solución segura |
| :--- | :--- | :--- |
| `NULL = NULL` | `UNKNOWN` (falso en `WHERE`) | Usa siempre `IS NULL` / `IS NOT NULL` |
| `5 NOT IN (1, 2, NULL)` | `UNKNOWN` → **devuelve 0 filas** | Prefiere **`NOT EXISTS (...)`** frente a `NOT IN (subquery)` |
| `COUNT(*)` vs. `COUNT(col)` | Total de filas vs. filas no `NULL` | No asumas que `COUNT(col)` equivale al tamaño de la tabla |
| `AVG(col)` | Ignora `NULL` en silencio | Verifica si `NULL` significa `0` (`COALESCE(col, 0)`) o dato faltante |

### 2.4 La trampa del *fan-out* en joins

Si `user_id = 1` tiene **3 órdenes** de `$100` (`$300` reales) y **4 tickets de soporte**:

```sql
-- INCORRECTO: producto cartesiano 3 x 4 = 12 filas para el mismo usuario
SELECT SUM(o.amount_usd)
FROM users u
LEFT JOIN orders o ON u.user_id = o.user_id
LEFT JOIN support_tickets t ON u.user_id = t.user_id;
-- Reporta $1,200 en vez de $300
```

**Regla:** agrega cada tabla hija al grano deseado (`user_id`) dentro de su propio CTE **antes** de hacer el join 1:1 con `users`. *(Comprobado numéricamente en [`src/lab08_databases_data_types_and_pit_joins.py`](../../src/lab08_databases_data_types_and_pit_joins.py).)*

### 2.5 Índices, particiones y planes de ejecución

- **B-Tree (por defecto):** árbol balanceado; búsquedas $O(\log n)$ para `=`, `<`, `>`, `BETWEEN`, `ORDER BY`.
  - **Regla del prefijo izquierdo:** un índice compuesto `(user_id, created_at)` acelera filtros por `user_id` o `(user_id, created_at)`, pero **no** por `created_at` solo.
- **Hash:** solo igualdad (`=`).
- **GIN / GiST (PostgreSQL):** JSONB, texto completo, arreglos y geometrías PostGIS.
- **Particionamiento (OLAP):** separa archivos físicamente por fecha o región para podar lecturas innecesarias.
- **Usa `EXPLAIN ANALYZE`:** detecta *Seq Scans* inesperados en tablas grandes o volcados a disco durante ordenamientos.

---

## 3. Paradigmas más allá de SQL (NoSQL y motores especializados)

| Paradigma | Motores representativos | Modelo nativo | Uso fuerte en datos / ML | Compromiso principal |
| :--- | :--- | :--- | :--- | :--- |
| **Relacional (OLTP)** | PostgreSQL, MySQL | Tablas normalizadas + ACID | Estado central, etiquetas, metadatos | Escalamiento vertical de escritura |
| **Columnar OLAP** | DuckDB, BigQuery, Snowflake, ClickHouse | Tablas columnares comprimidas | Features, cohortes, analítica masiva | Lento para actualizaciones fila a fila |
| **Documental** | MongoDB, Firestore | Documentos JSON/BSON anidados | Catálogos flexibles, eventos semi-estructurados | Joins e integridad entre documentos más costosos |
| **Clave-valor** | Redis, DynamoDB | Mapa hash (`key -> blob`) | **Features online (`<5 ms`)**, caché | Sin consultas analíticas ad hoc |
| **Columna ancha** | Cassandra, Bigtable | Llave de partición + clustering | Ingesta masiva (IoT, telemetría) | El esquema debe seguir consultas fijas |
| **Series de tiempo** | TimescaleDB, InfluxDB | Hipertablas por tiempo + etiquetas | Sensores, métricas de servidores, mercado | Pensado para append y ventanas |
| **Grafos** | Neo4j, Amazon Neptune | Nodos + aristas dirigidas con propiedades | Anillos de fraude, grafos de conocimiento/células | Ideal solo para saltos múltiples |
| **Vectorial** | pgvector, Qdrant, Milvus, FAISS | Vectores $\mathbb{R}^d$ + índices ANN (HNSW/IVF) | Búsqueda semántica, **RAG**, similitud | Compromiso entre recall, latencia y RAM |

---

## 4. Formatos de archivo y joins temporales (`ASOF`)

### 4.1 Formatos analíticos principales

| Formato | Esquema tipado | Layout | Compresión y poda | Cuándo usarlo |
| :--- | :--- | :--- | :--- | :--- |
| **CSV** | **No** (todo es texto) | Filas | Pobre y lento de parsear | Solo exportaciones pequeñas |
| **JSON / JSONL** | Débil | Filas | Pobre; repite nombres de llaves | APIs y logs anidados |
| **Apache Parquet** | **Sí** (esquema Arrow estricto) | **Columnar** | Excelente (Snappy/Zstd + min/max) | **Estándar para ML tabular** |
| **Delta Lake / Iceberg** | **Sí** + ACID | Columnar + log transaccional | Excelente + **time-travel** | Datasets reproducibles a escala |
| **HDF5 / Zarr** | **Sí** (arrays N-D tipados) | Bloques N-D | Excelente; lectura paralela (Zarr) | Microscopía (Cellpose/OME-Zarr), tensores |

### 4.2 Joins Point-in-Time (`ASOF`) — evitar fuga temporal desde SQL

Cuando una fila pregunta *"en el día $t_{\text{as\_of}}$, ¿este usuario cancelará en los próximos 30 días?"*, **ninguna variable puede consultar hechos ocurridos en $t \ge t_{\text{as\_of}}$**:

```sql
SELECT
    c.user_id,
    c.as_of_day,
    c.churned,
    COALESCE(SUM(t.amount_usd), 0.0) AS prior_spend_30d,
    COUNT(t.tx_id)                   AS prior_tx_count_30d
FROM checkpoints c
LEFT JOIN transactions t
    ON  t.user_id = c.user_id
    AND t.tx_day  <  c.as_of_day          -- Estrictamente en el pasado
    AND t.tx_day  >= c.as_of_day - 30     -- Ventana histórica fija
GROUP BY c.user_id, c.as_of_day, c.churned;
```

En DuckDB o Pandas (`pd.merge_asof(..., direction="backward", allow_exact_matches=False)`), el join `ASOF` realiza esta búsqueda en $O(n \log m)$.

---

# Parte II — Taxonomía rigurosa de tipos de datos en ML e IA

Conviene analizar cada columna desde **tres lentes ortogonales**:
1. **Escala estadística de medición y dominio matemático** (¿qué operaciones son válidas?).
2. **Modalidad** (¿qué estructura física tiene el dato y qué familia de modelos encaja?).
3. **Dtype computacional de almacenamiento** (¿cómo viven los bytes sin perder precisión?).

---

## 5. Lente 1 — Escalas estadísticas y dominios especiales

| Tipo / Dominio | Espacio matemático | Operaciones válidas | Errores peligrosos | Codificación adecuada |
| :--- | :--- | :--- | :--- | :--- |
| **Nominal** | Conjunto finito sin orden $\mathcal{C}$ | `=`, `≠`, moda, $\chi^2$ | Tratar IDs arbitrarios como orden numérico | One-Hot, frecuencia, *target encoding* out-of-fold, embeddings |
| **Ordinal** | Conjunto ordenado $c_1 \prec \dots \prec c_K$ | `=`, `<`, mediana, Spearman $\rho$ | Asumir espaciado igual entre categorías | Ordinal (árboles/monotónico) o One-Hot (lineales) |
| **Intervalo** | Recta afín (cero arbitrario: °C, fechas) | `+`, `-`, media, std | Cocientes (`20°C` **no** es el doble de `10°C`) | Estandarización, diferencias |
| **Razón** | $\mathbb{R}_{\ge 0}$ con cero absoluto (K, precio, área $\mu\text{m}^2$) | `+`, `-`, `×`, `÷`, media geométrica | Ignorar colas pesadas a la derecha | `np.log1p(x)` / Yeo-Johnson + escalado |
| **Conteo** | $\mathbb{Z}_{\ge 0} = \{0,1,2,\dots\}$ (órdenes, lecturas RNA) | Sumas, tasas (con exposición), Poisson/NB | Usar OLS homocedástico si varianza crece con la media | GLM Poisson / Binomial Negativa, `log1p` |
| **Composicional (Simplex)** | $\Delta^{D-1} = \{x \in \mathbb{R}_{>0}^D : \sum_j x_j = 1\}$ | Razones y **log-razones (CLR/ILR)** | Correlación de Pearson cruda (la suma fija induce **correlación negativa espuria**) | **CLR** (cuidando ceros con pseudoconteo) |
| **Cíclico / Circular** | Círculo $S^1 = [0, 2\pi)$ (hora `0–23`, ángulo $\theta$) | Distancia modular | Tratar `hora=23` y `hora=0` como extremos opuestos | $(\sin(2\pi x/T),\; \cos(2\pi x/T))$ |
| **Censurado / Supervivencia** | $(T_i, \delta_i)$, $\delta_i \in \{0,1\}$ | Kaplan-Meier, Log-rank, Cox PH | Tirar registros censurados ($\delta_i=0$) | Modelos de supervivencia (Cox, Weibull AFT, RSF) |

### Nota rigurosa sobre CLR en datos composicionales

La transformación **Centered Log-Ratio (CLR)** de Aitchison proyecta puntos del simplex $\Delta^{D-1}$ al espacio euclidiano:

$$\operatorname{clr}(x)_j = \ln\!\left(\frac{x_j}{g(x)}\right), \qquad g(x) = \left(\prod_{k=1}^D x_k\right)^{1/D}$$

*Detalle importante:* CLR **preserva distancias de Aitchison exactas** para PCA, clustering y modelos lineales, pero como $\sum_j \operatorname{clr}(x)_j = 0$, la correlación de Pearson entre dos coordenadas CLR sigue acoplada algebraicamente (para $D=3$ componentes simétricos independientes, $\rho(\operatorname{clr}_1, \operatorname{clr}_2) = -0.5$). Para evaluar co-ocurrencia en datos composicionales se usa **varianza de log-razones / proporcionalidad**, no Pearson sobre proporciones ni sobre CLR.

---

## 6. Lente 2 — Modalidades de datos

| Modalidad | Representación nativa | Riesgos estructurales | Familia inicial recomendada |
| :--- | :--- | :--- | :--- |
| **Tabular (estructurado)** | Matriz $X \in \mathbb{R}^{n \times d}$ | Fuga, faltantes MNAR, calibración | **GBDTs** (LightGBM, XGBoost, HistGBDT), lineales |
| **Semi-estructurado** | JSON, XML, logs anidados | Deriva de esquema, llaves raras | Aplanar con SQL/DuckDB → ML tabular |
| **Series de tiempo / Panel** | Secuencias $\{(t, x_t)\}$ por entidad | No estacionariedad, autocorrelación, fuga futura | Naive estacional → GBDT con lags y `TimeSeriesSplit` |
| **Texto / NLP** | Secuencias variables de tokens | Ambigüedad, contaminación en evals | **TF-IDF + Logística** → Transformers / Embeddings |
| **Imágenes y arrays N-D** | Tensores `(C, H, W)` o `(Z, C, Y, X)` | Deriva de exposición, fuga por lámina, voxels anisotrópicos | CNNs/ViTs, Cellpose + `regionprops` + GBDT ([caso Cellpose](10_case_study_cellpose_cell_modeling.md)) |
| **Audio y señales 1D** | Ondas $x[t]$ a frecuencia $f_s$ | Aliasing (Nyquist $f_{\max} < f_s/2$), ruido | Espectrogramas Log-Mel + CNN / Conformer |
| **Grafos y redes** | $G=(V,E,X_V,X_E)$ | Fuga entre nodos conectados, *oversmoothing* | Features de grafo + GBDT → GNNs |
| **Geoespacial** | `(lat, lon)` + geometrías + **CRS** | Proyección incorrecta, **autocorrelación espacial** | Distancias Haversine/proyectadas, **Spatial Block CV** |

---

## 7. Lente 3 — Dtypes de almacenamiento y trampas numéricas

1. **Dinero:** nunca uses `FLOAT`/`DOUBLE` binario (`0.1 + 0.2 != 0.3` en IEEE-754). Usa **`DECIMAL(18, 4)`** o **enteros en centavos (`BIGINT`)**.
2. **Precisión flotante:** `float64` (álgebra numérica y diferencias finitas), `float32` (estándar en PyTorch), `bfloat16` / `fp16` (GPU/LLMs; `fp16` requiere escalado de pérdida).
3. **Desbordamiento entero (`uint`):** `uint8(10) - uint8(20)` da **`246`** por *wraparound*. En máscaras `uint16` el máximo es `65,535` (ojo en microscopía de lámina completa).
4. **Timestamps:** guarda siempre en **UTC (`TIMESTAMPTZ` / ISO-8601 `...Z`)** para evitar ambigüedades por horario de verano.
5. **Identificadores como texto:** `user_id`, códigos postales, SKUs y códigos de barras van como `TEXT`/`STRING` para no perder ceros a la izquierda ni dígitos bajos en `float64`.
6. **Centinelas de faltantes:** en Pandas, `np.nan` fuerza columnas enteras a `float64` (usa `Int64` nullable cuando aplique). Evita placeholders no documentados como `-999`.

---

## 8. Laboratorio 08 ejecutable (SQLite, joins temporales y tipos especiales)

```bash
# macOS / Linux
MPLBACKEND=Agg python src/lab08_databases_data_types_and_pit_joins.py

# Windows (PowerShell)
$env:MPLBACKEND="Agg"; python src/lab08_databases_data_types_and_pit_joins.py
```

[`src/lab08_databases_data_types_and_pit_joins.py`](../../src/lab08_databases_data_types_and_pit_joins.py) verifica con aserciones:
1. Trampa *fan-out* en `sqlite3` (`true=$1,600`, `naive=$6,900`, `cte=$1,600`) y lógica `NULL` (`NOT IN=0` vs. `NOT EXISTS=2`).
2. Fuga temporal SQL (`leaky_auc=0.987`) frente a join estricto Point-in-Time (`pit_auc=0.797`).
3. Codificación cíclica de hora (`0..23` crudo `R²=0.03` vs. `sin/cos R²=0.96`).
4. Correlación negativa espuria al cerrar tres conteos independientes al simplex (`r=0.09` → `r=-0.50`).

![Integridad SQL, joins Point-in-Time y tipos de datos](../../outputs/lab08_databases_pit_joins.png)

---

## 9. Ejercicios prácticos

1. **Star Schema:** diseña un esquema 3NF y un Star Schema (`fact_` + `dim_` con SCD Tipo 2 para suscripciones) para una app de música.
2. **Prueba de `EXPLAIN QUERY PLAN`:** en `sqlite3` o DuckDB crea 200,000 filas en `events(user_id, event_ts, amount)` y comprueba la regla del prefijo izquierdo con un índice compuesto `(user_id, event_ts)`.
3. **Parquet vs. CSV:** guarda un DataFrame de 200,000 filas en ambos formatos y compara tamaño, tiempo de lectura y preservación de tipos.
4. **Proporcionalidad composicional:** sobre la matriz de `lab08`, calcula la varianza de la log-razón $\operatorname{var}(\ln(x_1/x_2))$ y compárala con la correlación de Pearson sobre proporciones.
5. **Auditoría por tres lentes:** clasifica cada columna de un dataset público por escala matemática, modalidad y dtype de almacenamiento, anotando al menos dos riesgos reales.

---

## Lista de verificación

- [ ] Distingo OLTP vs. OLAP, fila vs. columnar, ACID, 3NF y Star Schema (con SCD2).
- [ ] Entiendo la lógica trivaluada (`UNKNOWN`), prefiero `NOT EXISTS` sobre `NOT IN` y evito *fan-out* con CTEs.
- [ ] Puedo escribir un join Point-in-Time (`tx_day < as_of_day`) sin fuga temporal.
- [ ] Sé cuándo usar bases relacionales, OLAP, documento, clave-valor, series de tiempo, grafos y vectoriales, y por qué Parquet/Zarr superan a CSV.
- [ ] Clasifico variables por las 3 lentes: escala/dominio (incluyendo composicional, cíclico y censurado), modalidad y precisión del dtype.

---

[← Módulo 01: Python, SQL y Git](01_python_and_developer_foundations.md) | [Portada](../../README.es.md) | [Siguiente: Módulo 02 — Matemáticas para datos y ML →](02_math_for_data_and_ml.md) | [English](../01b_databases_and_data_types.md)
