[← Empieza aquí](00_why_data_and_ml_first.md) | [Portada](../../README.es.md) | [Siguiente: Módulo 01B — Bases de datos y tipos de datos →](01b_databases_and_data_types.md) | [English](../01_python_and_developer_foundations.md)

# Módulo 01: Fundamentos de Python, SQL e ingeniería de software

Antes de analizar una tabla o ajustar un modelo, necesitas soltura con tres herramientas de uso diario:

1. **Python**, el lenguaje común de ciencia de datos, ML e IA.
2. **SQL**, el medio real para extraer información en empresas y laboratorios (los datos rara vez llegan en un CSV limpio).
3. **Git e higiene de código**, para versionar, reproducir y compartir tu trabajo sin perder cambios.

---

## 1. Python esencial para datos y ML

No hace falta memorizar toda la librería estándar, pero sí dominar con fluidez estas piezas.

### 1.1 Estructuras de datos principales

| Tipo | Ordenado | Mutable | Uso típico en datos / ML |
| :--- | :--- | :--- | :--- |
| `list` | Sí | Sí | Secuencias de registros, historial de métricas, nombres de columnas |
| `tuple` | Sí | No | Dimensiones fijas `(n_filas, n_cols)`, retornos múltiples |
| `dict` | Sí (3.7+) | Sí | Configuraciones de hiperparámetros, mapeos de etiquetas, JSON |
| `set` | No | Sí | Deduplicar identificadores y detectar traslape entre train y test |

**Ejemplo — verificar fuga de IDs con conjuntos:**

```python
train_ids = {"u1", "u2", "u3"}
test_ids = {"u3", "u4", "u5"}
overlap = train_ids & test_ids
assert not overlap, f"Fuga de datos detectada. IDs repetidos: {overlap}"
```

### 1.2 Comprensiones, funciones y type hints

Escribe funciones pequeñas, puras y con anotaciones de tipo. Evita scripts largos de arriba a abajo llenos de variables globales.

```python
from __future__ import annotations


def standardize_column(values: list[float]) -> list[float]:
    """Devuelve valores estandarizados por z-score (media 0, desviación poblacional 1)."""
    if not values:
        raise ValueError("La lista de entrada no puede estar vacía.")
    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / len(values)
    std = variance ** 0.5
    if std == 0.0:
        raise ValueError("No se puede estandarizar una columna constante (std == 0).")
    return [(x - mean) / std for x in values]


def filter_outliers(values: list[float], max_abs_z: float = 3.0) -> list[float]:
    """Conserva valores cuyo z-score absoluto no supera max_abs_z."""
    z_scores = standardize_column(values)
    return [x for x, z in zip(values, z_scores) if abs(z) <= max_abs_z]
```

### 1.3 Dataclasses y programación orientada a objetos ligera

Casi todas las librerías de ML (`scikit-learn`, `PyTorch`, `transformers`) exponen objetos con métodos como `.fit()`, `.transform()` y `.predict()`. Usar `@dataclass` ordena configuraciones y detecta errores temprano:

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class SplitConfig:
    test_size: float = 0.2
    random_state: int = 42
    target_col: str = "churn"

    def __post_init__(self) -> None:
        if not 0.0 < self.test_size < 1.0:
            raise ValueError("test_size debe estar estrictamente entre 0 y 1.")
```

### 1.4 Depuración y hábitos defensivos

- **Lee los tracebacks de abajo hacia arriba:** la última línea indica *qué* falló; el marco más cercano dentro de tu código indica *dónde*.
- **Usa `assert` para invariantes de datos:** comprueba dimensiones (`X.shape[0] == len(y)`), ausencia de `NaN` inesperados y rangos válidos al cargar datos.
- **Usa `pathlib.Path` en lugar de concatenar cadenas:** funciona igual en Windows, macOS y Linux.
- **Usa `logging` en lugar de llenar el código de `print`** cuando el script deja de ser una prueba rápida.

```python
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
```

### 1.5 Errores frecuentes de Python en ML

1. **Mutar listas o diccionarios de entrada** dentro de una función auxiliar (haz copia cuando corresponda).
2. **Argumentos mutables por defecto:** nunca escribas `def add_item(x, items=[]):`; usa `items: list | None = None`.
3. **Comparar floats con `==`:** evita `a == 0.3`; usa `math.isclose(a, 0.3, rel_tol=1e-9)` o `np.allclose(...)`.
4. **Truncamiento silencioso de `zip()`:** `zip(a, b)` se detiene en la lista más corta. Desde Python 3.10 pasa `strict=True` cuando deban coincidir las longitudes.

---

## 2. SQL para analistas de datos e ingenieros de ML

En la mayoría de los proyectos tabulares reales, el primer paso es una consulta SQL sobre un almacén de datos (PostgreSQL, BigQuery, Snowflake, DuckDB).

### 2.1 Orden lógico de ejecución (no es el orden escrito)

SQL se lee de arriba abajo, pero el motor ejecuta las cláusulas así:

1. `FROM` / `JOIN` — arma el conjunto candidato de filas
2. `WHERE` — filtra filas individuales *antes* de agrupar
3. `GROUP BY` — colapsa filas por grupo
4. `HAVING` — filtra grupos *después* de agregar
5. `SELECT` — calcula columnas y alias de salida
6. Funciones `WINDOW` — calcula métricas sobre particiones relacionadas
7. `DISTINCT` — elimina duplicados
8. `ORDER BY` / `LIMIT` — ordena y recorta el resultado final

> Por eso no puedes usar un alias creado en `SELECT` dentro de `WHERE`: `WHERE` se evalúa antes.

### 2.2 Joins sin duplicación accidental

Revisa siempre la **cardinalidad del join** (1:1, 1:N, N:M). Cruzar dos tablas sin verificar unicidad puede duplicar filas en silencio y distorsionar totales o etiquetas de entrenamiento.

| Tipo de join | Qué devuelve | Caso clásico |
| :--- | :--- | :--- |
| `INNER JOIN` | Solo llaves que coinciden | Transacciones de cuentas activas válidas |
| `LEFT JOIN` | Todas las filas izquierdas + coincidencias (`NULL` si falta) | Todos los usuarios y sus compras opcionales |
| `FULL OUTER JOIN` | Todas las filas de ambos lados | Conciliar dos fuentes para detectar llaves faltantes |
| `ANTI-JOIN` (`LEFT JOIN ... WHERE r.id IS NULL`) | Filas izquierdas *sin* coincidencia | Clientes que nunca han abierto un ticket |

### 2.3 CTEs (`WITH`) para consultas legibles

Las *Common Table Expressions* dividen subconsultas complicadas en pasos claros y fáciles de probar:

```sql
WITH active_users AS (
    SELECT
        user_id,
        signup_date,
        country
    FROM users
    WHERE signup_date >= DATE '2026-01-01'
      AND is_test_account = FALSE
),
user_revenue AS (
    SELECT
        user_id,
        COUNT(*) AS num_orders,
        SUM(amount_usd) AS total_spend_usd,
        MAX(order_ts) AS last_order_ts
    FROM orders
    WHERE status = 'completed'
    GROUP BY user_id
)
SELECT
    u.user_id,
    u.country,
    COALESCE(r.num_orders, 0) AS num_orders,
    COALESCE(r.total_spend_usd, 0.0) AS total_spend_usd,
    r.last_order_ts
FROM active_users u
LEFT JOIN user_revenue r
    ON u.user_id = r.user_id;
```

### 2.4 Funciones de ventana (features temporales sin fuga)

A diferencia de `GROUP BY`, las funciones de ventana conservan cada fila mientras miran otras filas de su partición. Son esenciales para construir **variables históricas sin leakage**:

```sql
SELECT
    user_id,
    order_ts,
    amount_usd,
    -- Número secuencial de compra por usuario
    ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY order_ts) AS order_seq_num,
    -- Compra anterior (estrictamente en el pasado)
    LAG(amount_usd, 1) OVER (PARTITION BY user_id ORDER BY order_ts) AS prev_order_usd,
    -- Gasto acumulado hasta (y excluyendo) la compra actual
    SUM(amount_usd) OVER (
        PARTITION BY user_id
        ORDER BY order_ts
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) AS prior_lifetime_spend_usd
FROM orders
WHERE status = 'completed';
```

La cláusula `ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING` garantiza que la variable en el instante $t$ **nunca ve la orden actual ni ninguna orden futura**.

---

## 3. Flujo de trabajo con Git y GitHub

El control de versiones protege tu progreso y permite que otras personas entiendan cómo resolviste cada problema.

### Comandos diarios básicos

```bash
# Iniciar repositorio y ver estado
git init -b main
git status

# Guardar un snapshot limpio
git add path/to/file.py
git commit -m "Add missing-value audit helper and unit assertions"

# Trabajar en una rama de cambio
git checkout -b feat/baseline-model
git push -u origin feat/baseline-model

# Revisar historial
git log --oneline --graph --decorate -n 10
```

### Higiene mínima de repositorio

- Nunca subas `.venv/`, `__pycache__/`, llaves de API, archivos `.env` ni datasets crudos de varios GB.
- Añade `.gitignore` desde el primer commit.
- Fija versiones en `requirements.txt` o `pyproject.toml`.
- Haz commits pequeños con mensajes claros en imperativo (*"Fix date parsing bug"*, no *"final_v3_ahora_si"*).
- Incluye un `README.md` que diga **qué resuelve**, **cómo correrlo** y **qué resultados obtuviste**.

---

## 4. Ejercicios prácticos

1. **Utilidades estadísticas en Python:** sin importar `numpy` ni `statistics`, escribe `mean`, `median`, `sample_variance`, `percentile(values, p)` e `iqr(values)` con *type hints* y validación (`ValueError` para listas vacías).
2. **CLI de resumen de CSV:** crea `csv_summary.py` con `csv` y `argparse` que reciba una ruta y muestre número de filas, nombres de columnas, faltantes por columna y valores únicos por columna.
3. **Tabla de features en SQL (DuckDB o SQLite):** crea las tablas `users` y `orders` en memoria con `sqlite3` (o `duckdb`) y calcula por cliente: gasto completado total (incluyendo `$0` para no compradores), días desde la compra anterior con `LAG()` y top 2 clientes por país usando `DENSE_RANK()`.
4. **Auditoría anti-fuga:** escribe `assert_no_temporal_leakage(train_dates, test_dates)` que lance `AssertionError` si `max(train_dates) >= min(test_dates)`.
5. **Primer repositorio limpio:** inicializa un repo con `.gitignore`, `requirements.txt`, `README.md` y tus ejercicios, súbelo en una rama y haz *merge* vía Pull Request a `main`.

---

## Lista de verificación

- [ ] Distingo con claridad cuándo usar `list`, `tuple`, `dict` y `set`.
- [ ] Escribo funciones limpias y tipadas en Python y puedo leer tracebacks sin adivinar.
- [ ] Entiendo el orden lógico de SQL y domino CTEs, `LEFT JOIN`, anti-joins y funciones de ventana (`ROW_NUMBER`, `LAG`, marcos móviles).
- [ ] Puedo explicar por qué `UNBOUNDED PRECEDING AND 1 PRECEDING` evita fuga temporal en SQL.
- [ ] Manejo ramas, commits, `.gitignore` y Pull Requests en Git con soltura.

---

[← Empieza aquí](00_why_data_and_ml_first.md) | [Portada](../../README.es.md) | [Siguiente: Módulo 01B — Bases de datos y tipos de datos →](01b_databases_and_data_types.md) | [English](../01_python_and_developer_foundations.md)
