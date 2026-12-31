[← Módulo 08: Puente a Deep Learning e IA moderna](08_bridge_to_deep_learning_and_modern_ai.md) | [Portada](../../README.es.md) | [Siguiente: Caso de estudio — Cellpose →](10_case_study_cellpose_cell_modeling.md) | [English](../09_mlops_projects_and_career_roadmap.md)

# Módulo 09: ML en producción, proyectos Capstone y ruta profesional

Un notebook demuestra que sabes aprender; un **proyecto limpio, reproducible, evaluado honestamente y desplegado** demuestra que se puede confiar en tu trabajo con datos reales.

---

## 1. Del notebook a producción (7 hábitos básicos)

No necesitas Kubernetes para empezar con criterio de ingeniería:

1. **Reproducibilidad:** semillas fijas, versiones fijadas (`requirements.txt` / `uv.lock`) y preprocesamiento serializado dentro del `Pipeline`.
2. **Código modular:** mueve funciones clave fuera del notebook hacia `src/` con pruebas unitarias (`pytest`).
3. **Seguimiento de experimentos:** registra versión de datos, hiperparámetros, métricas CV y artefactos (CSV/JSON al inicio; luego **MLflow** o **Weights & Biases**).
4. **Verificación en CI:** un flujo corto de GitHub Actions (como [`.github/workflows/verify.yml`](../../.github/workflows/verify.yml)) que corra pruebas en cada push.
5. **Servicio del modelo:** envuelve el artefacto (`joblib` o `torch.save`) en **FastAPI** con validación **Pydantic**, devolviendo predicción y probabilidad calibrada.
6. **Contenedores (Docker básico):** empaqueta dependencias exactas para correr igual en cualquier máquina.
7. **Monitoreo tras el despliegue:** vigila salud del sistema (latencia/errores), **deriva de datos** (PSI/KS en entradas) y **deriva de concepto** (métricas reales cuando llegan las etiquetas).

---

## 2. Seis proyectos Capstone de principio a fin

Dos o tres proyectos terminados con rigor valen mucho más que diez copias del Titanic o Iris.

1. **Auditoría EDA y causal:** dataset público desordenado, extracción SQL/DuckDB, auditoría de 6 puntos, segmentación (revisar paradoja de Simpson), ICs bootstrap y claridad sobre qué *no* puede afirmarse causalmente.
2. **Sistema ML tabular sin fuga (churn / riesgo / precios):** baselines Dummy y Logística, `ColumnTransformer` + `Pipeline`, `HistGradientBoosting`/LightGBM, PR-AUC, calibración, umbral por matriz de costos, análisis de los 20 peores errores y endpoint FastAPI.
3. **Pronóstico de series de tiempo:** `TimeSeriesSplit` estricto, baseline estacional naive, lags desplazados al menos un paso (cero fuga futura) y error separado por horizonte (1, 7 y 30 días).
4. **Segmentación y detección de anomalías:** escalado, PCA, comparación K-Means vs. DBSCAN/GMM con silhouette y estabilidad, ranking con Isolation Forest y pequeño conjunto auditado para estimar *Precision@K*.
5. **Benchmark NLP clásico vs. embeddings:** baseline TF-IDF + Logística comparado contra embeddings preentrenados en macro-F1, latencia y costo.
6. **Asistente RAG con evaluación cuantitativa:** recuperación por similitud coseno, set dorado de 50+ preguntas, métricas separadas de recuperación (`Recall@k`) y fidelidad de respuesta, y tabla comparativa antes/después de una mejora real.

> **Ruta científica opcional (bioimagen):** revisa el **[Caso de estudio: modelado de células individuales desde Cellpose](10_case_study_cellpose_cell_modeling.md)** y su laboratorio [`src/lab07_cellpose_single_cell_modeling.py`](../../src/lab07_cellpose_single_cell_modeling.py).

---

## 3. Cómo presentar tu portafolio en GitHub

Todo proyecto debería responder cuatro preguntas en los primeros 30 segundos del `README.md`:
1. ¿Qué problema concreto resuelve?
2. ¿Cuál es el resultado frente a una línea base simple?
3. ¿Qué 1 o 2 gráficas demuestran que funciona (y dónde falla)?
4. ¿Cómo se reproduce con un solo comando?

---

## 4. Especializaciones y preparación de entrevistas

| Rol | Enfoque principal | Temas frecuentes de entrevista |
| :--- | :--- | :--- |
| **Analista de datos / Analytics Engineer** | SQL, dbt, EDA, BI, pruebas A/B | Funciones de ventana, definición de métricas, casos de negocio |
| **Científico de datos** | Estadística, causalidad, experimentación, ML clásico | Probabilidad, hipótesis, causalidad, métricas de producto |
| **ML Engineer** | Pipelines tabulares/NLP/visión, MLOps, despliegue | Python, fugas y métricas, diseño de sistemas ML |
| **AI / LLM Engineer** | Recuperación, evals, fine-tuning, latencia/costo | Embeddings/RAG, diseño de evaluaciones, fiabilidad |
| **Investigación en ML / Deep Learning** | Rigor matemático, PyTorch, implementación de papers | Álgebra lineal, cálculo, probabilidad, arquitecturas desde cero |

---

## Cierre

Entrar a IA por las bases toma más tiempo que seguir un tutorial corto, pero evita tener que empezar de cero cada vez que cambia la moda de herramientas. Si dominas datos, geometría, incertidumbre, generalización y evaluación honesta, cualquier framework nuevo se vuelve rápido de aprender.

---

## Lista de verificación

- [ ] Conozco los 7 hábitos para pasar de notebooks a código reproducible y desplegable.
- [ ] Elegí 2 o 3 proyectos Capstone para completar con rigor.
- [ ] Mis repositorios explican problema, línea base, evidencia visual y cómo reproducirlos.
- [ ] Tengo claro qué perfil se alinea mejor con mis intereses.

---

[← Módulo 08: Puente a Deep Learning e IA moderna](08_bridge_to_deep_learning_and_modern_ai.md) | [Portada](../../README.es.md) | [Siguiente: Caso de estudio — Cellpose →](10_case_study_cellpose_cell_modeling.md) | [English](../09_mlops_projects_and_career_roadmap.md)
