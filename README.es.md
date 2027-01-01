[English](README.md) | **Español** | [Leer como sitio web](https://jesusfhdzcnd-ml.github.io/from-zero-to-ai-roadmap/es/)

# De Cero a IA: Análisis de Datos y Machine Learning Primero

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy & Pandas](https://img.shields.io/badge/NumPy%20%7C%20Pandas%20%7C%20SciPy-Data%20Stack-150458)](https://pandas.pydata.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Classical%20ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Verify Labs](https://github.com/jesusfhdzcnd-ML/from-zero-to-ai-roadmap/actions/workflows/verify.yml/badge.svg)](https://github.com/jesusfhdzcnd-ML/from-zero-to-ai-roadmap/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

![Ilustración editorial: progresión de datos crudos a tablas, curvas estadísticas y grafos de aprendizaje](assets/cover_roadmap.png)

## Nota del autor

Escribí esta guía porque varias personas me han preguntado cómo entrar a inteligencia artificial desde cero, y casi siempre las respuestas que circulan en internet mandan directo a copiar demos de LLMs o entrenar redes neuronales sin entender lo que hay debajo.

En la práctica eso se nota rápido. Cuando un modelo falla, sobreajusta, filtra datos del futuro o arroja una probabilidad engañosa, no hay prompt que lo arregle: hace falta entender cómo viven los datos en bases de datos reales, cómo se limpia y audita una tabla, qué dice realmente una prueba estadística y cómo generaliza un modelo clásico.

Este repositorio reúne **11 módulos base, 2 guías aplicadas y 8 laboratorios ejecutables en Python** (todos verificados con aserciones automáticas en CI), disponibles de forma paralela en **inglés y español** dentro del mismo repositorio y también como [libro web bilingüe](https://jesusfhdzcnd-ml.github.io/from-zero-to-ai-roadmap/es/) con buscador y navegación por fases.

— **Jesús F. Hernández Conde**  
Físico (FCFM, UANL) con formación en ciencias computacionales y tecnologías de la información, trabajando en evaluación de modelos de IA, cómputo científico, visión por computadora y análisis de bioimagen (Cellpose, OpenCV, LOCO-EFA).  
[Portafolio](https://jesusfhdzcnd-ml.github.io/) | [GitHub](https://github.com/jesusfhdzcnd-ML) | [LinkedIn](https://www.linkedin.com/in/jes%C3%BAs-faustino-hernandez-conde-46aa81288)

---

## La ruta por fases

Cada capa sostiene a la siguiente. Saltarse las bases no ahorra tiempo: solo pospone los errores hasta que cuestan más trabajo depurar.

```mermaid
flowchart TB
    L4["Fase 4 — Semanas 23 a 32: Deep Learning, IA moderna y portafolio<br/>(MLPs, backpropagation, Transformers, RAG, evals, MLOps y proyectos)"]
    L3["Fase 3 — Semanas 14 a 22: Machine Learning clásico<br/>(Sesgo-varianza, leakage, ensambles, métricas, calibración, PCA y clustering)"]
    L2["Fase 2 — Semanas 7 a 13: Análisis de datos y pensamiento estadístico<br/>(NumPy, Pandas, EDA, datos faltantes, A/B testing, peeking y causalidad)"]
    L1["Fase 1 — Semanas 1 a 6: Ingeniería, bases de datos y matemáticas<br/>(Python, SQL, OLTP/OLAP, tipos de datos, álgebra lineal, cálculo y probabilidad)"]

    L1 --> L2 --> L3 --> L4
```

---

## Galería de laboratorios verificados

Las ocho figuras se generan de forma reproducible al ejecutar [`scripts/run_all.py`](scripts/run_all.py). Cada script incluye aserciones internas que comprueban numéricamente la idea que explica.

| Lab 01 — Descenso de gradiente y Ridge (Módulos 02 y 05) | Lab 02 — Auditoría de limpieza y paradoja de Simpson (Módulo 03) |
| :---: | :---: |
| ![Descenso de gradiente y regularización L2](outputs/lab01_gradient_descent.png) | ![EDA, limpieza y paradoja de Simpson](outputs/lab02_eda_cleaning.png) |
| *Gradientes analíticos contrastados contra diferencias finitas (`< 1e-6`), convergencia exacta a OLS y contracción L2.* | *Auditoría automática, señal MNAR en datos faltantes, sesgo a la derecha y reversión de tendencia por subgrupos.* |

| Lab 03 — Potencia en pruebas A/B y trampa del peeking (Módulo 04) | Lab 04 — Sesgo-varianza y fuga de datos (Módulo 05) |
| :---: | :---: |
| ![Pruebas A/B, potencia e inflación por peeking](outputs/lab03_ab_testing_peeking.png) | ![Curva sesgo-varianza y fuga de datos](outputs/lab04_bias_variance_leakage.png) |
| *1,000 pruebas A/A bajo hipótesis nula: revisar repetidamente dispara los falsos positivos mucho más allá del 5%.* | *Curva en U con rescate Ridge, y más de 75% de exactitud falsa en ruido puro al seleccionar variables antes del split.* |

| Lab 05 — Ensambles, calibración y umbral por costo (Módulo 06) | Lab 06 — PCA, DBSCAN y MLP en NumPy puro (Módulos 07 y 08) |
| :---: | :---: |
| ![Ensambles desbalanceados, calibración y umbral](outputs/lab05_ensembles_calibration.png) | ![PCA, K-Means vs DBSCAN y MLP desde cero](outputs/lab06_unsupervised_and_mlp.png) |
| *Pipelines sin fuga al 5% de prevalencia: ROC vs. PR-AUC, curvas de calibración y umbral que maximiza valor esperado.* | *Scree plot de PCA, DBSCAN frente a K-Means en dos lunas y una red de dos capas entrenada con backprop manual.* |

| Lab 07 — Modelado celular a partir de Cellpose (Caso de estudio) | Lab 08 — SQL, joins temporales y tipos de datos (01B y 05) |
| :---: | :---: |
| ![Modelado de células individuales desde máscaras tipo Cellpose](outputs/lab07_cellpose_cell_modeling.png) | ![Integridad SQL, joins Point-in-Time y tipos de datos](outputs/lab08_databases_pit_joins.png) |
| *Máscaras enteras a tabla morfológica y espacial, QC de bordes y restos, fuga por lámina (`StratifiedGroupKFold`) y normalización MAD.* | *Trampa fan-out en joins 1:N:M, lógica trivaluada con `NULL`, join Point-in-Time, variables cíclicas y simplex composicional.* |

---

## Currículo completo

Empieza en el módulo 00 y avanza en orden. Cada documento incluye intuición, formulación matemática cuando aporta claridad, ejemplos de código, errores frecuentes, ejercicios y una lista de verificación.

| Módulo | Guía (Español) | Temas principales | Lab |
| :--- | :--- | :--- | :--- |
| **00. Empieza aquí** | [`docs/es/00_why_data_and_ml_first.md`](docs/es/00_why_data_and_ml_first.md) | Por qué empezar por datos y ML, 7 errores comunes, entorno y plan de 24–32 semanas | — |
| **01. Python, SQL y Git** | [`docs/es/01_python_and_developer_foundations.md`](docs/es/01_python_and_developer_foundations.md) | Estructuras y funciones con tipos, SQL analítico (CTEs, ventanas), flujo Git | — |
| **01B. Bases de datos y tipos de datos** | [`docs/es/01b_databases_and_data_types.md`](docs/es/01b_databases_and_data_types.md) | OLTP/OLAP, ACID, 3NF/Star, NoSQL y vectoriales, Parquet/Zarr, joins `ASOF`, taxonomía de datos en 3 lentes | [`lab08`](src/lab08_databases_data_types_and_pit_joins.py) |
| **02. Matemáticas esenciales** | [`docs/es/02_math_for_data_and_ml.md`](docs/es/02_math_for_data_and_ml.md) | Álgebra lineal, SVD, similitud coseno, gradientes, Bayes, TLC, MLE vs. MAP | [`lab01`](src/lab01_math_gradient_descent.py) |
| **03. Análisis de datos y EDA** | [`docs/es/03_data_analysis_and_wrangling.md`](docs/es/03_data_analysis_and_wrangling.md) | Broadcasting en NumPy, Pandas, auditoría de 6 puntos, MCAR/MAR/MNAR, outliers y paradoja de Simpson | [`lab02`](src/lab02_eda_and_data_cleaning.py) |
| **04. Estadística y pruebas A/B** | [`docs/es/04_statistical_thinking_and_experimentation.md`](docs/es/04_statistical_thinking_and_experimentation.md) | ICs, bootstrap, p-values, potencia, peeking, SRM, múltiples pruebas y DAGs causales | [`lab03`](src/lab03_ab_testing_and_statistics.py) |
| **05. Fundamentos de ML** | [`docs/es/05_ml_foundations_and_supervised_learning.md`](docs/es/05_ml_foundations_and_supervised_learning.md) | Riesgo Bayesiano, ERM/SRM, derivación de sesgo-varianza, convexidad, leakage y matriz Tipo → Modelo | [`lab01`](src/lab01_math_gradient_descent.py), [`lab04`](src/lab04_bias_variance_and_leakage.py), [`lab08`](src/lab08_databases_data_types_and_pit_joins.py) |
| **06. Ensambles y evaluación** | [`docs/es/06_ensembles_feature_engineering_and_evaluation.md`](docs/es/06_ensembles_feature_engineering_and_evaluation.md) | Ingeniería de variables, `Pipeline`, Random Forest, GBDTs, PR-AUC, calibración y umbrales | [`lab05`](src/lab05_classification_ensembles_calibration.py) |
| **07. Aprendizaje no supervisado** | [`docs/es/07_unsupervised_learning_and_dimensionality.md`](docs/es/07_unsupervised_learning_and_dimensionality.md) | Maldición de la dimensionalidad, PCA, límites de t-SNE/UMAP, K-Means, DBSCAN, Isolation Forest | [`lab06`](src/lab06_unsupervised_and_mlp_from_scratch.py) |
| **08. Puente a IA moderna** | [`docs/es/08_bridge_to_deep_learning_and_modern_ai.md`](docs/es/08_bridge_to_deep_learning_and_modern_ai.md) | ML clásico vs. DL, MLPs y backprop, AdamW, Transformers, embeddings, RAG y evals | [`lab06`](src/lab06_unsupervised_and_mlp_from_scratch.py) |
| **09. MLOps y portafolio** | [`docs/es/09_mlops_projects_and_career_roadmap.md`](docs/es/09_mlops_projects_and_career_roadmap.md) | Prácticas de producción, FastAPI/Docker, 6 proyectos Capstone y preparación de entrevistas | — |
| **Caso de estudio: Cellpose** | [`docs/es/10_case_study_cellpose_cell_modeling.md`](docs/es/10_case_study_cellpose_cell_modeling.md) | Extracción desde máscaras de Cellpose, QC, normalización MAD, fuga por lámina y modelado espacial/temporal | [`lab07`](src/lab07_cellpose_single_cell_modeling.py) |
| **Guía: VMs y Google Colab** | [`docs/es/11_cloud_vms_and_google_colab.md`](docs/es/11_cloud_vms_and_google_colab.md) | Máquinas virtuales Linux en Colab, Google AI Pro y Compute Units, T4/L4/A100, `nvidia-smi`, Drive vs. `/content` y apagado automático | — |

Para libros, cursos gratuitos y datasets externos, consulta **[`RESOURCES.es.md`](RESOURCES.es.md)**.

---

## Plan sugerido de 24 a 32 semanas

Con **8 a 12 horas semanales** (dedicando aproximadamente 70% a escribir código y analizar datos, y 30% a leer):

1. **Fase 1 — Fundamentos (Semanas 1–6):** Módulos **00–02** (incluyendo **01B**). Practicar Python/SQL, diseño de esquemas, tipos de datos, gradientes, Bayes y correr [`lab01`](src/lab01_math_gradient_descent.py) y [`lab08`](src/lab08_databases_data_types_and_pit_joins.py).
2. **Fase 2 — Datos y rigor estadístico (Semanas 7–13):** Módulos **03–04**. Auditar un dataset público desordenado de principio a fin, detectar la paradoja de Simpson y entender potencia, peeking y DAGs causales ([`lab02`](src/lab02_eda_and_data_cleaning.py), [`lab03`](src/lab03_ab_testing_and_statistics.py)).
3. **Fase 3 — Machine Learning clásico (Semanas 14–22):** Módulos **05–07**. Construir pipelines sin fuga, diagnosticar sesgo-varianza, usar GBDTs, PR-AUC, calibración, umbrales por costo, PCA, clustering y detección de anomalías ([`lab04`](src/lab04_bias_variance_and_leakage.py), [`lab05`](src/lab05_classification_ensembles_calibration.py), [`lab06`](src/lab06_unsupervised_and_mlp_from_scratch.py)).
4. **Fase 4 — IA moderna y portafolio (Semanas 23–32):** Módulos **08–09** (más el caso de **Cellpose** y la guía de **Google Colab** según tu interés). Pasar a PyTorch y Transformers y publicar 2 o 3 proyectos propios bien evaluados.

---

## Inicio rápido (ejecutar los 8 laboratorios en local)

No necesitas GPU ni servicios de pago: todo corre offline en menos de un minuto en una laptop estándar.

```bash
git clone https://github.com/jesusfhdzcnd-ML/from-zero-to-ai-roadmap.git
cd from-zero-to-ai-roadmap

# Crear y activar entorno virtual
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1

# Instalar dependencias
python -m pip install --upgrade pip
pip install -r requirements.txt

# Ejecutar los 8 laboratorios verificados y regenerar las figuras en outputs/
MPLBACKEND=Agg python scripts/run_all.py
# Windows PowerShell: $env:MPLBACKEND="Agg"; python scripts/run_all.py
```

---

## Estructura del repositorio

```text
from-zero-to-ai-roadmap/
├── .github/workflows/
│   ├── verify.yml                 # CI que ejecuta y verifica los 8 laboratorios
│   └── docs.yml                   # Compila y publica la web bilingüe en GitHub Pages
├── assets/                        # Ilustraciones editoriales compartidas
├── docs/                          # 11 módulos base + caso Cellpose + guía Colab (inglés)
│   └── es/                        # Edición completa en español (paridad 1 a 1)
├── src/                           # 8 laboratorios autocontenidos con aserciones
├── outputs/                       # 8 gráficas generadas por scripts/run_all.py
├── scripts/
│   ├── run_all.py                 # Ejecutor maestro de laboratorios
│   └── build_site_docs.py         # Prepara el contenido bilingüe para MkDocs
├── site_config/                   # Estilos y configuración MathJax para la web
├── mkdocs.yml                     # Configuración de MkDocs Material con i18n EN/ES
├── README.md / README.es.md       # Portadas en inglés y español
├── RESOURCES.md / RESOURCES.es.md # Recursos curados en inglés y español
├── CONTRIBUTING.md
├── requirements.txt
└── LICENSE                        # Licencia MIT
```

---

## Contribuir y licencia

Si encuentras una errata, un enlace roto o una mejor forma de explicar un concepto, las contribuciones son bienvenidas en [`CONTRIBUTING.md`](CONTRIBUTING.md).

Publicado bajo la [Licencia MIT](LICENSE) — 2026 Jesús F. Hernández Conde.
