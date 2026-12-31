[← Portada](../../README.es.md) | **Empieza aquí** | [Siguiente: Módulo 01 — Python, SQL y Git →](01_python_and_developer_foundations.md) | [English](../00_why_data_and_ml_first.md)

# Empieza aquí: por qué entrar a IA comienza con análisis de datos y Machine Learning clásico

> **Idea central:** No puedes construir, depurar, evaluar ni confiar en un sistema de IA moderno si antes no entiendes cómo se comportan los datos, cómo funciona la evidencia estadística y cómo generaliza un modelo clásico.

Cada semana, mucha gente decide "entrar a IA" y salta directo a hacer *fine-tuning* de un LLM, montar agentes o copiar un script de PyTorch de un tutorial. Unas semanas después aparece el mismo muro: el modelo alucina, sobreajusta, filtra datos del futuro, falla en producción o resuelve una pregunta equivocada, sin herramientas para diagnosticar por qué.

Esta guía está pensada para darte una base sólida que te permita **entender lo que corres**, no solo invocar APIs.

---

## 1. La pirámide de la IA: por qué el orden importa

La inteligencia artificial no es un salto aislado, sino una pila de disciplinas donde cada nivel depende del anterior:

```mermaid
flowchart TB
    L5["Nivel 5: IA generativa, LLMs y agentes<br/>(RAG, evals, fine-tuning, sistemas multimodales)"]
    L4["Nivel 4: Deep Learning y aprendizaje de representaciones<br/>(Redes neuronales, backprop, CNNs, atención, Transformers)"]
    L3["Nivel 3: Machine Learning clásico<br/>(Supervisado y no supervisado, ensambles, leakage, calibración)"]
    L2["Nivel 2: Análisis de datos y pensamiento estadístico<br/>(EDA, limpieza, pruebas de hipótesis, A/B testing, causalidad)"]
    L1["Nivel 1: Bases de ingeniería, datos y matemáticas<br/>(Python, SQL, bases de datos, Git, álgebra lineal, cálculo, probabilidad)"]

    L1 --> L2 --> L3 --> L4 --> L5
```

Hay una diferencia grande entre la imagen popular y el trabajo real:

| Lo que suele *pensarse* que es trabajar en IA | Lo que realmente ocupa el tiempo en IA / ML |
| :--- | :--- |
| Elegir la arquitectura más nueva | Plantear bien el problema y definir una métrica medible |
| Llamar `.fit()` o escribir prompts | Consultar, auditar, limpiar y cruzar tablas desordenadas |
| Perseguir 99% de exactitud en un juguete limpio | Detectar *data leakage*, deriva de distribución y etiquetas defectuosas |
| Memorizar términos (RAG, LoRA, MCP, agentes) | Diseñar evaluaciones rigurosas (estadística y análisis de errores) |
| Armar un demo que funciona una vez | Mantener sistemas reproducibles, calibrados y sensibles al costo |

Incluso en ingeniería de LLMs, la parte más difícil sigue siendo la **evaluación**: demostrar con evidencia que un cambio realmente mejoró el sistema y no fue suerte de una muestra pequeña. Eso es estadística, diseño experimental y análisis de errores (Módulos 03, 04 y 06).

---

## 2. Cómo se conectan las capas en un caso real

Supón que alguien te pide: *"Haz una herramienta de IA para reducir la cancelación de clientes (churn)."*

- **Sin bases:** se vuelcan correos o logs directo a un LLM preguntando *"¿este cliente se va?"*. Sale lento, caro, mal calibrado y sin prueba de que supere al azar.
- **Con bases:**
  1. **SQL y análisis de datos (Módulos 01, 01B y 03):** revisas cómo se define *churn* en la base de datos, encuentras que 12% de las marcas de tiempo están mal formateadas y descubres en el EDA que las cancelaciones se disparan tras fallos de cobro.
  2. **Estadística (Módulo 04):** confirmas si ese repunte es real o ruido de muestra pequeña, y verificas que no esté confundido por tipo de plan (paradoja de Simpson).
  3. **ML clásico (Módulos 05 y 06):** construyes una partición temporal sin fuga, entrenas un *Gradient Boosted Decision Tree* (GBDT) calibrado, evalúas **PR-AUC** en lugar de *accuracy* (hay desbalance de clases) y eliges el umbral de probabilidad que maximiza el beneficio esperado.
  4. **IA moderna (Módulo 08):** *solo después*, si los tickets de texto libre contienen señal adicional, agregas *embeddings* de un Transformer o un clasificador LLM y demuestras cuantitativamente que mejora sobre tu línea base clásica.

---

## 3. Siete errores comunes al empezar (y cómo evitarlos)

1. **Encerrarse en tutoriales:** ver 40 horas de video sin escribir código desde un archivo en blanco.
   - *Cómo evitarlo:* usa la regla **70/30**: 70% programando, resolviendo ejercicios y analizando datos reales; 30% leyendo o viendo clase.
2. **Pánico o evasión matemática:** intentar leer tratados de 800 páginas antes de correr una línea de código, o evitar las matemáticas por completo.
   - *Cómo evitarlo:* aprende las matemáticas **con intuición geométrica y conectadas a código**.
3. **Saltarse la limpieza y el EDA:** ir directo a entrenar modelos porque limpiar datos parece aburrido.
   - *Cómo evitarlo:* un modelo sencillo sobre datos limpios supera casi siempre a un modelo complejo sobre datos rotos.
4. **Confiar en la exactitud global (*accuracy*):** celebrar `98%` cuando el 98% de los casos pertenece a la clase mayoritaria.
   - *Cómo evitarlo:* establece siempre una línea base trivial y usa métricas acordes al costo real (PR-AUC, MAE, Log-Loss, calibración).
5. **Fuga de datos accidental (*data leakage*):** escalar, imputar o seleccionar variables con todo el dataset *antes* de dividir en entrenamiento y prueba.
   - *Cómo evitarlo:* divide primero y encapsula el preprocesamiento dentro de un `Pipeline`. (En [`src/lab04_bias_variance_and_leakage.py`](../../src/lab04_bias_variance_and_leakage.py) verás aparecer exactitud falsa a partir de puro ruido.)
6. **Cambiar de herramienta cada semana:** saltar entre frameworks sin dominar lo fundamental.
   - *Cómo evitarlo:* domina primero `Python`, `SQL`, `NumPy`, `Pandas`, `SciPy` y `scikit-learn`.
7. **Guardar notas privadas sin proyectos públicos:** estudiar aislado sin nada que mostrar.
   - *Cómo evitarlo:* publica en GitHub un proyecto limpio y reproducible al cerrar cada fase.

---

## 4. Configuración del entorno de estudio

No necesitas GPU ni cuenta de pago en la nube para completar los módulos 00 al 07 ni la parte central del 08. Cualquier laptop moderna con 8 GB de RAM basta.

> **¿Prefieres una máquina virtual en la nube o necesitas GPU?** Consulta la guía práctica **[Manejo de máquinas virtuales y Google Colab (Free y Google AI Pro)](11_cloud_vms_and_google_colab.md)**: Compute Units, selección de GPUs T4/L4/A100, almacenamiento en Drive vs. `/content`, manejo de secretos y apagado automático.

### Herramientas básicas

1. **Python 3.11+:** desde [python.org](https://www.python.org/downloads/) o mediante [`uv`](https://docs.astral.sh/uv/).
2. **Editor:** [VS Code](https://code.visualstudio.com/) con las extensiones *Python* y *Jupyter*.
3. **Git y GitHub:** para versionar ejercicios y proyectos desde el primer día.
4. **Comodidad en la terminal:** navegación básica (`cd`, `ls`/`dir`, `mkdir`, ejecución de scripts).

### Crear un entorno virtual aislado

No instales librerías de ML de manera global en el Python del sistema:

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Verifica tu entorno corriendo los 8 laboratorios desde la raíz del repositorio:

```bash
# macOS / Linux
MPLBACKEND=Agg python scripts/run_all.py

# Windows (PowerShell)
$env:MPLBACKEND="Agg"; python scripts/run_all.py
```

### Cuándo usar Jupyter Notebooks vs. scripts `.py`

| Usa **Jupyter Notebooks** para... | Usa **scripts/módulos `.py`** para... |
| :--- | :--- |
| Análisis exploratorio de datos (EDA) | Preprocesamiento e ingeniería de variables reutilizable |
| Visualizar distribuciones e inspeccionar tablas | Pipelines de entrenamiento reproducibles |
| Pruebas rápidas de hipótesis y presentación | Pruebas automatizadas, aserciones y diffs limpios en Git |

**Regla práctica:** explora en notebook y pasa la lógica que ya funciona a módulos `.py`.

---

## 5. Calendario realista de 24 a 32 semanas

Pensando en **8 a 12 horas por semana** de estudio enfocado:

| Fase | Semanas | Módulos | Entregable clave |
| :--- | :--- | :--- | :--- |
| **Fase 1: Fundamentos** | 1–6 | [01](01_python_and_developer_foundations.md), [01B](01b_databases_and_data_types.md), [02](02_math_for_data_and_ml.md) | Consultas SQL sin fuga + descenso de gradiente desde cero (`lab01`, `lab08`) |
| **Fase 2: Datos y estadística** | 7–13 | [03](03_data_analysis_and_wrangling.md), [04](04_statistical_thinking_and_experimentation.md) | Auditoría EDA y prueba A/B en un dataset público real (`lab02`, `lab03`) |
| **Fase 3: ML clásico** | 14–22 | [05](05_ml_foundations_and_supervised_learning.md), [06](06_ensembles_feature_engineering_and_evaluation.md), [07](07_unsupervised_learning_and_dimensionality.md) | Pipeline tabular calibrado sin fuga + análisis de clusters (`lab04`, `lab05`, `lab06`) |
| **Fase 4: IA moderna y portafolio** | 23–32 | [08](08_bridge_to_deep_learning_and_modern_ai.md), [09](09_mlops_projects_and_career_roadmap.md) | Red neuronal desde cero + 2 o 3 proyectos Capstone en GitHub |

Si ya manejas Python, cálculo y álgebra lineal universitarios, puedes recorrer la Fase 1 en 2 o 3 semanas y dedicar más tiempo a las fases 2 a 4.

---

## 6. Cómo aprovechar cada módulo

1. **Lee buscando modelos mentales:** primero el *porqué*, después la sintaxis.
2. **Corre y rompe los laboratorios:** cambia hiperparámetros, quita regularización o introduce fuga de datos para observar qué falla.
3. **Intenta los ejercicios antes de buscar pistas:** dedícales al menos 20 minutos sin ayuda.
4. **Revisa la lista de verificación:** avanza cuando puedas explicar cada punto con tus propias palabras.
5. **Escribe un resumen breve semanal:** explicar un tema por escrito deja al descubierto cualquier hueco.

---

## Lista de verificación

- [ ] Puedo explicar las 5 capas de la pirámide y por qué saltarse datos y ML clásico debilita proyectos de IA.
- [ ] Tengo Python 3.11+, Git y VS Code configurados con un entorno virtual funcionando.
- [ ] Ejecuté `scripts/run_all.py` en local y los 8 laboratorios pasaron.
- [ ] Tengo un bloque semanal realista reservado en mi agenda.
- [ ] Creé un repositorio propio o fork en GitHub donde guardaré ejercicios y proyectos.

---

[← Portada](../../README.es.md) | **Empieza aquí** | [Siguiente: Módulo 01 — Python, SQL y Git →](01_python_and_developer_foundations.md) | [English](../00_why_data_and_ml_first.md)
