[← Módulo 07: Aprendizaje no supervisado](07_unsupervised_learning_and_dimensionality.md) | [Portada](../../README.es.md) | [Siguiente: Módulo 09 — MLOps y portafolio →](09_mlops_projects_and_career_roadmap.md) | [English](../08_bridge_to_deep_learning_and_modern_ai.md)

# Módulo 08: Puente hacia Deep Learning, Transformers e IA moderna

Llegando aquí, casi nada en IA moderna parece caja negra: cada bloque importante se apoya directamente en las matemáticas, la estadística y la disciplina de validación que ya practicaste.

---

## 1. ML clásico vs. Deep Learning: elegir la herramienta correcta

| Tipo de problema | Empezar por | Razón |
| :--- | :--- | :--- |
| **Datos tabulares de negocio** (churn, crédito, precios, fraude) | **GBDTs (LightGBM, XGBoost, CatBoost)** | Más rápidos, baratos, calibrables y competitivos |
| **Datos no estructurados** (imágenes, audio, video, texto, código) | **Deep Learning / modelos preentrenados** | Aprenden representaciones jerárquicas automáticamente |
| **Muestras pequeñas (< 1,000 filas)** | **Lineales regularizados, árboles o modelos zero-shot** | Una red desde cero sobreajusta rápido |
| **Generación, razonamiento y chat sobre documentos** | **LLMs + RAG + evaluaciones cuantitativas** | Aprovechan conocimiento amplio preentrenado |

---

## 2. Redes neuronales desde primeros principios

Un perceptrón multicapa (**MLP**) encadena transformaciones lineales separadas por **activaciones no lineales** $\phi$:

$$h^{(1)} = \phi(W_1 x + b_1), \qquad \hat{y} = \sigma(W_2 h^{(1)} + b_2)$$

Sin $\phi$, componer capas lineales colapsa a una sola matriz $W_2 W_1 x$.

**Backpropagation** es la misma regla de la cadena del Módulo 02 recorrida de la pérdida hacia atrás. La diferenciación automática (*autograd*) en **PyTorch** ejecuta ese paso de forma automática; haber escrito una MLP mínima en NumPy primero (`lab06`) vuelve transparente lo que hace PyTorch por dentro.

---

## 3. Mecánica básica de entrenamiento moderno

| Pieza | Función | Valor habitual |
| :--- | :--- | :--- |
| **Activación** | Evita desvanecimiento de gradientes y añade no linealidad | `ReLU` (CNNs/MLPs), `GELU` / `SiLU` (Transformers) |
| **Inicialización** | Mantiene varianza estable al inicio | He (ReLU), Xavier (tanh/sigmoid) |
| **Normalización** | Estabiliza escalas internas | `BatchNorm` (CNNs), `LayerNorm` / `RMSNorm` (Transformers) |
| **Regularización** | Controla sobreajuste | *Weight decay* (`AdamW`), `Dropout`, aumento de datos, *early stopping* |
| **Optimizador** | Pasos adaptativos y decaimiento suave | `AdamW` + *warmup* + decaimiento coseno + *gradient clipping* |

**Hábito de depuración:** antes de un entrenamiento largo, verifica que tu red pueda **sobreajustar un lote de 8 ejemplos** hasta pérdida casi cero. Si no puede, hay un bug en dimensiones, pérdida o tasa de aprendizaje.

---

## 4. Panorama de arquitecturas: CNNs → Atención → Transformers

- **CNNs:** aprovechan localidad espacial e invariancia por traslación; siguen siendo muy eficientes en visión.
- **RNNs / LSTMs:** procesan secuencias paso a paso; más lentas para entrenar en paralelo y débiles en contextos largos.
- **Transformers:** procesan todos los tokens en paralelo mediante **atención escalada por producto punto**:

$$\text{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$

Cada componente viene de módulos anteriores: similitud por producto punto ($QK^\top$), escalado de varianza ($/\sqrt{d_k}$) y distribución de probabilidad (`softmax`).

---

## 5. Ingeniería de LLMs apoyada en fundamentos

1. **Embeddings y búsqueda vectorial:** similitud coseno (Módulo 02) sobre vectores densos almacenados en índices ANN (Módulo 01B).
2. **RAG vs. fine-tuning:**

| Enfoque | Cuándo usarlo | Ventaja | Riesgo principal |
| :--- | :--- | :--- | :--- |
| **Prompting / salida estructurada** | Primer prototipo | Rápido y barato de iterar | Limitado por contexto y hábitos base |
| **RAG** | Conocimiento privado, cambiante o citable | Actualizable sin reentrenar | Falla si la recuperación pierde el fragmento correcto |
| **Fine-tuning / LoRA** | Formato estricto, estilo o modelo más pequeño | Eficiencia y consistencia | Requiere datos curados, evals y control de sobreajuste |

3. **Evaluación de LLMs = estadística + análisis de errores (Módulos 04 y 06):** construye un conjunto dorado de 50–300 casos, separa métricas de recuperación (`Recall@k`) de fidelidad de respuesta, clasifica errores por causa y compara variantes con pruebas pareadas e intervalos de confianza.

---

## 6. Laboratorio ejecutable: MLP en NumPy puro

```bash
MPLBACKEND=Agg python src/lab06_unsupervised_and_mlp_from_scratch.py
```

La parte B de [`src/lab06_unsupervised_and_mlp_from_scratch.py`](../../src/lab06_unsupervised_and_mlp_from_scratch.py) implementa propagación hacia adelante, entropía cruzada binaria y *backpropagation* manual en NumPy puro, alcanzando `100%` en prueba sobre círculos concéntricos (donde la regresión logística queda en `~49%`).

![PCA, K-Means vs DBSCAN y MLP desde cero](../../outputs/lab06_unsupervised_and_mlp.png)

---

## 7. Siguientes pasos

1. Implementa autograd escalar (*Zero to Hero* de Karpathy) y reescribe `lab06` en PyTorch con `BCEWithLogitsLoss` y `AdamW`.
2. Ajusta una CNN pequeña y un Transformer preentrenado (Hugging Face) con validación honesta.
3. Construye un mini-GPT a nivel de caracteres para ver self-attention en acción.
4. Implementa un sistema RAG con tabla cuantitativa de `Recall@5` y exactitud antes y después de cada cambio.

---

## Lista de verificación

- [ ] Sé cuándo un GBDT supera a una red neuronal y cuándo conviene usar modelos profundos o LLMs.
- [ ] Entiendo *backpropagation* como regla de la cadena y revisé la MLP en NumPy puro.
- [ ] Conozco el papel de activaciones, inicialización, normalización, Dropout y AdamW.
- [ ] Explico la ecuación de atención escalada $Q, K, V$ geométricamente.
- [ ] Entiendo por qué RAG y las evaluaciones de LLMs dependen de similitud coseno, estadística y análisis de errores.

---

[← Módulo 07: Aprendizaje no supervisado](07_unsupervised_learning_and_dimensionality.md) | [Portada](../../README.es.md) | [Siguiente: Módulo 09 — MLOps y portafolio →](09_mlops_projects_and_career_roadmap.md) | [English](../08_bridge_to_deep_learning_and_modern_ai.md)
