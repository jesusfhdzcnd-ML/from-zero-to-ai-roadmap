[← Módulo 03: Análisis de datos y EDA](03_data_analysis_and_wrangling.md) | [Portada](../../README.es.md) | [Siguiente: Módulo 05 — Fundamentos de ML →](05_ml_foundations_and_supervised_learning.md) | [English](../04_statistical_thinking_and_experimentation.md)

# Módulo 04: Inferencia estadística, pruebas A/B y pensamiento causal

El EDA muestra **qué ocurrió en tu muestra**. La estadística evalúa **si el patrón es consistente más allá del ruido**, y el pensamiento causal pregunta **si intervenir en $X$ realmente cambia $Y$**. Además, comparar dos prompts, dos modelos o dos pipelines RAG es exactamente un experimento estadístico.

---

## 1. Estimaciones puntuales, intervalos de confianza y bootstrap

Un número aislado (`5.2%`) no dice cuánta incertidumbre hay. Un intervalo de confianza del 95% garantiza de forma procedimental que, si repitieras el muestreo muchas veces, aproximadamente el 95% de los intervalos construidos contendría el valor verdadero $\theta$.

Para una proporción grande:

$$\text{CI}_{95\%} = \hat{p} \pm 1.96 \sqrt{\frac{\hat{p}(1-\hat{p})}{n}}$$

### El bootstrap

Estima incertidumbre para *cualquier* métrica (mediana, percentil 95, F1, mejora de modelo) sin asumir normalidad:

```python
import numpy as np


def bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 42):
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        sa = rng.choice(a, size=len(a), replace=True)
        sb = rng.choice(b, size=len(b), replace=True)
        diffs[i] = sb.mean() - sa.mean()
    return np.percentile(diffs, [2.5, 97.5]), diffs.mean()
```

---

## 2. Pruebas de hipótesis bien interpretadas

- **Hipótesis nula ($H_0$):** no hay efecto real.
- **p-value:** probabilidad de observar un estadístico *al menos tan extremo* como el obtenido, **suponiendo que $H_0$ es verdadera**.

> **Qué NO es un p-value:** no es la probabilidad de que $H_0$ sea cierta, ni mide qué tan grande o útil es el efecto.

| Realidad \ Decisión | No rechazar $H_0$ | Rechazar $H_0$ |
| :--- | :--- | :--- |
| **$H_0$ cierta** | Correcto | **Error tipo I** (falso positivo, tasa $\alpha$) |
| **$H_0$ falsa** | **Error tipo II** (falso negativo, tasa $\beta$) | **Potencia** ($1 - \beta$) |

Con millones de filas, una mejora irrelevante de `5.00%` a `5.01%` puede dar $p < 0.001$. Reporta siempre juntos: **tamaño de efecto**, **IC 95%** y **p-value**.

---

## 3. Elección de prueba

| Escenario | Opción por defecto | Notas |
| :--- | :--- | :--- |
| Dos medias continuas | **Welch's t-test** (`equal_var=False`) | Más seguro si las varianzas difieren |
| Métrica muy sesgada / outliers | **Mann-Whitney U** o **permutación** | Sin supuesto de normalidad |
| Dos proporciones de conversión | **z-test de dos proporciones** / **Fisher exacta** | Fisher cuando hay conteos bajos |
| Independencia categórica | **Chi-cuadrada ($\chi^2$)** | Revisar conteos esperados $\ge 5$ |
| 3 o más grupos | **ANOVA** (o Kruskal-Wallis) + corrección | Evitar múltiples t-tests sin ajuste |
| **Cualquier métrica de ML / LLM** | **Test de permutación** + **IC bootstrap** | Flexible y sin supuestos rígidos |

---

## 4. Pruebas A/B en la práctica

### 4.1 Potencia y tamaño de muestra

Para detectar una diferencia mínima $\text{MDE} = p_2 - p_1$ con $\alpha = 0.05$ y potencia $1-\beta = 0.80$, el tamaño aproximado **por variante** es:

$$n \approx \frac{2 \bar{p}(1-\bar{p})(z_{1-\alpha/2} + z_{1-\beta})^2}{(p_2 - p_1)^2}$$

Escala como $1/\text{MDE}^2$: detectar un efecto la mitad de grande exige **4 veces más usuarios**.

### 4.2 El problema del *peeking* (parada opcional)

Si revisas el p-value todos los días y detienes la prueba apenas cruza `p < 0.05`, tu tasa real de falsos positivos sube de `5%` a **`20%–35%`**, incluso cuando no existe ninguna diferencia real.

Solución: fija $n$ de antemano y evalúa una sola vez, o usa **pruebas secuenciales** diseñadas explícitamente para monitoreo continuo.

### 4.3 Múltiples pruebas y SRM

- Si evalúas 20 cambios inútiles con $\alpha = 0.05$, en promedio uno parecerá significativo por puro azar. Ajusta con **Bonferroni** ($\alpha / m$) o **Benjamini-Hochberg (FDR)**.
- **Sample Ratio Mismatch (SRM):** antes de leer métricas, aplica una prueba Chi-cuadrada al reparto de tráfico. Si pediste 50/50 y recibiste `51,200` vs. `48,800` ($p < 10^{-10}$), **detente y corrige el experimento**.

---

## 5. Bases de causalidad

Correlación no implica causalidad, y predecir no equivale a intervenir.

```mermaid
flowchart LR
    subgraph Confusor
      Z1["Z (Tipo de plan)"] --> X1["X (Uso)"]
      Z1 --> Y1["Y (Retención)"]
    end
    subgraph Mediador
      X2["X (Onboarding)"] --> M2["M (Activación)"] --> Y2["Y (Retención)"]
    end
    subgraph Colisionador
      X3["X (Código)"] --> C3["C (Contratado)"]
      Y3["Y (Comunicación)"] --> C3
    end
```

1. **Confusor ($X \leftarrow Z \rightarrow Y$):** controla por $Z$.
2. **Mediador ($X \rightarrow M \rightarrow Y$):** **no** controles por $M$ si quieres el efecto total de $X$.
3. **Colisionador ($X \rightarrow C \leftarrow Y$):** **no** controles por $C$; condicionar en un colisionador fabrica correlación falsa entre causas independientes.

Jerarquía de evidencia: **experimento aleatorizado (A/B)** → **cuasi-experimentos** (DiD, regresión discontinua, variables instrumentales) → **correlación observacional**.

---

## 6. Laboratorio ejecutable

```bash
MPLBACKEND=Agg python src/lab03_ab_testing_and_statistics.py
```

[`src/lab03_ab_testing_and_statistics.py`](../../src/lab03_ab_testing_and_statistics.py) compara z-test contra permutación, grafica curvas de potencia y ejecuta 1,000 pruebas A/A bajo $H_0$ comprobando la inflación de falsos positivos por *peeking* (`~23%` frente a `~5%`).

![Pruebas A/B, potencia e inflación por peeking](../../outputs/lab03_ab_testing_peeking.png)

---

## 7. Ejercicios prácticos

1. Escribe una función de tamaño de muestra para tasas base de `1%`, `5%` y `20%` y mejoras relativas de `5%`, `10%` y `20%`.
2. Implementa una prueba de permutación con 10,000 mezclas para comparar **medianas** en datos sesgados.
3. Simula 20 pruebas A/A independientes y compara resultados sin ajuste frente a Bonferroni y Benjamini-Hochberg.
4. Si dos prompts se evalúan sobre los *mismos* 100 casos, explica por qué corresponde una prueba **pareada** (como McNemar).

---

## Lista de verificación

- [ ] Interpreto correctamente ICs del 95%, bootstrap y p-values sin confundir significancia estadística y práctica.
- [ ] Elijo la prueba adecuada (Welch, Mann-Whitney, Chi-cuadrada, z-test, permutación).
- [ ] Explico por qué el *peeking* infla falsos positivos, cómo detectar SRM y cómo controlar múltiples comparaciones.
- [ ] Reconozco confusores, mediadores y colisionadores en un DAG sencillo.

---

[← Módulo 03: Análisis de datos y EDA](03_data_analysis_and_wrangling.md) | [Portada](../../README.es.md) | [Siguiente: Módulo 05 — Fundamentos de ML →](05_ml_foundations_and_supervised_learning.md) | [English](../04_statistical_thinking_and_experimentation.md)
