[← Módulo 09: MLOps y portafolio](09_mlops_projects_and_career_roadmap.md) | [Portada](../../README.es.md) | [Siguiente: Guía — VMs y Google Colab →](11_cloud_vms_and_google_colab.md) | [English](../10_case_study_cellpose_cell_modeling.md)

# Caso de estudio aplicado: modelado de células individuales a partir de Cellpose

![Ilustración editorial: siluetas celulares de microscopía pasando a contornos segmentados con elipses geométricas, grafo espacial y gráfico de dispersión](../../assets/illustration_cellpose_pipeline.png)

> **Por qué incluir este caso:** Mucha gente llega a IA desde biología, microscopía, física o ingeniería biomédica. **Cellpose** resuelve muy bien la segmentación de instancias, pero convertir esas máscaras en conclusiones científicas válidas depende directamente de **análisis de datos, control de calidad, normalización por lámina, estadística y ML clásico**.

---

## 1. Arquitectura de extremo a extremo

```mermaid
flowchart LR
    A["Microscopía cruda<br/>TIFF / Zarr<br/>(Citoplasma + Núcleo + Marcador)"] --> B["Cellpose<br/>Segmentación de instancias<br/>(DL preentrenado)"]
    B --> C["Máscaras enteras<br/>0 = fondo<br/>1..N = ID de célula"]
    C --> D["Extracción de variables<br/>(Morfología + Intensidad<br/>+ Textura + Espacio)"]
    D --> E["QC y normalización<br/>por lámina<br/>(Bordes, restos, MAD)"]
    E --> F["ML y estadística por grupo<br/>(StratifiedGroupKFold,<br/>GBDT, PCA/UMAP, espacial)"]
    E -.-> G["Híbrido opcional:<br/>Embeddings DINOv2 / ViT<br/>de recortes celulares"]
```

---

## 2. Qué devuelve Cellpose

```python
masks, flows, styles, diams = model.eval(img, diameter=None, channels=[2, 1])
```

| Salida | Tipo / Forma | Significado |
| :--- | :--- | :--- |
| `masks` | `(H, W)` `uint16`/`int32` | **Entrada principal.** `0` = fondo; `1..N` = cada célula individual. *(Ojo al límite `65,535` en `uint16`.)* |
| `flows` | Lista de arrays | Incluye `cellprob`, la probabilidad por píxel de interior celular (útil para QC). |
| `styles` | `(256,)` float | Vector de estilo global de la imagen (no por célula). |
| `*_seg.npy` | Diccionario | Archivo con imagen, máscaras, contornos y parámetros guardados. |

Nunca binarices `masks > 0` antes de extraer variables o fusionarás células vecinas.

---

## 3. Extracción de tabla tabular (`cellpose` + `regionprops_table`)

`cellpose` y `scikit-image` no están en el `requirements.txt` ligero de este repo. Usa este patrón en tu entorno de bioimagen (y corre la versión equivalente offline en NumPy/SciPy en [`src/lab07_cellpose_single_cell_modeling.py`](../../src/lab07_cellpose_single_cell_modeling.py)):

```python
import numpy as np
import pandas as pd
from cellpose import models
from scipy.spatial import cKDTree
from skimage.measure import regionprops_table


def extract_cells_from_fov(
    img_chyx: np.ndarray,
    slide_id: str,
    fov_id: str,
    pixel_size_um: float = 0.65,
    diameter: float | None = 30.0,
) -> pd.DataFrame:
    model = models.CellposeModel(gpu=True)
    masks, flows, _ = model.eval(img_chyx, diameter=diameter, channels=[1, 0])
    intensity_hwc = np.moveaxis(img_chyx, 0, -1)

    props = regionprops_table(
        label_image=masks,
        intensity_image=intensity_hwc,
        properties=(
            "label", "centroid", "bbox", "area", "perimeter",
            "eccentricity", "solidity", "extent",
            "major_axis_length", "minor_axis_length",
            "intensity_mean", "intensity_max", "intensity_min",
        ),
    )
    df = pd.DataFrame(props)
    if df.empty:
        return df

    h, w = masks.shape
    df["slide_id"] = slide_id
    df["fov_id"] = fov_id
    df["area_um2"] = df["area"] * (pixel_size_um ** 2)
    df["circularity"] = (4.0 * np.pi * df["area"]) / np.maximum(df["perimeter"] ** 2, 1e-6)
    df["aspect_ratio"] = df["major_axis_length"] / np.maximum(df["minor_axis_length"], 1e-6)
    df["touches_border"] = (
        (df["bbox-0"] == 0) | (df["bbox-1"] == 0)
        | (df["bbox-2"] == h) | (df["bbox-3"] == w)
    )

    coords = df[["centroid-0", "centroid-1"]].to_numpy() * pixel_size_um
    tree = cKDTree(coords)
    if len(coords) >= 2:
        dists, _ = tree.query(coords, k=2)
        df["nn_dist_um"] = dists[:, 1]
    else:
        df["nn_dist_um"] = np.nan
    df["local_density_50um"] = np.array([len(idx) - 1 for idx in tree.query_ball_point(coords, r=50.0)])
    return df
```

Convierte siempre píxeles a unidades físicas ($\mu\text{m}$, $\mu\text{m}^2$) si mezclas aumentos u objetivos.

### 3.1 Más allá de escalares: reconstrucción de contornos y LOCO-EFA

Métricas escalares como `area`, `eccentricity` y `circularity` son rápidas e interpretables, pero dos formas muy distintas —un óvalo liso frente a una célula con tres prolongaciones— pueden compartir casi el mismo valor. Cuando importa la geometría fina del borde, conviene extraer el **contorno cerrado** de cada máscara de Cellpose (por ejemplo con `cv2.findContours` en OpenCV) y analizarlo en el dominio de frecuencias:

1. **Análisis Elíptico de Fourier (EFA):** parametriza el contorno $(x(t), y(t))$ por longitud de arco $t \in [0, T)$ y descompone ambas coordenadas en una serie de Fourier truncada de $K$ armónicos:
   $$x(t) = a_0 + \sum_{k=1}^K \left(a_k \cos\frac{2\pi k t}{T} + b_k \sin\frac{2\pi k t}{T}\right), \qquad y(t) = c_0 + \sum_{k=1}^K \left(c_k \cos\frac{2\pi k t}{T} + d_k \sin\frac{2\pi k t}{T}\right)$$
   Los armónicos bajos capturan la forma global; los altos reconstruyen lóbulos y protrusiones finas.
2. **LOCO-EFA (*Lobe Contribution Elliptic Fourier Analysis*, Sánchez-Corrales et al., *Development* 2018):** transforma los armónicos elípticos en **contribuciones lobulares $L_n$ invariantes a traslación, rotación y punto inicial de trazado**:
   - $L_1$ refleja la escala elíptica global.
   - $L_2$ mide elongación / simetría bilateral.
   - $L_3, L_4, \dots$ cuantifican asimetrías de tres, cuatro o más lóbulos (blebs, pseudópodos, morfología compleja).
3. **Integración con ML clásico:** añadir $L_1, \dots, L_K$ a la tabla de `regionprops` genera un vector de tamaño fijo listo para **PCA, UMAP, clustering o GBDTs**, preservando información morfológica que los escalares simples pierden.

> **Para añadir una figura real anonimizada:** el repositorio incluye [`scripts/render_real_cellpose_example.py`](../../scripts/render_real_cellpose_example.py), que recibe un archivo `*_seg.npy` de Cellpose o un par `--image` + `--mask`, ejecuta QC de bordes y restos, calcula variables morfológicas y armónicos radiales de Fourier, genera una figura de 3 paneles e imprime una tabla Markdown lista para insertar aquí.

---

## 4. Control de calidad y normalización por lámina

1. **Eliminar células en el borde (`touches_border`):** tienen área y forma truncadas.
2. **Filtrar restos (*debris*):** `area < area_minima`.
3. **Detectar *doublets* fusionados:** área excesiva o `solidity` baja.
4. **Revisar conteo por campo (FOV):** un campo con 3 células frente a 180 en sus vecinos suele indicar desenfoque.
5. **Normalización robusta por lámina (o pozos control DMSO):**
   $$x_{\text{norm}} = \frac{x - \operatorname{median}_{\text{slide}}(x)}{1.4826 \cdot \operatorname{MAD}_{\text{slide}}(x)}$$
   Evita que la deriva de láser o tinción domine la clasificación.

---

## 5. El error más grave: fuga por lámina y pseudorreplicación

### 5.1 Por qué un split aleatorio por célula engaña
Si mezclas células de la misma lámina entre train y test, el modelo aprende la **iluminación de la lámina** en lugar de la biología y colapsa en láminas nuevas. Usa siempre **`StratifiedGroupKFold(groups=slide_id)`**:

```python
from sklearn.model_selection import StratifiedGroupKFold

cv = StratifiedGroupKFold(n_splits=4)
for fold, (train_idx, val_idx) in enumerate(cv.split(X, y, groups=df["slide_id"])):
    ...
```

### 5.2 Pseudorreplicación estadística
5,000 células de 3 ratones tratados y 5,000 de 3 controles **no** son $n = 10{,}000$ muestras independientes; tu tamaño biológico es **$n = 3$ vs. $3$**. Agrega por réplica biológica o ajusta un modelo mixto jerárquico antes de reportar p-values.

---

## 6. Cuatro enfoques de modelado sobre salidas de Cellpose

| Enfoque | Pregunta | Punto de partida |
| :--- | :--- | :--- |
| **Fenotipado supervisado** | ¿Qué estado tiene cada célula? | `Pipeline` + Logística → `HistGradientBoosting`, PR-AUC, calibración |
| **Perfilado no supervisado** | ¿Existen subpoblaciones inesperadas? | `StandardScaler` → PCA → DBSCAN/HDBSCAN/GMM + Isolation Forest |
| **Modelado espacial** | ¿Cómo influye el vecindario tisular? | `cKDTree` / grafo Delaunay + ablación con GBDT → GNNs |
| **Tracking temporal** | Velocidad, persistencia, divisiones | Vincular máscaras cuadro a cuadro (Hungarian / `btrack` / TrackMate) |

**¿Cuándo pasar a *embeddings* visuales profundos (DINOv2/ViT)?** Empieza siempre con `regionprops` + GBDTs (interpretables, rápidos y seguros en muestras pequeñas). Añade embeddings de recortes celulares solo si prueban una mejora honesta sobre **láminas no vistas**.

---

## 7. Laboratorio 07 ejecutable

```bash
MPLBACKEND=Agg python src/lab07_cellpose_single_cell_modeling.py
```

[`src/lab07_cellpose_single_cell_modeling.py`](../../src/lab07_cellpose_single_cell_modeling.py) simula 8 láminas con deriva de iluminación no monótona, filtra 40 artefactos de borde/restos y demuestra cómo el split aleatorio engaña (`ROC-AUC = 0.920`) mientras la validación honesta por lámina cae a `0.791` con intensidades crudas y sube a `0.969` (`PR-AUC = 0.961`) tras normalización robusta MAD.

![Modelado de células individuales desde máscaras tipo Cellpose](../../outputs/lab07_cellpose_cell_modeling.png)

---

## 8. Ejercicios y lista de verificación

1. Añade un *doublet* sintético (dos elipses superpuestas) y fíltralo por `solidity`.
2. Quita `nn_dist` y mide el efecto cuando el fenotipo depende del contacto entre vecinos.
3. Compara un t-test ingenuo por célula frente a uno honesto agregado por lámina (`n = 8`).

- [ ] Mantengo `masks` con IDs enteros y extraigo variables en unidades físicas.
- [ ] Filtro bordes, restos y *doublets* antes de entrenar.
- [ ] Valido siempre con `StratifiedGroupKFold` por lámina/donante y evito pseudorreplicación.
- [ ] Sé decidir cuándo bastan `regionprops` + GBDT y cuándo evaluar embeddings visuales.

---

[← Módulo 09: MLOps y portafolio](09_mlops_projects_and_career_roadmap.md) | [Portada](../../README.es.md) | [Siguiente: Guía — VMs y Google Colab →](11_cloud_vms_and_google_colab.md) | [English](../10_case_study_cellpose_cell_modeling.md)
