[← Caso de estudio: Cellpose](10_case_study_cellpose_cell_modeling.md) | [Portada](../../README.es.md) | [Recursos →](../../RESOURCES.es.md) | [English](../11_cloud_vms_and_google_colab.md)

# Guía práctica: máquinas virtuales y Google Colab (Free y Google AI Pro)

Tarde o temprano tu laptop se queda corta de RAM, no tiene GPU CUDA o tarda horas en entrenar algo que corre en minutos en la nube. Entender cómo operan las **máquinas virtuales (VMs)** en **Google Colab** (especialmente con **Google AI Pro**) evita perder trabajo y evita gastar créditos en GPUs inactivas.

---

## 1. Qué es una máquina virtual (VM)

Al abrir un notebook en Colab, tu código no corre en tu equipo local: tu navegador actúa como control remoto de una **computadora Linux virtual** en un centro de datos con cuatro recursos distintos:

| Recurso | Qué almacena | Qué falla al agotarse |
| :--- | :--- | :--- |
| **vCPU** | Python, Pandas, carga y aumento de datos | Preprocesamiento lento; GPU esperando |
| **RAM de sistema** | DataFrames, arrays NumPy, objetos Python | Reinicio abrupto por falta de RAM |
| **VRAM de GPU** | Pesos, activaciones y lote actual (*batch*) | `CUDA out of memory` (`OOM`) |
| **Disco local (`/content`)** | Archivos temporales en SSD | Llenado de disco — **se borra al desconectar** |

```mermaid
flowchart LR
    U["Tu laptop<br/>(Navegador / Terminal)"] <-->|"Código y salidas"| VM["VM Linux efímera de Colab<br/>vCPU + RAM + GPU/VRAM<br/>SSD temporal: /content"]
    VM <-->|"Montar / copiar archivo una vez"| D["Google Drive<br/>Datasets y checkpoints"]
    VM <-->|"git clone / pull / push"| G["GitHub<br/>Código versionado"]
    VM <-->|"CLI / API opcional"| C["Cloud Storage / HF Hub<br/>Datasets grandes"]
```

**Regla central:** trata la VM de Colab como desechable. Código en **GitHub**, datos y *checkpoints* en **Google Drive**, y copias de trabajo descomprimidas en **`/content`**.

---

## 2. Google Colab y Google AI Pro: GPUs y Compute Units

Una suscripción a **Google AI Pro** incluye **Colab Compute Units (CCUs)** mensuales y ventajas sobre el plan gratuito:
- Acceso prioritario a GPUs más rápidas (como **L4** y **A100**, sujeto a disponibilidad regional).
- Opciones de **High-RAM** para tablas grandes o pilas de microscopía (como Cellpose).
- **Terminal Linux integrada** en el navegador.
- Mayor cuota de asistencia con **Gemini** dentro del notebook.
- Ejecución prolongada / en segundo plano según nivel exacto y saldo disponible.

*Nota:* la asignación mensual, vigencia (comúnmente ~90 días) y tasa de consumo por hora varían según plan y demanda. Revisa siempre el panel **Resources** (arriba a la derecha en Colab) para ver tu saldo real y el consumo por hora.

### Elección de hardware (`Runtime → Change runtime type`)

| Acelerador | Rol / VRAM típica | Uso recomendado | Criterio de gasto |
| :--- | :--- | :--- | :--- |
| **CPU** | Sin GPU | Python/SQL, EDA, `scikit-learn`, depuración | Mínimo — empieza siempre aquí |
| **CPU + High-RAM** | RAM extendida | Merges grandes, ingeniería de variables, stacks pesados | Moderado |
| **NVIDIA T4** | ~16 GB VRAM | PyTorch, CNNs ligeras, Cellpose 2D, embeddings | Consumo bajo — caballo de batalla |
| **NVIDIA L4** | ~22–24 GB VRAM | Visión mediana, Cellpose 3D, QLoRA 7B–8B | Equilibrio velocidad / unidades |
| **NVIDIA A100** | 40 / 80 GB VRAM | Entrenamientos pesados, lotes grandes, LLMs medianos | Consumo alto — úsala solo con código probado |
| **TPU** | Alto rendimiento matricial | JAX / Flax / PyTorch XLA | Específica |

### Flujo en 4 pasos para ahorrar unidades

1. **Programa y depura en CPU.**
2. **Prueba 1 lote y 1 época en T4** verificando que los *checkpoints* se guarden en Drive.
3. **Escala a L4 o A100 solo para la corrida real.**
4. **Desconecta y elimina el runtime al terminar** (o usa apagado automático en código).

---

## 3. Inspeccionar y monitorear la VM

```python
!uname -a
!lscpu | grep -E "Model name|CPU\(s\):"
!free -h
!df -h /content
!nvidia-smi

import os
print(f"\nCPUs lógicas: {os.cpu_count()}")
try:
    import torch
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} | VRAM: {props.total_memory / 1e9:.1f} GB")
except ImportError:
    print("PyTorch no instalado en este runtime.")
```

Cómo leer `nvidia-smi`:
- **Memory-Usage:** VRAM ocupada. Si hay `OOM`, reduce `batch_size`, acumula gradientes o usa precisión mixta (`bf16`/`fp16`).
- **GPU-Util %:** `70%–100%` indica buen aprovechamiento. Si hay memoria ocupada pero `GPU-Util` ronda `0%–15%`, tu GPU está esperando datos (casi siempre por leer miles de archivos pequeños directo desde Google Drive en vez de `/content`).

Usa `%cd` y `%pip` (afectan al kernel activo) en lugar de `!cd` o `!pip`. En planes de pago también tienes la **Terminal** integrada (abajo a la izquierda) y la herramienta **`google-colab-cli`** para lanzar sesiones desde tu terminal local (`colab new --gpu T4`, `colab exec -f train.py`).

---

## 4. Almacenamiento efímero: *copia local, checkpoint durable*

Leer 20,000 imágenes sueltas desde Drive es muy lento por latencia de red FUSE. Copia **un solo archivo comprimido** a `/content`, descomprímelo ahí y guarda *checkpoints* de vuelta en Drive:

```python
from pathlib import Path
import shutil
import subprocess
from google.colab import drive

drive.mount("/content/drive", force_remount=False)

PROJECT_DRIVE = Path("/content/drive/MyDrive/ml_projects/cell_classifier")
ARCHIVE_DRIVE = PROJECT_DRIVE / "data" / "dataset.tar.gz"
CKPT_DRIVE = PROJECT_DRIVE / "checkpoints"
CKPT_DRIVE.mkdir(parents=True, exist_ok=True)

LOCAL_DATA = Path("/content/data")
if not LOCAL_DATA.exists() and ARCHIVE_DRIVE.exists():
    LOCAL_DATA.mkdir(parents=True, exist_ok=True)
    local_archive = Path("/content/dataset.tar.gz")
    shutil.copy2(ARCHIVE_DRIVE, local_archive)
    subprocess.run(["tar", "-xzf", str(local_archive), "-C", str(LOCAL_DATA)], check=True)
    local_archive.unlink()
```

---

## 5. Dependencias, secretos y apagado automático

- Instala solo lo que falte con `%pip install -q "paquete>=version"`. Si actualizas una librería ya importada, reinicia la sesión.
- **Nunca pegues llaves de API ni tokens en celdas.** Guárdalos en **Secrets** (ícono de llave en la barra izquierda) y léelos así:

```python
from google.colab import userdata

hf_token = userdata.get("HF_TOKEN")
assert hf_token is not None, "Configura HF_TOKEN en Colab Secrets."
```

- En entrenamientos largos, protege tu saldo con apagado automático incluso si el script falla:

```python
from google.colab import drive, runtime

try:
    run_full_training(save_dir=str(CKPT_DRIVE))
    drive.flush_and_unmount()
finally:
    runtime.unassign()
```

---

## 6. Dar el salto a VMs Linux independientes

Cuando necesites discos de terabytes, Docker personalizado o servidores 24/7 (Compute Engine, Vertex AI, AWS EC2, RunPod), los mismos conceptos se traducen en cuatro comandos Linux:

| En Google Colab | En una VM Linux independiente |
| :--- | :--- |
| Abrir pestaña del navegador | `ssh -i ~/.ssh/key user@<VM_IP>` |
| Ejecución en segundo plano | `tmux new -s train` (salir: `Ctrl+B`, `D`; volver: `tmux attach -t train`) |
| Montar Drive | `rsync -avz --progress local_dir/ user@<VM_IP>:~/remote_dir/` |
| Panel Resources + `!nvidia-smi` | `htop` y `watch -n 1 nvidia-smi` |

Revisa siempre en la nube si detener la VM pausa el cobro de GPU/CPU mientras sigue cobrando discos persistentes.

---

## 7. Ejercicios y lista de verificación

1. Corre la celda de diagnóstico primero en CPU y luego en T4; compara núcleos, RAM, VRAM y tasa de Compute Units.
2. Mide la diferencia entre leer 500 archivos `.npy` directo desde Drive frente a copiar un `.tar.gz` a `/content` y leer localmente.
3. Escribe un bucle mínimo que guarde `{epoch, pesos}` en Drive, reinicia la sesión y verifica que retoma en la última época.
4. Prueba `userdata.get(...)` con un valor ficticio y confirma que no queda escrito en el archivo `.ipynb`.

- [ ] Distingo vCPU, RAM, VRAM y disco efímero `/content`.
- [ ] Reviso mi consumo en el panel Resources y depuro en CPU antes de pedir GPU.
- [ ] Sé diagnosticar inanición de GPU (`0%–15%`) y errores `OOM` en `nvidia-smi`.
- [ ] Uso `%pip`, Colab Secrets y `try ... finally: runtime.unassign()`.
- [ ] Conozco `ssh`, `tmux`, `rsync` y `watch -n 1 nvidia-smi` para VMs independientes.

---

[← Caso de estudio: Cellpose](10_case_study_cellpose_cell_modeling.md) | [Portada](../../README.es.md) | [Recursos →](../../RESOURCES.es.md) | [English](../11_cloud_vms_and_google_colab.md)
