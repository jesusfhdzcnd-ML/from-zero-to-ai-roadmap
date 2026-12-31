[← Case Study: Cellpose Single-Cell Modeling](10_case_study_cellpose_cell_modeling.md) | [README](../README.md) | [Curated Resources →](../RESOURCES.md) | [Español](es/11_cloud_vms_and_google_colab.md)

# Practical Guide: Managing Virtual Machines & Google Colab (Free & Google AI Pro)

> **Why this matters:** Eventually your laptop runs out of RAM, lacks a CUDA GPU, or takes 12 hours to run a training job that takes 6 minutes in the cloud. Understanding how **virtual machines (VMs)** work — especially **Google Colab** runtimes and **Google AI Pro** compute units — lets you train models faster, avoid losing hours of work, and stop burning credits on idle GPUs.

---

## 1. What Is a Virtual Machine (VM) in Plain English?

When you open a Google Colab notebook, your code does **not** run on your laptop. Your browser is simply a remote control connected to a **virtual Linux computer (VM)** sitting inside a Google data center.

Every VM gives you four separate resources — confuse them and you will hit frustrating crashes:

| Resource | What It Stores | What Breaks When It Runs Out |
| :--- | :--- | :--- |
| **vCPU (cores)** | Runs Python, Pandas, data loading, augmentations | Slow preprocessing; starves your GPU |
| **System RAM** | Loaded DataFrames, NumPy arrays, Python objects | Silent crash: *"Your session crashed after using all available RAM"* |
| **GPU VRAM** | Neural network weights, activations, current batch | `CUDA out of memory` (`OOM`) |
| **Local Disk (`/content`)** | Temporary SSD files inside the VM | Slow writes / `No space left on device` — **wiped on disconnect!** |

```mermaid
flowchart LR
    U["Your Laptop<br/>(Browser / Terminal)"] <-->|"Code & outputs"| VM["Ephemeral Colab Linux VM<br/>vCPU + System RAM + GPU/VRAM<br/>Fast temporary SSD: /content"]
    VM <-->|"Mount / Copy zip ONCE"| D["Google Drive<br/>Durable datasets & checkpoints"]
    VM <-->|"git clone / pull / push"| G["GitHub<br/>Versioned code (.py / .ipynb)"]
    VM <-->|"Optional CLI / API"| C["Cloud Storage (GCS / HF Hub)<br/>Large datasets & artifacts"]
```

> **The single most important rule of VMs:** Treat the Colab VM as **disposable**. Keep your **code in GitHub**, your **datasets and checkpoints in durable storage (Google Drive / Cloud Storage)**, and only stage working copies onto `/content` for speed.

---

## 2. Google Colab & Google AI Pro: Runtimes, GPUs & Compute Units

### 2.1 How Google AI Pro Integrates with Colab

If you have a **Google AI Pro** subscription, you receive bundled monthly **Colab Compute Units (CCUs)** — plus paid runtime perks over the free tier:

- **Priority access to faster GPUs** (e.g., L4 and A100, subject to regional availability) instead of waiting on free-tier T4 capacity walls.
- **High-RAM VM options** for large tabular datasets, embeddings, or multi-channel microscopy stacks (like Cellpose).
- **Integrated Colab Terminal** directly inside the browser (essential Linux workflow!).
- **Expanded Gemini coding assistance** inline inside notebooks.
- **Extended / background execution options** (depending on your exact plan tier and remaining CCU balance).

> **Important note on quotas & rates:** Monthly unit allocations, expiration windows (commonly ~90 days), and exact hourly burn rates can change over time and fluctuate with hardware demand. **Always check the live numbers** inside Colab's top-right **Resources** panel (click the RAM/Disk bar) to see your remaining CCU balance and current **compute units per hour** rate.

### 2.2 Choosing the Right Hardware Runtime

To switch hardware: **Runtime → Change runtime type**. Never rent a sports car to drive down the driveway!

| Hardware Accelerator | Typical VRAM / Role | Ideal Workloads | Cost Mindset |
| :--- | :--- | :--- | :--- |
| **CPU** (Standard) | No GPU | Python/SQL practice, Pandas EDA, `scikit-learn`, downloading/cleaning data, **debugging loops** | Minimal / lowest burn — **always start here!** |
| **CPU + High-RAM** | Extra system RAM | Huge CSV/Parquet merges, feature engineering, loading big microscopy stacks into memory | Moderate; use only when RAM crashes |
| **NVIDIA T4** | ~16 GB VRAM | PyTorch learning, small CNNs, **Cellpose 2D inference**, embeddings, lightweight fine-tuning | Lowest GPU burn — best daily workhorse |
| **NVIDIA L4** | ~22–24 GB VRAM | Larger vision models, **Cellpose 3D / fine-tuning**, diffusion inference, 7B–8B QLoRA | Sweet-spot balance of speed & CCU cost |
| **NVIDIA A100** | 40 GB / 80 GB VRAM | Serious deep learning training, large batches, mid-sized LLMs, multi-epoch vision runs | **High burn rate** — verify everything first! |
| **TPU** | High matrix throughput | JAX / Flax / PyTorch XLA workloads specifically written for TPUs | Niche; skip unless your code supports XLA |

### 2.3 The 4-Step Compute-Unit Saving Workflow

If you do this every time, your monthly Google AI Pro Compute Units will last **5×–10× longer**:

1. **Write & debug on CPU (0 GPU burn):** Fix syntax errors, DataFrame joins, file paths, and shapes without attaching a paid GPU.
2. **Smoke-test on T4:** Run **1 batch and 1 epoch** on a tiny subset (e.g., 100 rows or 5 images) to confirm the training loop, loss curve, and Drive checkpoint saving work end-to-end.
3. **Scale up to L4 or A100 only for the real run:** Keep batch size and mixed precision (`bf16` on L4/A100, `fp16` on T4) tuned so the GPU is actually saturated.
4. **Terminate immediately when done:** Click **Runtime → Disconnect and delete runtime** (or call `runtime.unassign()` automatically — see Section 5.3). *Leaving an idle paid GPU connected silently drains your CCU balance!*

---

## 3. Inspecting & Monitoring Your Colab Linux VM

Make the cell below the **first diagnostic cell** in every GPU notebook so you know *exactly* what VM Google assigned you:

```python
# Inspect OS, CPU, RAM, disk, and GPU on your Colab VM
!uname -a
!lscpu | grep -E "Model name|CPU\(s\):"
!free -h
!df -h /content
!nvidia-smi

import os
print(f"\nPython logical CPUs: {os.cpu_count()}")
try:
    import torch
    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} | VRAM: {props.total_memory / 1e9:.1f} GB")
except ImportError:
    print("PyTorch not installed in this runtime.")
```

### How to Read `nvidia-smi` Like a Pro

Focus on two numbers in the bottom process table / summary row:

- **Memory-Usage** (e.g., `11420MiB / 23034MiB`): How much GPU VRAM your model + batch occupy. If you hit `OOM`, lower `batch_size`, use gradient accumulation, or enable mixed precision (`torch.amp.autocast`).
- **GPU-Util %** (e.g., `94%` vs. `4%`): How hard the GPU cores are actually working.
  - **`70%–100%`:** Healthy! You are compute-bound and getting your money's worth.
  - **`0%–15%` while Memory is allocated:** **Your GPU is starving!** Almost always caused by slow I/O (reading thousands of individual files directly from Google Drive instead of `/content`), too few `DataLoader` workers, or heavy CPU augmentation bottlenecks.

### Notebook Magics vs. Integrated Terminal vs. Local CLI

| Interface | When to Use It | Example |
| :--- | :--- | :--- |
| **`!` single-line shell** | Quick one-off inspection | `!nvidia-smi` or `!ls -lh /content` |
| **`%%bash` cell magic** | Multi-line shell script (note: each cell runs in a fresh subshell) | Creating dirs, unpacking archives, cloning repos |
| **`%cd` / `%pip` magics** | Changes **Python kernel state** persistently (always prefer over `!cd` / `!pip`!) | `%cd /content/repo`, `%pip install -q ...` |
| **Colab Terminal** *(paid tiers)* | Interactive monitoring (`watch -n 1 nvidia-smi`, `htop`), Git workflows, editing scripts | Click the **Terminal** icon in the bottom-left bar |
| **Colab CLI (`google-colab-cli`)** | Provisioning and running scripts on remote Colab GPUs straight from your local terminal | `colab new --gpu T4`, `colab exec -f train.py` |

> **Classic trap:** `!cd /content/repo` does **not** change your notebook's working directory (it runs in a temporary subshell and exits). Always use **`%cd /content/repo`**.

---

## 4. Surviving Ephemeral Storage: `/content` vs. Google Drive vs. GitHub

The **#1 beginner tragedy** in cloud ML is running a 4-hour training loop, closing the laptop lid, returning to a fresh VM, and discovering **everything saved in `/content` vanished**.

### The Golden Storage Pattern: *Copy Local, Checkpoint Durable*

| Location | Speed | Survives Disconnect? | What Belongs Here |
| :--- | :--- | :--- | :--- |
| `/content/` (VM local SSD) | **Very Fast** | **No — wiped!** | Unpacked dataset copy, cloned Git repo, temporary scratch files |
| `/content/drive/MyDrive/...` | **Slow for many small files** (network FUSE) | **Yes** | `.zip`/`.tar.gz` dataset archive, **per-epoch checkpoints**, CSV logs, final plots/models |
| **GitHub** | Fast clone | **Yes (versioned!)** | All `.py` source code, cleaned notebooks, `requirements.txt`, `README.md` |

> **Why never read 20,000 tiny PNGs/TIFFs straight from Google Drive?** Network latency kills training throughput — your A100 sits at `3%` utilization waiting for Drive! Copy **one `.tar.gz` or `.zip` archive** to `/content` and extract it once to local SSD. It takes 30 seconds and makes every training epoch **10×–30× faster**.

### Ready-to-Use Safe Setup & Checkpoint Snippet

```python
from pathlib import Path
import shutil
import subprocess

from google.colab import drive

# 1. Mount durable Google Drive
drive.mount("/content/drive", force_remount=False)

PROJECT_DRIVE = Path("/content/drive/MyDrive/ml_projects/cell_classifier")
ARCHIVE_DRIVE = PROJECT_DRIVE / "data" / "dataset.tar.gz"
CKPT_DRIVE = PROJECT_DRIVE / "checkpoints"
CKPT_DRIVE.mkdir(parents=True, exist_ok=True)

# 2. Stage dataset ONCE from Drive -> fast local SSD (/content)
LOCAL_DATA = Path("/content/data")
if not LOCAL_DATA.exists() and ARCHIVE_DRIVE.exists():
    LOCAL_DATA.mkdir(parents=True, exist_ok=True)
    local_archive = Path("/content/dataset.tar.gz")
    shutil.copy2(ARCHIVE_DRIVE, local_archive)
    subprocess.run(["tar", "-xzf", str(local_archive), "-C", str(LOCAL_DATA)], check=True)
    local_archive.unlink()  # free local disk space immediately
    print("Dataset staged to fast local SSD:", LOCAL_DATA)

# 3. Always save checkpoints & final weights to CKPT_DRIVE (survives VM loss!)
print("Save checkpoints here:", CKPT_DRIVE)
```

---

## 5. Reproducible Environments, Secrets & Unattended Runs

### 5.1 Clean Package Management with `%pip`

Colab ships with popular libraries preinstalled (`torch`, `numpy`, `pandas`, `scikit-learn`), so **check before blindly reinstalling** everything — upgrading core packages like `numpy` or `torch` unnecessarily wastes time and can break C-extensions.

```python
# Always use %pip (installs into the ACTIVE kernel environment), not !pip
%pip install -q "optuna>=3.6" "albumentations>=1.4"
```

If you install or upgrade a package that was already imported in your session, restart the runtime cleanly via **Runtime → Restart session** so Python loads the new binary cleanly.

### 5.2 Managing API Keys & Tokens Safely (Colab Secrets)

**Never paste API keys, Hugging Face tokens, or GitHub PATs inside a notebook cell** — especially if you share or push the notebook to GitHub!

1. Click the **key icon (Secrets)** in Colab's left sidebar.
2. Add a secret (e.g., `HF_TOKEN` or `WANDB_API_KEY`) and toggle **Notebook access** ON.
3. Read it safely in Python:

```python
from google.colab import userdata

hf_token = userdata.get("HF_TOKEN")
assert hf_token is not None, "Set HF_TOKEN in Colab Secrets (left sidebar key icon)."
# Use hf_token without ever printing it!
```

### 5.3 Background Execution & Auto-Shutdown (Save Your Units!)

- **Background execution** (tier-dependent on paid plans with positive CCUs) lets an **actively running** notebook keep executing even if you close your browser tab. Long idle gaps still disconnect the VM.
- **Always add an automatic kill-switch** at the end of long overnight training runs so the VM releases itself the instant training finishes *or* crashes with an exception:

```python
from google.colab import runtime

try:
    # Replace with your actual training function (saving checkpoints to Drive!)
    run_full_training(save_dir=str(CKPT_DRIVE))
finally:
    # Guarantees the VM shuts down and stops burning Compute Units!
    runtime.unassign()
```

> **Pro tip:** Before wrapping with `runtime.unassign()`, confirm your final metrics, plots, and model weights are saved inside **Google Drive** (not `/content`) and wait a couple of seconds (`drive.flush_and_unmount()`) so Drive finishes syncing before the VM powers off!

```python
from google.colab import drive, runtime

try:
    run_full_training(save_dir=str(CKPT_DRIVE))
    drive.flush_and_unmount()
finally:
    runtime.unassign()
```

---

## 6. Graduating Beyond Colab: Standalone Cloud VMs

Colab is unbeatable for learning, prototyping, and medium runs. When you need **persistent multi-terabyte disks, custom Docker containers, multi-GPU nodes, or 24/7 API servers**, you graduate to standalone cloud VMs (Google Cloud Compute Engine / Vertex AI Workbench, AWS EC2, RunPod, Lambda Labs).

The great news: **every skill transfers 1-to-1**. Learn just **4 Linux VM commands** and you can operate any cloud server on Earth:

| Concept | In Google Colab | On a Standalone Cloud Linux VM |
| :--- | :--- | :--- |
| **Connect** | Open browser tab | `ssh -i ~/.ssh/key user@<VM_IP>` |
| **Keep training alive on disconnect** | Background execution | **`tmux new -s train`** (detach with `Ctrl+B`, then `D`; reattach with `tmux attach -t train`) |
| **Transfer files / checkpoints** | Mount Google Drive | `rsync -avz --progress local_dir/ user@<VM_IP>:~/remote_dir/` |
| **Monitor CPU / RAM / GPU** | Top-right Resources + `!nvidia-smi` | `htop` and `watch -n 1 nvidia-smi` |
| **Stop billing** | Disconnect & delete runtime / `runtime.unassign()` | Stop/terminate instance in cloud console (or `sudo shutdown -h now` if configured to stop billing) |

> **Billing reality check on standalone clouds:** Always check whether a VM's **"Stop"** state stops billing for the GPU/CPU while *still* charging a few dollars per month for persistent SSD disks. Never forget running instances!

---

## 7. Hands-On Exercises

1. **VM Hardware Audit:** Open a fresh Colab notebook on **CPU** and run the inspection cell from Section 3. Switch to **T4 GPU** and re-run it — record the exact differences in CPU cores, RAM, VRAM, and live CCU burn rate from the Resources panel.
2. **Drive vs. Local SSD Benchmark:** Create a folder of 500 small synthetic `.npy` files (100 KB each) on Google Drive, pack them into a `.tar.gz`, and time reading all 500 directly from Drive vs. copying the archive once to `/content`, extracting, and reading from local SSD.
3. **Resumable Training Loop:** Write a tiny PyTorch or NumPy training loop saving `{epoch, weights, loss_history}` to Google Drive after every epoch. Manually click **Runtime → Restart session**, re-run, and prove it resumes cleanly from the last saved epoch instead of epoch 0!
4. **Secret Handling Drill:** Store a dummy string `MY_DEMO_SECRET` in Colab Secrets, read it via `userdata.get(...)`, and confirm no secret literal appears anywhere in your `.ipynb` JSON when saved.
5. **Safe Auto-Shutdown Test:** Run a 5-second dummy script wrapped in `try ... finally: drive.flush_and_unmount(); runtime.unassign()` and watch Colab release the VM cleanly right after writing a log file to Drive.

---

## Mastery Checklist

- [ ] I can explain the difference between vCPU, System RAM, GPU VRAM, and ephemeral `/content` disk.
- [ ] I know how Google AI Pro Compute Units work, check live burn rates in the Resources panel, and always debug on CPU before attaching a GPU.
- [ ] I can read `nvidia-smi` and diagnose GPU starvation (`0%–15%` utilization) vs. `OOM` memory crashes.
- [ ] I follow the *Copy Local, Checkpoint Durable* rule (code in GitHub, archives/checkpoints in Drive, unpacked working data in `/content`).
- [ ] I use `%pip`, Colab Secrets (`userdata.get`), and `try ... finally: runtime.unassign()` for safe unattended runs.
- [ ] I recognize the 4 core Linux commands (`ssh`, `tmux`, `rsync`, `watch -n 1 nvidia-smi`) needed to graduate to standalone cloud VMs.

---

[← Case Study: Cellpose Single-Cell Modeling](10_case_study_cellpose_cell_modeling.md) | [README](../README.md) | [Curated Resources →](../RESOURCES.md) | [Español](es/11_cloud_vms_and_google_colab.md)
