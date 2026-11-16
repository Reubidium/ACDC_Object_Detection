# Train on Azure Machine Learning

Use this when the local Quadro P4000 is too slow for the full ACDC + BDD100K export
(`data/ACDC_BDD_FULL_YOLO`, about 32.6k train images). Visual Studio Enterprise usually
gives you monthly Azure credit; the training itself runs in [Azure Machine Learning](https://ml.azure.com).

## 1. Portal checklist (do this first)

Open [ml.azure.com](https://ml.azure.com) and sign in with the same Microsoft account as your
Visual Studio Enterprise license.

### Workspace
1. Top left: pick a **subscription** and a **workspace**, or create one (Create new → Workspace).
2. Write down:
   - subscription name
   - resource group
   - workspace name
   - region (for example `eastus`)

If you already have “an ML project”, that usually *is* the workspace.

### Compute (GPU)
1. Left menu → **Compute** → **Compute clusters**.
2. If a GPU cluster already exists, note its **name** (you will put it in `job.yml`).
3. If none exists, create one:
   - **Create** → Compute cluster
   - Virtual machine type: **GPU**
   - Recommended starter size: **Standard_NC6s_v3** (1× V100, 16 GB) or **Standard_NC4as_T4_v3** (T4)
   - Min nodes: **0** (scales to zero when idle, so it stops billing when idle)
   - Max nodes: **1**
   - Name example: `gpu-cluster`
4. Idle with min nodes 0 is cheap; a running GPU node uses your Azure credit quickly. Stop or delete the
   cluster when you are done for the day if you set min nodes > 0.

### Data
1. Left menu → **Data** → **Data assets**.
2. You need the exported folder `data/ACDC_BDD_FULL_YOLO` (about 19 GB) uploaded once.
3. Easiest first upload (portal):
   - Data → Create → From local files
   - Type: **Folder**
   - Name: `acdc-bdd-full-yolo`
   - Upload `D:\ACDC_Object_Detection\data\ACDC_BDD_FULL_YOLO` (must contain `ACDC.yaml` and `images/`, `labels/`)
4. Large uploads through the browser can be flaky. Prefer the Azure CLI upload in section 3 if the portal stalls.

You do **not** need to upload raw `data/ACDC` or `data/bdd100k` for training. The exported YOLO folder is enough.

## 2. Install tools on this PC (once)

Azure CLI is not installed yet. In an elevated PowerShell:

```powershell
winget install -e --id Microsoft.AzureCLI
```

Close and reopen the terminal, then:

```powershell
az login
az extension add -n ml
az account show
az ml workspace list -o table
```

`az ml workspace list` prints the workspaces your account can see. Pick the one you use in the portal.

## 3. Register the environment and the dataset

From the repo root (`D:\ACDC_Object_Detection`), set your names:

```powershell
$rg = "REPLACE_RESOURCE_GROUP"
$ws = "REPLACE_WORKSPACE_NAME"
```

Create the training environment (PyTorch GPU image + this project's packages):

```powershell
az ml environment create --file azure/environment.yml --resource-group $rg --workspace-name $ws
```

Upload the full export as a data asset (one-time, ~19 GB; can take a while).

**Preferred on this PC (no Azure CLI required):** a browser login opens, then the SDK uploads the folder:

```powershell
.\.venv\Scripts\Activate.ps1
python azure/upload_data.py --workspace YOUR_WORKSPACE_NAME --resource-group my-ml-project
```

**Or with Azure CLI**, if you install it later:

```powershell
az ml data create --name acdc-bdd-full-yolo --version 1 --type uri_folder `
  --path data/ACDC_BDD_FULL_YOLO --resource-group $rg --workspace-name $ws
```

## 4. Fill in `azure/job.yml`

Edit these two lines:

```yaml
compute: azureml:gpu-cluster          # your Compute cluster name
# and under inputs.dataset:
path: azureml:acdc-bdd-full-yolo@latest
```

The default command is a **3-epoch smoke test** at image size 960. For a real run later, change
`--epochs 3` to `--epochs 100` (or remove the override so the YAML's 100 is used) and update
`display_name`.

`configs/vit_baseline.yaml` already has `cache: false`, which is required for this dataset size.

## 5. Submit the job

```powershell
az ml job create --file azure/job.yml --resource-group $rg --workspace-name $ws
```

The CLI prints a studio URL. Open it to watch logs. When the job finishes, download the `runs`
output (the job mounts it as `${{outputs.runs}}`) from the job page → Outputs + logs, or:

```powershell
az ml job download --name <job-name> --resource-group $rg --workspace-name $ws --download-path downloads
```

Then evaluate locally:

```powershell
python -m src.evaluate downloads/<...>/runs/rtdetr/<timestamp>
```

## Cost tips (Visual Studio Enterprise credit)

- Prefer **min nodes = 0** so the GPU turns off when idle.
- Start with the **3-epoch** job to prove the pipeline before a 100-epoch run.
- Delete unused compute clusters when you are finished.
- Region matters: create the workspace and the cluster in the same region as the data.

## What this repo already prepared

| File | Role |
|---|---|
| `azure/environment.yml` | GPU environment (curated PyTorch 2.8 + CUDA 12.6 image) |
| `azure/conda.yml` | Extra pip packages installed into that environment |
| `azure/job.yml` | Command job: train RT-DETR, copy `runs/` to Azure ML outputs |
| `azure/README.md` | This guide |

## If something is missing in the portal

| You see… | Do this |
|---|---|
| No workspace | Create one under your VS Enterprise subscription |
| No compute | Create a GPU compute cluster (section 1) |
| No data asset | Upload `data/ACDC_BDD_FULL_YOLO` (section 3) |
| Job fails on import / CUDA | Confirm the cluster is a **GPU** SKU and the environment create succeeded |
| Job OOM | Lower `--image-size` to 640, or pick a larger GPU SKU |

Reply with your **workspace name**, whether a **GPU compute** already exists (and its name), and whether the **data upload** is done. I can then fill in `job.yml` and give you the exact submit command.
