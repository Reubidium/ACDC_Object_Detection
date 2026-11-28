# Train on Azure Machine Learning

## 40,000-image BDD-to-ACDC job

The current two-stage workflow uses **40,000 selected official BDD training
images**, all **10,000 official BDD validation images**, then ACDC-only adaptation
(1,280 train / 320 validation / 406 held out). It keeps RT-DETRv2-R18, 960 pixels,
EMA, batch 4/effective 16, warmup plus cosine decay, and the current augmentations.
Maximum epochs are **20 BDD + 15 ACDC**, with early stopping. Dataset selection is
deterministic and recorded in `data/RTDETR_TWO_STAGE_40K/BDD/selection.json`.

From the repository root, prepare and check the upload folder:

```powershell
.\.venv\Scripts\python.exe -u -m src.prepare_two_stage
.\.venv\Scripts\python.exe -m src.two_stage --validate-only
```

The folder is already prepared on this PC. The raw 100,000-image BDD download
and the old pooled export are not needed for this job. Both stage folders,
their YAML files, labels, and JSON manifests must remain together.

For a fresh Azure run, use [two_stage_40k.yml](two_stage_40k.yml). Before submitting,
check that `compute: azureml:gpu-test` names your T4 cluster and
`environment: azureml:acdc-object-detection:1` names your registered environment.
The environment definition is [environment.yml](environment.yml); register it
if needed with `az ml environment create -f azure/environment.yml -g my-ml-project -w my-ml-workspace`.
After installing/signing into Azure CLI as described below, submit with:

```powershell
az ml job create --file azure/two_stage_40k.yml --resource-group my-ml-project --workspace-name my-ml-workspace
```

The dataset input's local path is relative to the job YAML. Submission uploads
`data/RTDETR_TWO_STAGE_40K` as a separate data input, then downloads it onto the
compute node before training. `.amlignore` excludes datasets and local runs from
the code snapshot. For repeated jobs, you can replace the dataset path with a
registered asset such as `azureml:bdd40k-acdc:1` after registering that same folder.
This job uses physical batch 4 directly; it does not run the old mixed-data benchmark.

**The Azure timeout is 48 hours.** Azure cancels at that limit even if training
has not finished; completing all 20+15 epochs within that time is not guaranteed.
Upload, queue, and environment preparation also affect the time until results
are available. The local job has epoch limits and no wall-clock timeout.

### Checkpoints and continuation

The `runs` output is mounted while training. Each completed training-and-validation
epoch copies model weights, optimizer/scheduler/scaler/EMA state, configuration,
and CSV into a new snapshot folder. A `COMPLETE.json` marker is written last.
The previous completed snapshots remain available during subsequent saves.
Canceling mid-epoch or mid-copy resumes from the latest valid completed snapshot;
the unfinished epoch is repeated. Before the first snapshot completes, there is
no saved epoch to resume. All snapshots are retained, using several GB over a run.

For continuation, copy [two_stage_40k_resume.yml](two_stage_40k_resume.yml) and set
`inputs.previous_run.path` to the old job's output:

```yaml
path: azureml://jobs/YOUR_PREVIOUS_JOB_NAME/outputs/runs
```

To continue the current local trial on Azure instead, use this value in your copy:

```yaml
path: ../outputs/bdd40k_to_acdc_20261128_004507
```

That directory must contain `pipeline.json` and at least one completed snapshot
to preserve training progress. Azure uploads it as a separate input. Keep the
dataset input unchanged: restore checks the original dataset selection. Then submit:

```powershell
az ml job create --file azure/two_stage_40k_resume.yml --resource-group my-ml-project --workspace-name my-ml-workspace
```

Resume rewrites Windows/Linux paths, preserves training state, and proceeds to
ACDC automatically after the BDD stage. It also republishes completed stages into
the new job's output so another continuation remains possible.

Azure references: [command job settings and timeout](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-job-command?view=azureml-api-2),
[data input/output modes](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-read-write-data-v2?view=azureml-api-2),
and [named job-output URI syntax](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-manage-models?view=azureml-api-2#job-output).

To restore downloaded Azure output locally:

```powershell
.\.venv\Scripts\python.exe -u -m src.two_stage --restore-from path/to/downloaded/runs --data-dir data/RTDETR_TWO_STAGE_40K --output-dir outputs/restored_bdd40k_run
```

Use a separate output folder when restoring. These files are prepared for later
submission; the 40k job has not been submitted to Azure. The sections below describe
the older pooled ACDC+BDD job (`azure/job.yml`) and general account/tool setup.

## Older pooled ACDC + BDD job

Use this when the local Quadro P4000 is too slow for the full ACDC + BDD100K export
(`data/ACDC_BDD_FULL_YOLO`, about 32.6k train images). Visual Studio Enterprise usually
gives you monthly Azure credit; the training itself runs in [Azure Machine Learning](https://ml.azure.com).

## 1. Portal checklist (do this first)

The current `azure/job.yml` benchmarks physical batches 4 and 8 on the GPU, then starts
plain RT-DETRv2-R18 at 960 using the faster successful batch (effective batch 16).
Both benchmark candidates are short training runs whose weights are discarded.
The full registered ACDC + BDD training asset is retained. ACDC validation selects
checkpoints every epoch; BDD validation runs every five epochs and is logged separately.
Benchmark results and completed training epochs are saved to the mounted `runs` output.
Submit a new job to use these changes; they do not modify an already-running Azure job.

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

The CLI prints a studio URL. Open it to watch logs. Each finished epoch is copied to the `runs`
output while training is still going, so canceling the job keeps that epoch. Download it from the
job page → Outputs + logs, or:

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
