# Capsule YOLO11 Label Studio Backend

This service wraps a capsule-specific YOLO11 OBB model as a Label Studio ML
backend. It produces pre-annotations for review and can export completed Label
Studio annotations into a YOLO OBB dataset for fine-tuning. After a successful
training run, `best.pt` is deployed atomically to `weights/capsule.pt`.

## Features

- Oriented bounding-box predictions for `capsule_defect` and `capsule_good`
- Batch pre-labeling through Label Studio
- Manual full-project training from **Settings > Model > Start Training**
- Deterministic train/validation dataset generation
- Atomic model deployment with local checkpoint history
- Persistent training status and Docker log monitoring

## Prerequisites

For the recommended Docker setup:

- Git and [Git LFS](https://git-lfs.com/)
- Docker Desktop, or Docker Engine with the Compose plugin
- A running Label Studio instance
- A Label Studio personal access, refresh, or legacy API token

The Docker image uses Python 3.11. CPU inference is supported by default.
Practical training at 1280 pixels generally requires an NVIDIA CUDA workstation.
CUDA use also requires an NVIDIA-compatible container image or PyTorch build,
the NVIDIA Container Toolkit, and GPU access in Docker; changing
`TRAIN_DEVICE` alone is not sufficient.

## Get the model and data

From a fresh checkout:

```console
git lfs install
git lfs pull
```

Confirm that `weights/capsule.pt` is a binary model file. If it is a short text
file beginning with `version https://git-lfs.github.com/spec/v1`, Git LFS has
not downloaded the model; run `git lfs pull` again.

The repository contains multiple versioned dataset snapshots under
`training/datasets/`. Dataset images and the deployed checkpoint use Git LFS.
YOLO label text and dataset YAML files use ordinary Git.

## Configure

Create a private environment file:

```powershell
Copy-Item .env.example .env
```

On Linux or macOS:

```console
cp .env.example .env
```

Edit `.env` and replace `LABEL_STUDIO_API_KEY` with a current token. Set
`LABEL_STUDIO_URL` to an address reachable from the backend container:

- Label Studio on a Windows or macOS host:
  `http://host.docker.internal:8080`
- Label Studio on another computer: its LAN or DNS address
- Label Studio in Docker: a shared Docker network address or service name

Keep `LABEL_STUDIO_API_KEY_TYPE=auto` unless a specific authentication type is
required. The backend will try JWT refresh, Personal Access Token (`Bearer`),
and legacy (`Token`) authentication as appropriate.

## Start with Docker

The cross-platform command is:

```console
docker compose up -d --build
docker compose logs -f capsule-yolo-backend
```

On Windows, the convenience script also starts a hidden monitor that opens a
progress window when training begins:

```powershell
.\start-backend.ps1 -Build
```

Use `.\start-backend.ps1` without `-Build` on later starts. Stop the service
with:

```console
docker compose down
```

## Connect Label Studio

1. Create a Label Studio project using [`label_config.xml`](label_config.xml).
2. Open **Settings > Model > Connect Model**.
3. Enter the backend URL, normally `http://localhost:9090` when Label Studio can
   reach services on the host.
4. Open **Settings > Annotation**, enable **Use predictions to prelabel tasks**,
   and select this model.
5. For tasks already imported, select them in Data Manager and choose
   **Actions > Retrieve predictions**.

The control names in the labeling config must remain `label` and `image` unless
`LABEL_STUDIO_FROM_NAME` and `LABEL_STUDIO_TO_NAME` are changed to match.
Every model label must exactly match an entry in `YOLO_CLASS_MAP`.

## Train from Label Studio

1. Finish and submit the capsule annotations to include in training.
2. Ensure every rectangle has exactly one label.
3. Confirm that `YOLO_CLASS_MAP` contains consecutive IDs starting at zero.
4. Open **Settings > Model**, open the connected model menu, and choose
   **Start Training**.
5. Follow progress with:

   ```console
   docker compose logs -f capsule-yolo-backend
   ```

The request returns immediately while training continues in the backend.
Current state is written to `training/status.json`. Exported datasets are kept
under `training/datasets/`, Ultralytics output is written to `training/runs/`,
and replaced deployed models are stored under `weights/archive/`.

Manual `START_TRAINING` is enabled by default. Automatic retraining after every
annotation is disabled because it can trigger expensive duplicate runs. Enable
`TRAIN_ON_ANNOTATION_EVENTS` only when that behavior is intentional.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `LABEL_STUDIO_URL` | none | Label Studio URL reachable from the backend. |
| `LABEL_STUDIO_API_KEY` | none | Label Studio token. Never commit it. |
| `LABEL_STUDIO_API_KEY_TYPE` | `auto` | Authentication strategy: `auto`, `bearer`, or `token`. |
| `MODEL_PATH` | `/app/weights/capsule.pt` | Deployed YOLO OBB checkpoint. |
| `MODEL_VERSION` | `capsule-yolo11` | Version reported to Label Studio. |
| `YOLO_CONFIDENCE` | `0.25` | Minimum prediction confidence. |
| `YOLO_IMAGE_SIZE` | `1024` | Inference image size. |
| `YOLO_DEVICE` | `cpu` | Inference device; use `0` for the first configured CUDA GPU. |
| `YOLO_CLASS_MAP` | `0:capsule_defect,1:capsule_good` | Consecutive class IDs and exact Label Studio values. |
| `YOLO_STRICT_CLASS_VALIDATION` | `false` | Reject checkpoints whose class metadata differs from the configured map. |
| `TRAINING_ENABLED` | `true` | Allow manual training requests. |
| `TRAIN_ON_ANNOTATION_EVENTS` | `false` | Retrain after annotation webhook events. |
| `TRAIN_BASE_MODEL` | `yolo11s-obb.pt` | Initial Ultralytics OBB checkpoint. |
| `TRAIN_CONTINUE_FROM_CURRENT` | `true` | Fine-tune the currently deployed checkpoint. |
| `TRAINING_DIR` | `/app/training` | Dataset, status, and run-artifact directory. |
| `TRAIN_EPOCHS` | `100` | Maximum epochs per run. |
| `TRAIN_IMAGE_SIZE` | `1280` | Training image size. |
| `TRAIN_BATCH` | `-1` | Automatic batch-size selection. |
| `TRAIN_PATIENCE` | `20` | Early-stopping patience. |
| `TRAIN_DEVICE` | `cpu` | Training device. |
| `TRAIN_WORKERS` | `0` | PyTorch data-loader workers. |
| `TRAIN_VAL_FRACTION` | `0.2` | Deterministic validation fraction. |
| `TRAIN_SEED` | `42` | Dataset-split and training seed. |
| `TRAIN_LABEL_ALIASES` | `capsule:capsule_defect` | Historical-to-current label mapping. |
| `LABEL_STUDIO_EXPORT_TIMEOUT` | `120` | Label Studio export request timeout in seconds. |
| `CONTAINER_SHM_SIZE` | `8gb` | Docker shared memory for PyTorch data loading. |

Unknown labels, non-consecutive IDs, rectangles with multiple labels, and
projects without matching regions fail training rather than silently producing
an invalid dataset.

## Local development

Docker is recommended for serving the backend. For tests or local debugging,
use Python 3.11 and Git:

```console
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Activate the environment before installing on shells that require activation:

- PowerShell: `.\.venv\Scripts\Activate.ps1`
- Linux/macOS: `source .venv/bin/activate`

To serve without Docker, export the settings required by your environment.
Local paths differ from the container defaults:

```powershell
$env:LABEL_STUDIO_URL = "http://localhost:8080"
$env:LABEL_STUDIO_API_KEY = "replace-with-your-token"
$env:MODEL_PATH = "weights/capsule.pt"
$env:TRAINING_DIR = "training"
label-studio-ml start . --port 9090
```

On Linux or macOS, use `export NAME=value` for the same variables.

## Verify

The unit tests do not load the YOLO checkpoint:

```console
python -m unittest discover -s tests -v
```

Before committing dependency changes, rebuild the container from scratch:

```console
docker compose build --no-cache
```

## Troubleshooting

### `401` while training

Replace `LABEL_STUDIO_API_KEY` in `.env` with a current token, then recreate the
container with `docker compose up -d --force-recreate`.

### Backend connects but predictions are missing

Check that:

- the backend container can reach `LABEL_STUDIO_URL`;
- `weights/capsule.pt` is present and was downloaded by Git LFS;
- the values in `YOLO_CLASS_MAP` exactly match `label_config.xml`; and
- `docker compose logs capsule-yolo-backend` contains no download or model-load
  errors.

### Training is slow or runs out of memory

CPU training at 1280 pixels is expected to be slow. Reduce
`TRAIN_IMAGE_SIZE`, set a smaller explicit `TRAIN_BATCH`, or configure a CUDA
host. Docker shared memory is controlled by `CONTAINER_SHM_SIZE`; total Docker
memory is controlled by Docker Desktop, WSL, or the container host.

### Label Studio displays `Response: {}`

This only confirms that Label Studio dispatched the training webhook. Use the
container logs or `training/status.json` to see actual progress.

## Security

Do not paste tokens into logs, issues, or chat. `.env`, generated runs, caches,
archived checkpoints, virtual environments, and local agent state are excluded
from Git. Repository collaborators can access the Git LFS model and dataset
objects, so grant repository access accordingly.
