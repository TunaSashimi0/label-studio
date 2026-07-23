# Capsule YOLO11 Label Studio Backend

This backend produces YOLO11s-OBB capsule predictions that annotators can review and correct in Label Studio. Label Studio can also request a full-project fine-tuning run from **Settings > Model > Start Training**. The completed `best.pt` is deployed atomically to `weights/capsule.pt`, and the previous checkpoint is archived.

## Start

1. Copy `.env.example` to `.env` and replace `LABEL_STUDIO_API_KEY` with a current Label Studio personal access or refresh token. Leave `LABEL_STUDIO_API_KEY_TYPE=auto` so JWT refresh, current (`Bearer`), and legacy (`Token`) authentication are supported.
2. Put the trained checkpoint at `weights/capsule.pt`.
3. Start the backend:

   ```powershell
   .\start-backend.ps1 -Build
   ```

   This also starts a hidden Windows monitor. When Label Studio requests training,
   the monitor opens a terminal that follows training progress. On later starts,
   omit `-Build`.

4. In Label Studio, create a project using [`label_config.xml`](label_config.xml). Then open **Settings > Model > Connect Model** and connect `http://localhost:9090`.
5. In **Settings > Annotation**, enable **Use predictions to prelabel tasks** and select this model. For existing tasks, select them in Data Manager and choose **Actions > Retrieve predictions**.

## Train from Label Studio

1. Finish and submit the capsule annotations that should be included in training.
2. Ensure every rectangle has exactly one label and that `YOLO_CLASS_MAP` contains every Label Studio label with consecutive IDs starting at 0.
3. Open **Settings > Model**, open the connected model's menu, and choose **Start Training**.
4. Follow progress with:

   ```powershell
   docker compose logs -f capsule-yolo-backend
   ```

The request returns immediately and training continues in the backend. Its latest state is written to `training/status.json`. Datasets and Ultralytics run artifacts are retained under `training/`; deployed model history is retained under `weights/archive/`.

Label Studio displaying `Response: {}` means only that it dispatched the training webhook. If the popup reports a 401 error, replace `LABEL_STUDIO_API_KEY` in `.env` with a newly generated token and run `./start-backend.ps1` to recreate the container with it. Do not paste the token into logs or chat.

The terminal popup is a Windows host process because a Docker container cannot launch
desktop applications on its host. Start the stack with `start-backend.ps1` after a reboot
to ensure the monitor is active. The monitor uses a named mutex, so running the starter
more than once does not create duplicate popup watchers.

Manual `START_TRAINING` is enabled by default. Automatic retraining after every annotation is deliberately disabled; set `TRAIN_ON_ANNOTATION_EVENTS=true` only when a full training run after each annotation is genuinely desired.

The Label Studio control names must remain `label` and `image`, unless the matching `LABEL_STUDIO_FROM_NAME` and `LABEL_STUDIO_TO_NAME` environment variables are changed.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `MODEL_PATH` | `/app/weights/capsule.pt` | Path to trained YOLO11 detection weights. |
| `YOLO_CONFIDENCE` | `0.25` | Minimum per-box confidence returned to reviewers. |
| `YOLO_IMAGE_SIZE` | `1024` | YOLO inference image size. |
| `YOLO_DEVICE` | `cpu` | Set to `0` for the first CUDA GPU. |
| `YOLO_CLASS_MAP` | `0:capsule_defect,1:capsule_good` | Consecutive model class IDs mapped to exact Label Studio label values. |
| `YOLO_STRICT_CLASS_VALIDATION` | `false` | Allow an older checkpoint to connect while its class head is replaced during training. |
| `LABEL_STUDIO_API_KEY_TYPE` | `auto` | Exchange JWT refresh tokens, then try Personal Access Token (`Bearer`) and legacy (`Token`) authentication. |
| `TRAIN_BASE_MODEL` | `yolo11s-obb.pt` | Initial Ultralytics OBB architecture/checkpoint. |
| `TRAIN_CONTINUE_FROM_CURRENT` | `true` | Fine-tune the deployed checkpoint on later runs. |
| `TRAIN_EPOCHS` | `100` | Maximum epochs for each requested run. |
| `TRAIN_IMAGE_SIZE` | `1280` | Training input size, matching the production images. |
| `TRAIN_BATCH` | `-1` | Let Ultralytics automatically select the batch size. This can consume substantial RAM at 1280 pixels. |
| `CONTAINER_SHM_SIZE` | `8gb` | Shared-memory allocation used by PyTorch data loading; total container RAM is controlled by Docker Desktop/WSL. |
| `TRAIN_DEVICE` | `cpu` | Training device. Use `0` only in a CUDA-enabled container. |
| `TRAIN_VAL_FRACTION` | `0.2` | Deterministic validation fraction from completed tasks. |
| `TRAIN_LABEL_ALIASES` | `capsule:capsule_defect` | Map historical `capsule` annotations to the current defect class. |

The backend exports the project's completed annotations as normalized YOLO OBB corner coordinates, chooses the newest non-cancelled annotation per task, and creates a deterministic train/validation split. Unknown labels, non-consecutive class IDs, and rectangles with multiple labels fail the run rather than silently corrupting the dataset.

Training YOLO11s-OBB at 1280 pixels on CPU is very slow. For practical training, run the backend on an NVIDIA CUDA workstation, give the container GPU access, and set `TRAIN_DEVICE=0`. The Jetson should normally be used for TensorRT inference rather than repeated training.

`LABEL_STUDIO_URL` and `LABEL_STUDIO_API_KEY` let the ML backend retrieve Label Studio-hosted images. For Label Studio running directly on a Windows host, Docker accesses it through `http://host.docker.internal:8080`.

## Verify

The coordinate and class-map conversion tests do not need model dependencies:

```powershell
python -m unittest discover -s tests
```
