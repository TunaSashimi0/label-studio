# Capsule YOLO11 Label Studio Backend

A Label Studio ML backend for capsule inspection using a YOLO11 oriented
bounding-box (OBB) model. It can pre-label images, accept reviewer corrections,
and fine-tune the deployed model from completed Label Studio annotations.

## Included

- Label Studio prediction and training integration
- A trained capsule checkpoint managed with Git LFS
- Versioned YOLO OBB datasets and label files
- Docker Compose configuration for a repeatable CPU deployment
- Unit tests for class-map, coordinate-conversion, and dataset-export logic

## Prerequisites

- Git and [Git LFS](https://git-lfs.com/)
- Docker Desktop, or Docker Engine with the Compose plugin
- A running Label Studio instance and API token
- At least 8 GB of available shared memory for the default training settings

CPU inference works out of the box. Training at the default 1280-pixel image
size is much faster on a properly configured NVIDIA CUDA host.

## Quick start

```console
git lfs install
git clone https://github.com/TunaSashimi0/label-studio.git
cd label-studio/capsule-yolo-backend
git lfs pull
```

Create the local environment file:

```powershell
Copy-Item .env.example .env
```

On Linux or macOS, use `cp .env.example .env`. Edit `.env`, set
`LABEL_STUDIO_URL` and `LABEL_STUDIO_API_KEY`, then start the service:

```console
docker compose up -d --build
docker compose logs -f capsule-yolo-backend
```

In Label Studio:

1. Create or update a project with
   [`capsule-yolo-backend/label_config.xml`](capsule-yolo-backend/label_config.xml).
2. Open **Settings > Model > Connect Model**.
3. Use `http://localhost:9090` when Label Studio can reach the backend through
   the host.
4. Enable **Use predictions to prelabel tasks** under annotation settings.

The detailed setup, configuration, training, local-development, and
troubleshooting guide is in
[`capsule-yolo-backend/README.md`](capsule-yolo-backend/README.md).

## Security and data

Never commit `.env` or an API token. Training images and the deployed model are
stored with Git LFS, so anyone with repository access may also have access to
that data. Generated training runs, caches, archived weights, and local virtual
environments are intentionally excluded from Git.

