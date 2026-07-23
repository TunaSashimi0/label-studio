"""Trainable YOLO11 OBB backend for Label Studio capsule workflows."""

import json
import logging
import os
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from label_studio_ml.model import LabelStudioMLBase
from ultralytics import YOLO

from conversion import parse_class_map, xyxy_to_rectangle, xyxyxyxy_to_rotated_rectangle
from training import build_yolo_obb_dataset

logger = logging.getLogger(__name__)
_TRAINING_LOCK = threading.Lock()


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().casefold() in {"1", "true", "yes", "on"}


def _label_aliases() -> Dict[str, str]:
    aliases: Dict[str, str] = {}
    for item in os.getenv("TRAIN_LABEL_ALIASES", "").split(","):
        if not item.strip():
            continue
        source, separator, target = item.partition(":")
        if not separator or not source.strip() or not target.strip():
            raise ValueError(
                "TRAIN_LABEL_ALIASES must use comma-separated old_label:new_label pairs."
            )
        aliases[source.strip()] = target.strip()
    return aliases


class CapsuleYOLO(LabelStudioMLBase):
    """Return capsule bounding-box pre-annotations for Label Studio reviewers."""

    def setup(self) -> None:
        self.model_path = os.getenv("MODEL_PATH", "weights/capsule.pt")
        self.confidence = float(os.getenv("YOLO_CONFIDENCE", "0.25"))
        self.image_size = int(os.getenv("YOLO_IMAGE_SIZE", "1024"))
        self.device = os.getenv("YOLO_DEVICE") or None
        self.class_map = parse_class_map(
            os.getenv("YOLO_CLASS_MAP", "0:capsule_defect,1:capsule_good")
        )
        self.from_name = os.getenv("LABEL_STUDIO_FROM_NAME", "label")
        self.to_name = os.getenv("LABEL_STUDIO_TO_NAME", "image")
        self.training_enabled = _env_bool("TRAINING_ENABLED", True)
        self.strict_class_validation = _env_bool("YOLO_STRICT_CLASS_VALIDATION", False)
        self.training_dir = Path(os.getenv("TRAINING_DIR", "/app/training"))
        self.version_path = Path(f"{self.model_path}.version")

        if not Path(self.model_path).is_file():
            raise FileNotFoundError(
                f"YOLO weights not found at '{self.model_path}'. Set MODEL_PATH to a "
                "trained capsule YOLO11 .pt file."
            )

        self.model = YOLO(self.model_path)
        self._validate_model_classes()
        model_version = os.getenv("MODEL_VERSION", Path(self.model_path).name)
        if self.version_path.is_file():
            model_version = self.version_path.read_text(encoding="utf-8").strip() or model_version
        self.set("model_version", model_version)
        logger.info("Loaded capsule model from %s", self.model_path)

    def _validate_model_classes(self) -> None:
        """Fail closed when a generic checkpoint is configured as a capsule detector."""
        model_names = self.model.names
        for class_id, label in self.class_map.items():
            model_label = model_names.get(class_id)
            error = None
            if model_label is None:
                error = f"YOLO_CLASS_MAP refers to class {class_id}, but the current model has no such class."
            elif model_label.casefold() != label.casefold():
                error = f"Model class {class_id} is '{model_label}', while Label Studio uses '{label}'."
            if error and self.strict_class_validation:
                raise ValueError(error)
            if error:
                logger.warning("%s Training can replace the current class head.", error)

    def _set_training_status(self, status: Dict[str, Any]) -> None:
        self.training_dir.mkdir(parents=True, exist_ok=True)
        status_path = self.training_dir / "status.json"
        temporary_path = status_path.with_suffix(".tmp")
        temporary_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        os.replace(temporary_path, status_path)
        try:
            self.set("training_status", json.dumps(status))
        except Exception:
            logger.warning("Could not persist training status in the ML backend cache.", exc_info=True)

    def _fetch_project_tasks(self) -> List[Dict[str, Any]]:
        label_studio_url = os.getenv("LABEL_STUDIO_URL", "").rstrip("/")
        api_key = os.getenv("LABEL_STUDIO_API_KEY", "")
        if not label_studio_url or not api_key:
            raise ValueError("LABEL_STUDIO_URL and LABEL_STUDIO_API_KEY are required for training.")
        if not self.project_id:
            raise ValueError("Label Studio did not provide a project ID for training.")

        auth_type = os.getenv("LABEL_STUDIO_API_KEY_TYPE", "auto").strip().casefold()
        if auth_type not in {"auto", "bearer", "token"}:
            raise ValueError(
                "LABEL_STUDIO_API_KEY_TYPE must be 'auto', 'bearer', or 'token'."
            )
        timeout = int(os.getenv("LABEL_STUDIO_EXPORT_TIMEOUT", "120"))
        auth_candidates: List[Tuple[str, str]] = []
        if auth_type == "auto":
            # Label Studio may expose a long-lived JWT refresh token in Account &
            # Settings. Exchange it for the access token required by Bearer auth.
            try:
                refresh_response = requests.post(
                    f"{label_studio_url}/api/token/refresh/",
                    json={"refresh": api_key},
                    timeout=timeout,
                )
                if refresh_response.ok:
                    access_token = refresh_response.json().get("access")
                    if access_token:
                        auth_candidates.append(("Bearer", access_token))
            except (requests.RequestException, ValueError):
                logger.debug("LABEL_STUDIO_API_KEY was not accepted as a refresh token.")
            auth_candidates.extend([("Bearer", api_key), ("Token", api_key)])
        else:
            auth_candidates.append((auth_type.title(), api_key))

        export_url = f"{label_studio_url}/api/projects/{self.project_id}/export"
        response = None
        for auth_scheme, auth_token in auth_candidates:
            response = requests.get(
                export_url,
                params={"exportType": "JSON"},
                headers={"Authorization": f"{auth_scheme} {auth_token}"},
                timeout=timeout,
            )
            if response.status_code != 401:
                break

        if response is None or response.status_code == 401:
            raise PermissionError(
                "Label Studio rejected LABEL_STUDIO_API_KEY while exporting project "
                f"{self.project_id}. Copy a current access or refresh token from Label "
                "Studio Account & Settings, update .env, and recreate the backend container."
            )
        response.raise_for_status()
        tasks = response.json()
        if isinstance(tasks, dict):
            tasks = tasks.get("tasks") or tasks.get("results") or []
        if not isinstance(tasks, list):
            raise ValueError("Label Studio returned an unexpected project export format.")
        return tasks

    def _run_training(self, use_ground_truth: bool) -> None:
        started_at = datetime.now(timezone.utc)
        run_id = started_at.strftime("%Y%m%dT%H%M%SZ")
        status: Dict[str, Any] = {
            "status": "running",
            "project_id": self.project_id,
            "started_at": started_at.isoformat(),
            "run_id": run_id,
        }
        try:
            self._set_training_status(status)
            tasks = self._fetch_project_tasks()
            dataset_dir = self.training_dir / "datasets" / f"project_{self.project_id}" / run_id
            stats = build_yolo_obb_dataset(
                tasks=tasks,
                output_dir=dataset_dir,
                get_image_path=lambda url, task_id: self.get_local_path(url, task_id=task_id),
                class_map=self.class_map,
                from_name=self.from_name,
                to_name=self.to_name,
                val_fraction=float(os.getenv("TRAIN_VAL_FRACTION", "0.2")),
                seed=int(os.getenv("TRAIN_SEED", "42")),
                use_ground_truth=use_ground_truth,
                label_aliases=_label_aliases(),
            )
            logger.info(
                "Prepared project %s for training: %s images, %s regions, %s validation images",
                self.project_id,
                stats.tasks,
                stats.regions,
                stats.val_images,
            )
            status.update(
                {
                    "tasks": stats.tasks,
                    "regions": stats.regions,
                    "train_images": stats.train_images,
                    "val_images": stats.val_images,
                }
            )
            self._set_training_status(status)

            continue_from_current = _env_bool("TRAIN_CONTINUE_FROM_CURRENT", True)
            base_model = (
                self.model_path
                if continue_from_current and Path(self.model_path).is_file()
                else os.getenv("TRAIN_BASE_MODEL", "yolo11s-obb.pt")
            )
            training_model = YOLO(base_model)
            if training_model.task != "obb":
                raise ValueError(f"Training base model '{base_model}' is task '{training_model.task}', not 'obb'.")

            runs_dir = self.training_dir / "runs" / f"project_{self.project_id}"
            training_model.train(
                data=str(stats.yaml_path),
                epochs=int(os.getenv("TRAIN_EPOCHS", "100")),
                imgsz=int(os.getenv("TRAIN_IMAGE_SIZE", "1280")),
                batch=int(os.getenv("TRAIN_BATCH", "1")),
                patience=int(os.getenv("TRAIN_PATIENCE", "20")),
                device=os.getenv("TRAIN_DEVICE", self.device or "cpu"),
                workers=int(os.getenv("TRAIN_WORKERS", "0")),
                project=str(runs_dir),
                name=run_id,
                exist_ok=False,
                seed=int(os.getenv("TRAIN_SEED", "42")),
                pretrained=True,
                verbose=True,
            )
            best_path = Path(training_model.trainer.best)
            if not best_path.is_file():
                raise FileNotFoundError(f"YOLO training did not produce best.pt at {best_path}.")

            target_path = Path(self.model_path)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            if target_path.is_file():
                archive_dir = target_path.parent / "archive"
                archive_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target_path, archive_dir / f"{target_path.stem}-{run_id}{target_path.suffix}")
            temporary_model_path = target_path.with_suffix(f"{target_path.suffix}.tmp")
            shutil.copy2(best_path, temporary_model_path)
            os.replace(temporary_model_path, target_path)

            model_version = f"yolo11s-obb-{run_id}"
            temporary_version_path = self.version_path.with_suffix(".tmp")
            temporary_version_path.write_text(model_version, encoding="utf-8")
            os.replace(temporary_version_path, self.version_path)
            self.set("model_version", model_version)
            status.update(
                {
                    "status": "completed",
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "model_version": model_version,
                    "checkpoint": str(target_path),
                    "tasks": stats.tasks,
                    "regions": stats.regions,
                    "train_images": stats.train_images,
                    "val_images": stats.val_images,
                }
            )
            logger.info("Training completed; deployed %s as %s", target_path, model_version)
        except Exception as error:
            status.update(
                {
                    "status": "failed",
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "error": str(error),
                }
            )
            logger.exception("YOLO training failed")
        finally:
            try:
                self._set_training_status(status)
            except Exception:
                logger.exception("Could not write final training status")
            finally:
                _TRAINING_LOCK.release()

    def fit(self, event: str, data: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
        """Start full-project YOLO OBB training from a Label Studio event."""
        if not self.training_enabled:
            return {"status": "disabled"}
        train_on_annotation = _env_bool("TRAIN_ON_ANNOTATION_EVENTS", False)
        if event != "START_TRAINING" and not train_on_annotation:
            return {"status": "ignored", "event": event}
        if not _TRAINING_LOCK.acquire(blocking=False):
            return {"status": "already_running"}

        use_ground_truth = bool(data.get("use_ground_truth") or kwargs.get("use_ground_truth"))
        thread = threading.Thread(
            target=self._run_training,
            args=(use_ground_truth,),
            name=f"yolo-training-project-{self.project_id}",
            daemon=True,
        )
        try:
            thread.start()
        except Exception:
            _TRAINING_LOCK.release()
            raise
        return {"status": "started", "project_id": self.project_id}

    def predict(
        self, tasks: List[Dict[str, Any]], context: Optional[Dict[str, Any]] = None, **kwargs: Any
    ) -> List[Dict[str, Any]]:
        predictions = []
        for task in tasks:
            image_url = task.get("data", {}).get("image")
            if not image_url:
                raise ValueError(f"Task {task.get('id', '<unknown>')} has no data.image value.")

            image_path = self.get_local_path(image_url, task_id=task.get("id"))
            result = self.model.predict(
                source=image_path,
                conf=self.confidence,
                imgsz=self.image_size,
                device=self.device,
                verbose=False,
            )[0]
            image_height, image_width = result.orig_shape
            regions, scores = self._regions_from_result(result, image_width, image_height)
            predictions.append(
                {
                    "result": regions,
                    "score": min(scores) if scores else 0.0,
                    "model_version": str(self.model_version),
                }
            )
        return predictions

    def _regions_from_result(
        self, result: Any, image_width: int, image_height: int
    ) -> Tuple[List[Dict[str, Any]], List[float]]:
        regions: List[Dict[str, Any]] = []
        scores: List[float] = []
        obb = result.obb
        boxes = obb if obb is not None else result.boxes
        if boxes is None:
            return regions, scores

        coordinates = boxes.xyxyxyxy if obb is not None else boxes.xyxy
        for coordinates, class_id, confidence in zip(coordinates, boxes.cls, boxes.conf):
            label = self.class_map.get(int(class_id.item()))
            if label is None:
                continue
            score = float(confidence.item())
            value = (
                xyxyxyxy_to_rotated_rectangle(coordinates.tolist(), image_width, image_height)
                if obb is not None
                else xyxy_to_rectangle(coordinates.tolist(), image_width, image_height)
            )
            regions.append(
                {
                    "from_name": self.from_name,
                    "to_name": self.to_name,
                    "type": "rectanglelabels",
                    "original_width": int(image_width),
                    "original_height": int(image_height),
                    "image_rotation": 0,
                    "score": score,
                    "value": {
                        **value,
                        "rectanglelabels": [label],
                    },
                }
            )
            scores.append(score)
        return regions, scores
