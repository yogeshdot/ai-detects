"""Structured experiment tracking compatible with MLflow and Weights & Biases.

Always writes clean JSON manifests to `artifacts/tracking/runs/` so runs are
100% auditable locally. Automatically logs to MLflow (local file store) and
W&B (offline mode by default — never uploads synthetic data or requires API keys)
whenever those packages are installed.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.settings import LOCAL_RUNS_DIR, MLFLOW_DIR, WANDB_DIR, ensure_directories


class ExperimentTracker:
    """Unified wrapper around local JSON run logs, MLflow, and W&B (offline)."""

    def __init__(self, experiment_name: str, run_name: str, tags: dict[str, Any] | None = None) -> None:
        ensure_directories()
        self.experiment_name = experiment_name
        self.run_name = run_name
        self.tags = tags or {}
        self.run_id = f"{run_name}-{uuid.uuid4().hex[:8]}"
        self.start_time = time.time()
        self.params: dict[str, Any] = {}
        self.metrics: dict[str, float] = {}
        self.artifacts: list[str] = []
        self.epoch_history: list[dict[str, Any]] = []
        self.backends_used: list[str] = ["local_json"]

        self._mlflow = None
        self._mlflow_run = None
        self._wandb = None
        self._wandb_run = None

    def __enter__(self) -> "ExperimentTracker":
        # Optional MLflow local file store
        try:
            import mlflow  # type: ignore

            mlflow.set_tracking_uri(MLFLOW_DIR.as_uri())
            mlflow.set_experiment(self.experiment_name)
            self._mlflow_run = mlflow.start_run(run_name=self.run_name, tags={k: str(v) for k, v in self.tags.items()})
            self._mlflow = mlflow
            self.backends_used.append("mlflow")
        except Exception:
            self._mlflow = None
            self._mlflow_run = None

        # Optional W&B offline tracking (never contacts external servers)
        try:
            import wandb  # type: ignore

            os.environ.setdefault("WANDB_MODE", "offline")
            os.environ.setdefault("WANDB_SILENT", "true")
            self._wandb_run = wandb.init(
                project=self.experiment_name,
                name=self.run_name,
                dir=str(WANDB_DIR),
                mode="offline",
                tags=list(self.tags.keys()),
                reinit=True,
            )
            self._wandb = wandb
            self.backends_used.append("wandb_offline")
        except Exception:
            self._wandb = None
            self._wandb_run = None

        return self

    def log_params(self, params: dict[str, Any]) -> None:
        clean = {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in params.items()}
        self.params.update(clean)
        if self._mlflow is not None:
            try:
                self._mlflow.log_params(clean)
            except Exception:
                pass
        if self._wandb_run is not None:
            try:
                self._wandb_run.config.update(clean, allow_val_change=True)
            except Exception:
                pass

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        clean = {k: float(v) for k, v in metrics.items()}
        if step is None:
            self.metrics.update(clean)
        else:
            record = {"step": int(step), **clean}
            self.epoch_history.append(record)
        if self._mlflow is not None:
            try:
                self._mlflow.log_metrics(clean, step=step)
            except Exception:
                pass
        if self._wandb_run is not None:
            try:
                self._wandb_run.log(clean, step=step)
            except Exception:
                pass

    def log_artifact(self, path: str | Path) -> None:
        p = Path(path)
        if not p.exists():
            return
        self.artifacts.append(str(p))
        if self._mlflow is not None:
            try:
                self._mlflow.log_artifact(str(p))
            except Exception:
                pass

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        duration_sec = round(time.time() - self.start_time, 3)
        status = "FAILED" if exc_type is not None else "FINISHED"

        if self._mlflow is not None and self._mlflow_run is not None:
            try:
                self._mlflow.end_run(status=status)
            except Exception:
                pass
        if self._wandb_run is not None:
            try:
                self._wandb_run.finish(exit_code=1 if exc_type is not None else 0)
            except Exception:
                pass

        # Always persist structured run manifest (MLflow / W&B compatible JSON)
        manifest = {
            "run_id": self.run_id,
            "experiment_name": self.experiment_name,
            "run_name": self.run_name,
            "status": status,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "duration_seconds": duration_sec,
            "backends_used": self.backends_used,
            "tags": self.tags,
            "params": self.params,
            "metrics": self.metrics,
            "epoch_history": self.epoch_history,
            "artifacts": self.artifacts,
        }
        out_path = LOCAL_RUNS_DIR / f"{self.run_id}.json"
        out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
