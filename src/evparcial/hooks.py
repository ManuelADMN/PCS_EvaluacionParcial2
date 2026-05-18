from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from kedro.framework.hooks import hook_impl


class ProjectHooks:
    """Callbacks livianos para dejar trazabilidad de ejecuciones Kedro."""

    log_path = Path("data/08_reporting/kedro_callbacks_log.jsonl")

    def _append_event(self, event: dict) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **event,
        }
        with self.log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(payload, ensure_ascii=False) + "\n")

    @hook_impl
    def before_pipeline_run(self, run_params: dict, pipeline, catalog) -> None:
        self._append_event(
            {
                "event": "before_pipeline_run",
                "pipeline_name": run_params.get("pipeline_name") or "__default__",
                "nodes": len(pipeline.nodes),
            }
        )

    @hook_impl
    def after_node_run(self, node, catalog, inputs, outputs, is_async) -> None:
        self._append_event(
            {
                "event": "after_node_run",
                "node": node.name,
                "outputs": list(outputs.keys()) if isinstance(outputs, dict) else [],
            }
        )

    @hook_impl
    def after_pipeline_run(self, run_params: dict, pipeline, catalog) -> None:
        self._append_event(
            {
                "event": "after_pipeline_run",
                "pipeline_name": run_params.get("pipeline_name") or "__default__",
                "nodes": len(pipeline.nodes),
                "status": "success",
            }
        )

    @hook_impl
    def on_node_error(self, error: Exception, node, catalog, inputs, is_async) -> None:
        self._append_event(
            {
                "event": "on_node_error",
                "node": node.name,
                "error_type": type(error).__name__,
                "error_message": str(error),
            }
        )
