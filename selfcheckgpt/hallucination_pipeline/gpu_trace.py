from __future__ import annotations

import csv
import json
import logging
import os
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


GPU_QUERY_FIELDS = [
    "index",
    "uuid",
    "name",
    "utilization.gpu",
    "utilization.memory",
    "memory.used",
    "memory.total",
    "temperature.gpu",
    "power.draw",
]

COMPUTE_APP_QUERY_FIELDS = [
    "gpu_uuid",
    "pid",
    "process_name",
    "used_gpu_memory",
]


def _parse_number(value: str) -> int | float | None:
    normalized = value.strip()
    if not normalized or normalized in {"N/A", "[N/A]", "[Not Supported]"}:
        return None
    try:
        return int(normalized)
    except ValueError:
        try:
            return float(normalized)
        except ValueError:
            return None


class GPUTraceSampler:
    def __init__(
        self,
        output_path: Path,
        interval_sec: float = 1.0,
        enabled: bool = False,
        logger: logging.Logger | None = None,
    ) -> None:
        self.output_path = output_path
        self.interval_sec = interval_sec
        self.enabled = enabled
        self.logger = logger
        self.metadata_path = output_path.with_name(f"{output_path.stem}.metadata.json")

        self._file_handle = None
        self._file_lock = threading.Lock()
        self._phase_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._phase_name = "idle"
        self._phase_context: dict[str, Any] = {}
        self._start_time: datetime | None = None
        self._stop_time: datetime | None = None
        self._start_monotonic: float | None = None
        self._sample_count = 0
        self._backend: str | None = None
        self._available = False
        self._last_error: str | None = None

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "available": self._available,
            "backend": self._backend,
            "interval_sec": self.interval_sec,
            "output_path": str(self.output_path),
            "metadata_path": str(self.metadata_path),
            "sample_count": self._sample_count,
            "last_error": self._last_error,
            "started_at": self._start_time.isoformat() if self._start_time else None,
            "stopped_at": self._stop_time.isoformat() if self._stop_time else None,
        }

    def set_phase(self, phase_name: str, **context: Any) -> None:
        with self._phase_lock:
            self._phase_name = phase_name
            self._phase_context = dict(context)

    def mark_event(self, event_name: str, **payload: Any) -> None:
        if not self._available or self._file_handle is None:
            return
        self._write_line(
            {
                "kind": "event",
                "event": event_name,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "phase": self._current_phase_snapshot(),
                "payload": payload,
            }
        )

    def start(self) -> "GPUTraceSampler":
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        self._start_time = datetime.now(timezone.utc)
        self._start_monotonic = time.monotonic()

        if self.interval_sec <= 0:
            raise ValueError("gpu_trace_interval_sec must be greater than 0.")

        if not self.enabled:
            self._last_error = "GPU tracing disabled."
            self._write_metadata()
            return self

        if shutil.which("nvidia-smi") is None:
            self._last_error = "nvidia-smi was not found on PATH."
            self._write_metadata()
            self._log_warning(self._last_error)
            return self

        try:
            self._query_snapshot()
        except Exception as exc:
            self._last_error = f"GPU tracing unavailable: {exc}"
            self._write_metadata()
            self._log_warning(self._last_error)
            return self

        self._backend = "nvidia-smi"
        self._available = True
        self._file_handle = self.output_path.open("a", encoding="utf-8")
        self._write_metadata()
        self.mark_event("gpu_trace_started", pid=os.getpid())

        self._thread = threading.Thread(target=self._run, name="gpu-trace-sampler", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        if self._available and self._thread is not None:
            self._stop_event.set()
            self._thread.join()

        self._stop_time = datetime.now(timezone.utc)
        if self._available and self._file_handle is not None:
            self.mark_event("gpu_trace_stopped", sample_count=self._sample_count)
            with self._file_lock:
                self._file_handle.close()
                self._file_handle = None
        self._write_metadata()
        return self.status()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                snapshot = self._query_snapshot()
                record = {
                    "kind": "sample",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "elapsed_sec": self._elapsed_sec(),
                    "phase": self._current_phase_snapshot(),
                    "gpus": snapshot,
                }
                self._write_line(record)
                self._sample_count += 1
            except Exception as exc:
                message = f"GPU trace sample failed: {exc}"
                if message != self._last_error:
                    self._last_error = message
                    self._log_warning(message)
            self._stop_event.wait(self.interval_sec)

    def _current_phase_snapshot(self) -> dict[str, Any]:
        with self._phase_lock:
            return {
                "name": self._phase_name,
                "context": dict(self._phase_context),
            }

    def _elapsed_sec(self) -> float | None:
        if self._start_monotonic is None:
            return None
        return round(time.monotonic() - self._start_monotonic, 3)

    def _query_snapshot(self) -> list[dict[str, Any]]:
        gpu_rows = self._run_nvidia_smi_query(GPU_QUERY_FIELDS)
        process_rows = self._run_nvidia_smi_query(COMPUTE_APP_QUERY_FIELDS, mode="compute-apps", allow_empty=True)

        processes_by_uuid: dict[str, list[dict[str, Any]]] = {}
        for row in process_rows:
            gpu_uuid = row.get("gpu_uuid")
            if not gpu_uuid:
                continue
            processes_by_uuid.setdefault(gpu_uuid, []).append(
                {
                    "pid": _parse_number(row.get("pid", "")),
                    "process_name": row.get("process_name"),
                    "used_gpu_memory_mib": _parse_number(row.get("used_gpu_memory", "")),
                }
            )

        snapshot: list[dict[str, Any]] = []
        for row in gpu_rows:
            gpu_uuid = row.get("uuid")
            snapshot.append(
                {
                    "index": _parse_number(row.get("index", "")),
                    "uuid": gpu_uuid,
                    "name": row.get("name"),
                    "utilization_gpu_pct": _parse_number(row.get("utilization.gpu", "")),
                    "utilization_memory_pct": _parse_number(row.get("utilization.memory", "")),
                    "memory_used_mib": _parse_number(row.get("memory.used", "")),
                    "memory_total_mib": _parse_number(row.get("memory.total", "")),
                    "temperature_gpu_c": _parse_number(row.get("temperature.gpu", "")),
                    "power_draw_w": _parse_number(row.get("power.draw", "")),
                    "processes": processes_by_uuid.get(gpu_uuid, []),
                }
            )
        return snapshot

    def _run_nvidia_smi_query(
        self,
        fields: list[str],
        mode: str = "gpu",
        allow_empty: bool = False,
    ) -> list[dict[str, str]]:
        target = "--query-gpu" if mode == "gpu" else "--query-compute-apps"
        cmd = [
            "nvidia-smi",
            f"{target}={','.join(fields)}",
            "--format=csv,noheader,nounits",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        stdout = result.stdout.strip()
        stderr = result.stderr.strip()

        if result.returncode != 0:
            if allow_empty and "No running processes found" in stdout:
                return []
            raise RuntimeError(stderr or stdout or f"{' '.join(cmd)} failed with exit code {result.returncode}")

        if allow_empty and not stdout:
            return []

        rows: list[dict[str, str]] = []
        for parsed_row in csv.reader(stdout.splitlines()):
            if not parsed_row:
                continue
            if allow_empty and len(parsed_row) == 1 and "No running processes found" in parsed_row[0]:
                return []
            if len(parsed_row) != len(fields):
                raise RuntimeError(
                    f"Unexpected nvidia-smi output column count for {mode}: expected {len(fields)}, got {len(parsed_row)}."
                )
            rows.append({field: value.strip() for field, value in zip(fields, parsed_row)})
        return rows

    def _write_line(self, payload: dict[str, Any]) -> None:
        if self._file_handle is None:
            return
        serialized = json.dumps(payload, ensure_ascii=False)
        with self._file_lock:
            self._file_handle.write(serialized)
            self._file_handle.write("\n")
            self._file_handle.flush()

    def _write_metadata(self) -> None:
        metadata = self.status()
        self.metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    def _log_warning(self, message: str) -> None:
        if self.logger is not None:
            self.logger.warning(message)
