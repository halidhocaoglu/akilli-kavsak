"""Exclusive experiment directories and small structured JSON outputs."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile

from ..errors import TrainingError
from ..output_paths import create_output_directory


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


class ExperimentWriter:
    def __init__(self, directory: Path, metadata: dict):
        self.directory = create_output_directory(directory, TrainingError)
        self.write_json("run.json", {"started_at": timestamp(), **metadata})

    def write_json(self, name: str, value: dict) -> None:
        if not isinstance(name, str) or Path(name).name != name or "\\" in name or Path(name).suffix != ".json":
            raise TrainingError("JSON output requires a plain .json filename inside the owned directory")
        data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.directory, prefix=".json-", delete=False) as file:
                temporary = Path(file.name)
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, self.directory / name)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def event(self, kind: str, **fields) -> None:
        value = {"timestamp": timestamp(), "event": kind, **fields}
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
            file.flush()

