"""Exclusive experiment directories and small structured JSON outputs."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile

from ..errors import TrainingError


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


class ExperimentWriter:
    def __init__(self, directory: Path, metadata: dict):
        self.directory = Path(directory).resolve()
        ancestor = self.directory
        while not ancestor.exists():
            ancestor = ancestor.parent
        try:
            git_directory = subprocess.run(["git", "-C", str(ancestor), "rev-parse", "--is-inside-git-dir"],
                                           text=True, capture_output=True, timeout=5)
            if git_directory.returncode == 0 and git_directory.stdout.strip() == "true":
                raise TrainingError("Experiment output cannot be created inside Git metadata")
            repository = subprocess.run(["git", "-C", str(ancestor), "rev-parse", "--show-toplevel"],
                                        text=True, capture_output=True, timeout=5)
            if repository.returncode == 0:
                ignored = subprocess.run(["git", "-C", repository.stdout.strip(), "check-ignore", "-q", "--", str(self.directory)],
                                         capture_output=True, timeout=5)
                if ignored.returncode != 0:
                    raise TrainingError("Experiment output inside a Git repository must be ignored")
            self.directory.mkdir(parents=True, exist_ok=False)
        except (OSError, subprocess.SubprocessError) as exc:
            raise TrainingError(f"Cannot create exclusive experiment directory {self.directory}: {exc}") from exc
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

