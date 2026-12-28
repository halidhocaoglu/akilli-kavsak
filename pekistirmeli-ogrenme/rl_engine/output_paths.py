"""Shared exclusive-output policy, without importing training orchestration."""

from pathlib import Path
import subprocess


def create_output_directory(directory, error_type):
    directory = Path(directory).resolve()
    ancestor = directory
    while not ancestor.exists():
        ancestor = ancestor.parent
    try:
        git_directory = subprocess.run(["git", "-C", str(ancestor), "rev-parse", "--is-inside-git-dir"],
                                       text=True, capture_output=True, timeout=5)
        if git_directory.returncode == 0 and git_directory.stdout.strip() == "true":
            raise error_type("Experiment output cannot be created inside Git metadata")
        repository = subprocess.run(["git", "-C", str(ancestor), "rev-parse", "--show-toplevel"],
                                    text=True, capture_output=True, timeout=5)
        if repository.returncode == 0:
            ignored = subprocess.run(["git", "-C", repository.stdout.strip(), "check-ignore", "-q", "--", str(directory)],
                                     capture_output=True, timeout=5)
            if ignored.returncode != 0:
                raise error_type("Experiment output inside a Git repository must be ignored")
        directory.mkdir(parents=True, exist_ok=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise error_type(f"Cannot create exclusive experiment directory {directory}: {exc}") from exc
    return directory
