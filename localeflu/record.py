"""Keeps a record of how each saved forecast was made, so that it can be traced and made again.

`keep` is wrapped around the job that makes forecasts. For every forecast file the job saves or changes, it writes a small JSON file with the
version of the code, the settings, the software versions, fingerprints of the forecast and of the input files, and everything the job printed
(for example whether the neural network was used). The input data itself is not copied. Trouble here never stops a forecast.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("numpy", "pandas", "pyarrow", "scipy", "lightgbm", "torch")
MANY = 30   # a folder with more input files than this gets one fingerprint for all of them


def fingerprint(*files: Path) -> str:
    """SHA-256 of the files' contents, the same whichever line endings the computer uses."""
    total = hashlib.sha256()
    for f in files:
        raw = f.read_bytes()
        total.update(raw if f.suffix in (".parquet", ".xlsx") else raw.replace(b"\r\n", b"\n"))
    return total.hexdigest()


def git(*command: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(ROOT), *command], capture_output=True, text=True, check=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def code() -> dict:
    """The commit, and the program files that differ from it (none on GitHub). The fingerprint is of the program files as they were used."""
    package = Path(__file__).resolve().parent
    changed = git("status", "--porcelain", "--", package.name, "*.toml", "*.csv", ":!forecasts", ":!model-output")
    return {"commit": git("rev-parse", "HEAD") or os.environ.get("GITHUB_SHA"),
            "changed_since_commit": None if changed is None else [line[2:].strip() for line in changed.splitlines()],
            "fingerprint": fingerprint(*sorted([*package.rglob("*.py"), *ROOT.glob("*.toml")], key=lambda f: f.relative_to(ROOT).as_posix()))}


def software() -> dict:
    out = {"python": platform.python_version(), "system": f"{platform.system()} {platform.machine()}"}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def inputs(folder: Path) -> dict:
    """Fingerprints of the downloaded files. Those kept in the repo belong to the commit."""
    files = sorted(f for f in folder.rglob("*") if f.is_file() and f.suffix in (".csv", ".parquet", ".xlsx"))
    out = {}
    for place in sorted({f.parent for f in files}):
        here, name = [f for f in files if f.parent == place], place.relative_to(folder).as_posix()
        if len(here) > MANY:
            out[f"{name}/ ({len(here)} files)"] = fingerprint(*here)
        else:
            out.update({f.relative_to(folder).as_posix(): fingerprint(f) for f in here})
    return out


def made_on() -> str:
    e = os.environ
    return f"{e.get('GITHUB_SERVER_URL')}/{e.get('GITHUB_REPOSITORY')}/actions/runs/{e['GITHUB_RUN_ID']}" if "GITHUB_RUN_ID" in e else "own computer"


def tidy(text: str) -> list[str]:
    """What was printed, without the names of folders on this computer."""
    for folder in (ROOT, Path.home()):
        for name in (str(folder), folder.as_posix(), str(folder).replace("\\", "\\\\")):
            text = text.replace(name, "...")
    return [line for line in text.splitlines() if line.strip()]


class Both(io.StringIO):
    """Remembers what is printed, and still prints it."""
    def __init__(self, out):
        super().__init__()
        self.out = out

    def write(self, text):
        self.out.write(text)
        return super().write(text)

    def flush(self):
        self.out.flush()


@contextlib.contextmanager
def keep(forecasts: Path, records: Path, data: Path, settings: dict):
    """forecasts: the folder whose CSV files are watched; records: where the JSON files go, in the same subfolders."""
    forecasts, records = Path(forecasts), Path(records)
    now = lambda: {f: fingerprint(f) for f in forecasts.rglob("*.csv")}
    before, printed = now(), Both(sys.stdout)
    try:
        with contextlib.redirect_stdout(printed):
            yield
    finally:
        try:
            for f, mark in now().items():
                if before.get(f) != mark:
                    out = records / f.relative_to(forecasts).with_suffix(".json")
                    made = {"forecast": f.name, "forecast_fingerprint": mark, "made": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                            "made_on": made_on(), "code": code(), "software": software(), "inputs": inputs(Path(data)),
                            "settings": settings, "printed": tidy(printed.getvalue())}
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_text(json.dumps(made, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8", newline="\n")
        except Exception as e:
            print(f"CHECK: no record of how the forecast was made: {e}")
