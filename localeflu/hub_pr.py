"""Send this week's forecast to the CDC FluSight hub as a pull request, from our fork of the hub.

Safe to run many times: it changes nothing when the pull request already holds the same files.
Needs a GitHub token (classic, `public_repo`) in the FLUSIGHT_PR_TOKEN environment variable.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from . import paths
from .submission import ROOT, current_round, due, file_name

UPSTREAM = "cdcepi/FluSight-forecast-hub"
API = "https://api.github.com"
SIGNATURE = ("\n\n🤖 Generated with [Claude Code](https://claude.com/claude-code)"
             "\n\nhttps://claude.ai/code/session_012mbBkoeqoMmgeFiU3pkRiv")


class GitHub:
    def __init__(self, token: str):
        self.token = token

    def call(self, method: str, path: str, body: dict | None = None):
        """Returns (status, parsed json). A 404 or 422 comes back as a status, other errors raise."""
        req = urllib.request.Request(API + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Authorization": f"token {self.token}", "Accept": "application/vnd.github+json",
                                              "User-Agent": "flusight-locale-models", "X-GitHub-Api-Version": "2022-11-28"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                text = r.read()
                return r.status, json.loads(text) if text else None
        except urllib.error.HTTPError as e:
            if e.code in (404, 409, 422):
                return e.code, json.loads(e.read() or b"null")
            raise RuntimeError(f"GitHub {method} {path}: {e.code} {e.read()[:300]!r}") from None


def model_id(config: dict) -> str:
    return f"{config['submission']['team']}-{config['submission']['model']}"


def version(content: bytes) -> str:
    """The name git gives to this content. Compared instead of the content itself, which GitHub leaves out for files over 1 MB."""
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def with_paths(config: dict, content: bytes) -> bytes:
    """The saved forecast with the sample paths added, as it is sent to the hub. They are not saved here, because they can be made again from
    the forecast at any time and are large. If something goes wrong, the forecast is sent without them."""
    if "paths" not in config:
        return content
    try:
        table = pd.read_csv(io.BytesIO(content), dtype=str)
        full = paths.add(config, table)
        paths.check(full)
        return full.to_csv(index=False, lineterminator="\n").encode()
    except Exception as e:
        print(f"WARNING: sent without sample paths: {e}")
        return content


def file_on(gh: GitHub, repo: str, path: str, ref: str) -> tuple[bytes | None, str | None]:
    status, got = gh.call("GET", f"/repos/{repo}/contents/{path}?ref={ref}")
    if status != 200:
        return None, None
    return base64.b64decode(got["content"]), got["sha"]


def send(gh: GitHub, fork: str, branch: str, files: dict[str, bytes], title: str, body: str) -> str:
    """Put `files` on `branch` of the fork and make sure a pull request to the hub exists. Returns what it did."""
    owner = fork.split("/")[0]
    status, _ = gh.call("POST", f"/repos/{fork}/merge-upstream", {"branch": "main"})   # keep the fork's main current
    if status == 409:
        print("WARNING: could not bring the fork's main up to date with the hub")
    status, ref = gh.call("GET", f"/repos/{fork}/git/ref/heads/{branch}")
    if status == 404:
        _, main = gh.call("GET", f"/repos/{fork}/git/ref/heads/main")
        gh.call("POST", f"/repos/{fork}/git/refs", {"ref": f"refs/heads/{branch}", "sha": main["object"]["sha"]})
    _, prs = gh.call("GET", f"/repos/{UPSTREAM}/pulls?head={owner}:{branch}&state=all")
    if prs and not any(p["state"] == "open" for p in prs):   # an earlier version was merged: an update must start from the hub's present files
        if all(file_on(gh, fork, path, branch)[1] == version(content) for path, content in files.items()):
            return f"already sent: {prs[0]['html_url']}"
        _, main = gh.call("GET", f"/repos/{fork}/git/ref/heads/main")
        status, got = gh.call("PATCH", f"/repos/{fork}/git/refs/heads/{branch}", {"sha": main["object"]["sha"], "force": True})
        if status != 200:
            raise RuntimeError(f"could not restart {branch}: {status} {got}")
    changed = []
    for path, content in files.items():
        _, sha = file_on(gh, fork, path, branch)
        if sha == version(content):
            continue
        put = {"message": f"{'Update' if sha else 'Add'} {Path(path).name}", "branch": branch,
               "content": base64.b64encode(content).decode()}
        if sha:
            put["sha"] = sha
        status, got = gh.call("PUT", f"/repos/{fork}/contents/{path}", put)
        if status not in (200, 201):
            raise RuntimeError(f"could not save {path} on {branch}: {status} {got}")
        changed.append(path)
    if any(p["state"] == "open" for p in prs):
        url = next(p["html_url"] for p in prs if p["state"] == "open")
        return f"{'updated' if changed else 'unchanged'}: {url}"
    if prs and not changed:
        return f"already sent: {prs[0]['html_url']}"
    status, pr = gh.call("POST", f"/repos/{UPSTREAM}/pulls", {"title": title, "head": f"{owner}:{branch}", "base": "main",
                                                             "body": body + SIGNATURE, "maintainer_can_modify": True})
    if status != 201:
        raise RuntimeError(f"could not open the pull request: {status} {pr}")
    return f"opened: {pr['html_url']}"


def metadata(config: dict) -> tuple[str, bytes]:
    mid = model_id(config)
    return f"model-metadata/{mid}.yml", (ROOT / "hub" / f"{mid}.yml").read_bytes()


def submit(config: dict, gh: GitHub, now: datetime, folder: Path = ROOT / "forecasts", metadata_only: bool = False) -> int:
    from .weekly import EASTERN
    fork, mid = config["submission"]["fork"], model_id(config)
    meta_path, meta = metadata(config)
    if metadata_only:
        upstream_meta, _ = file_on(gh, UPSTREAM, meta_path, "main")
        if upstream_meta == meta:
            print(f"Metadata for {mid}: the hub already has this version")
            return 0
        body = (f"Updated model metadata for {mid}." if upstream_meta is not None else
                f"Model metadata for {mid}, a new model. Forecasts follow from the reference date after this is merged.")
        print("Metadata", send(gh, fork, f"{mid}-metadata", {meta_path: meta}, f"{mid} model metadata", body))
        return 0
    now = now.astimezone(EASTERN)
    saturday = current_round(config, now)
    path = folder / file_name(config, saturday)
    if not path.exists():
        print(f"Nothing to send yet: {path.name} is not saved")
        return 0
    if now >= due(config, saturday):
        print(f"Not sending {path.name}: the 11 PM Eastern deadline has passed")
        return 0
    files = {f"model-output/{mid}/{path.name}": with_paths(config, path.read_bytes())}
    upstream_meta, _ = file_on(gh, UPSTREAM, meta_path, "main")
    if upstream_meta != meta:   # not merged yet (or changed): send it along, as the hub checks it with the forecast
        files[meta_path] = meta
    print("Forecast", send(gh, fork, f"{mid}-{saturday}", files, f"{mid} {saturday}",
                           f"Forecast from {mid} for the reference date {saturday}."))
    return 0


def check_access(config: dict, gh: GitHub) -> int:
    """For practice runs: the token works and can write to the fork. Changes nothing."""
    fork = config["submission"]["fork"]
    status, repo = gh.call("GET", f"/repos/{fork}")
    if status != 200 or not repo.get("permissions", {}).get("push") or (repo.get("parent") or {}).get("full_name") != UPSTREAM:
        print(f"PROBLEM: the token cannot write to {fork}, or it is not a fork of {UPSTREAM}")
        return 1
    print(f"The token can write to {fork}, a fork of {UPSTREAM}")
    return 0


def from_env() -> GitHub | None:
    token = os.environ.get("FLUSIGHT_PR_TOKEN")
    return GitHub(token) if token else None
