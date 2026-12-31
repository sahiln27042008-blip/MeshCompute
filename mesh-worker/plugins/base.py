from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import requests


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class TaskContext:
    task_id: str
    job_id: str
    attempt_epoch: int
    plugin: str
    payload: Dict[str, Any]
    input_get_urls: Dict[str, str]
    output_key: str
    output_put_url: str
    workdir: Path
    is_fenced: Callable[[], bool]
    secondary_output_key: Optional[str] = None
    secondary_put_url: Optional[str] = None

    def download_input(self, key: str, dest: Path) -> Path:
        url = self.input_get_urls.get(key)
        if not url:
            raise RuntimeError(f"Missing presigned GET URL for input key: {key}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(url, stream=True, timeout=300) as resp:
            resp.raise_for_status()
            with dest.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if self.is_fenced():
                        raise RuntimeError("Worker fenced out during download; aborting")
                    if chunk:
                        f.write(chunk)
        return dest

    def upload_output(self, local_path: Path) -> str:
        digest = sha256_file(local_path)
        if self.is_fenced():
            raise RuntimeError("Worker fenced out before upload; aborting")
        with local_path.open("rb") as f:
            resp = requests.put(
                self.output_put_url,
                data=f,
                headers={"Content-Type": "application/octet-stream"},
                timeout=600,
            )
            resp.raise_for_status()
        return digest

    def upload_secondary(self, local_path: Path, content_type: str = "application/json") -> Optional[str]:
        if not self.secondary_put_url:
            return None
        digest = sha256_file(local_path)
        if self.is_fenced():
            raise RuntimeError("Worker fenced out before secondary upload; aborting")
        with local_path.open("rb") as f:
            resp = requests.put(
                self.secondary_put_url,
                data=f,
                headers={"Content-Type": content_type},
                timeout=300,
            )
            resp.raise_for_status()
        return digest


class BasePlugin:
    name: str = ""

    def execute(self, ctx: TaskContext) -> Path:
        raise NotImplementedError
