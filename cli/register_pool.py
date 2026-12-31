#!/usr/bin/env python3
"""Bulk-register GitHub Actions collaborator pools into mesh-control-plane.

Reads MESH_API_URL and MESH_API_TOKEN from environment variables (never printed).
Reads collaborator pools from a local gitignored JSON file (default: pools.local.json):

[
  {
    "pool_id": "gh-node-1",
    "repo": "username/MeshCompute",
    "token": "github_pat_...",
    "max_concurrency": 20
  }
]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import requests


def main() -> None:
    parser = argparse.ArgumentParser(description="Register collaborator pools with mesh-control-plane")
    parser.add_argument("--file", default="pools.local.json", help="Path to local JSON pool list")
    parser.add_argument("--api-url", default=os.environ.get("MESH_API_URL", "https://mesh-control-plane.sahiln27042008.workers.dev"))
    parser.add_argument("--api-token", default=os.environ.get("MESH_API_TOKEN", ""))
    args = parser.parse_args()

    api_url = args.api_url.strip().rstrip("/")
    api_token = args.api_token.strip()
    if not api_token:
        parser.error("MESH_API_TOKEN (--api-token) is required")

    cfg_path = Path(args.file)
    if not cfg_path.exists():
        parser.error(f"Pool file not found: {cfg_path}")

    pools = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(pools, list):
        parser.error("Pool JSON must be a list of objects")

    headers = {"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"}
    ok = 0
    for p in pools:
        pool_id = str(p.get("pool_id", "")).strip()
        repo = str(p.get("repo", "")).strip()
        token = str(p.get("token", "")).strip()
        max_conc = int(p.get("max_concurrency", 20))
        if not pool_id or not repo or not token:
            print(f"[SKIP] Missing pool_id/repo/token in entry: {pool_id or repo}", file=sys.stderr)
            continue

        body = {
            "pool_id": pool_id,
            "backend": "github_dispatch",
            "endpoint_url": f"https://api.github.com/repos/{repo}/dispatches",
            "auth_token": token,
            "max_concurrency": max_conc,
            "enabled": True,
        }
        r = requests.post(f"{api_url}/pools", headers=headers, json=body, timeout=20)
        if r.ok:
            print(f"[OK] Registered {pool_id} -> {repo} (max_concurrency={max_conc})")
            ok += 1
        else:
            print(f"[FAIL] {pool_id} ({repo}): HTTP {r.status_code} {r.text[:200]}", file=sys.stderr)

    print(f"Done: {ok}/{len(pools)} pools registered.")


if __name__ == "__main__":
    main()
