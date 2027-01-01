"""SQLite + FTS5 + CPU ONNX text-embedding clip vault (`clip_vault.db`).

Uses `BAAI/bge-small-en-v1.5` (384-dim quantized ONNX via onnxruntime on CPU)
when cached under `VISION_DIRECTOR_MODELS_DIR`, with a deterministic hashed
TF-IDF / token-projection 384-dim fallback when offline without weights.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

EMBED_DIM = 384


def _default_models_dir() -> Path:
    env = os.environ.get("VISION_DIRECTOR_MODELS_DIR", "").strip()
    if env:
        return Path(env)
    return Path.home() / ".cache" / "editx-vision-director" / "models"


def _deterministic_embed(text: str, dim: int = EMBED_DIM) -> np.ndarray:
    """Offline deterministic 384-dim normalized token-hash embedding (zero deps)."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    vec = np.zeros(dim, dtype=np.float32)
    if not tokens:
        return vec
    # Unigrams + bigrams for strong phrase/synonym sensitivity offline
    features = list(tokens)
    for i in range(len(tokens) - 1):
        features.append(f"{tokens[i]}_{tokens[i+1]}")
    for feat in features:
        h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(h, "little")
        idx = val % dim
        sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
        weight = 1.25 if "_" in feat else 1.0
        vec[idx] += sign * weight
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec.astype(np.float32)


class BgeOnnxEmbedder:
    """Lazy wrapper around `BAAI/bge-small-en-v1.5` quantized ONNX with safe fallback."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = models_dir or _default_models_dir()
        self._session: Any = None
        self._tokenizer: Any = None
        self.backend_name = "deterministic_hash_384"
        self._try_load_onnx()

    def _try_load_onnx(self) -> None:
        onnx_path = self.models_dir / "bge-small-en-v1.5" / "model_quantized.onnx"
        tok_path = self.models_dir / "bge-small-en-v1.5" / "tokenizer.json"
        if not (onnx_path.is_file() and tok_path.is_file()):
            return
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer  # type: ignore[import-not-found]

            self._tokenizer = Tokenizer.from_file(str(tok_path))
            self._session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            self.backend_name = "bge_small_en_v15_onnx"
        except Exception:
            self._session = None
            self._tokenizer = None

    def embed(self, text: str) -> np.ndarray:
        if self._session is not None and self._tokenizer is not None:
            enc = self._tokenizer.encode(text)
            ids = np.array([enc.ids[:512]], dtype=np.int64)
            mask = np.array([enc.attention_mask[:512]], dtype=np.int64)
            tids = np.zeros_like(ids, dtype=np.int64)
            out = self._session.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": tids})
            cls_vec = np.asarray(out[0][0, 0], dtype=np.float32)
            norm = float(np.linalg.norm(cls_vec))
            if norm > 1e-8:
                cls_vec /= norm
            return cls_vec
        return _deterministic_embed(text, EMBED_DIM)


def build_indexed_text(
    *,
    action_verb: str,
    scene_caption: str,
    subject: str,
    camera: str,
    energy: int,
) -> str:
    return f"{action_verb} | {scene_caption} | subject:{subject} | camera:{camera} | energy:{energy}"


@dataclass(frozen=True)
class VaultCandidate:
    clip_id: str
    file_path: str
    in_sec: float
    out_sec: float
    duration_sec: float
    action_verb: str
    scene_caption: str
    subject: str
    camera: str
    energy: int
    contaminants: list[str]
    strip_path: str
    domain: str
    score: float
    cosine_sim: float
    bm25_norm: float
    duration_fit: float


class ClipVaultDB:
    """Pure SQLite + FTS5 + NumPy atomic clip vault."""

    def __init__(self, db_path: str | Path, *, embedder: BgeOnnxEmbedder | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or BgeOnnxEmbedder()
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS clips (
                clip_id TEXT PRIMARY KEY,
                file_path TEXT NOT NULL,
                file_sha256 TEXT NOT NULL,
                in_sec REAL NOT NULL,
                out_sec REAL NOT NULL,
                duration_sec REAL NOT NULL,
                action_verb TEXT NOT NULL,
                scene_caption TEXT NOT NULL,
                subject TEXT NOT NULL,
                camera TEXT NOT NULL,
                energy INTEGER NOT NULL,
                contaminants_json TEXT NOT NULL,
                strip_path TEXT NOT NULL,
                embedding BLOB NOT NULL,
                domain TEXT NOT NULL DEFAULT 'general'
            );
            CREATE INDEX IF NOT EXISTS idx_clips_sha ON clips(file_sha256);
            CREATE INDEX IF NOT EXISTS idx_clips_domain ON clips(domain);
            CREATE VIRTUAL TABLE IF NOT EXISTS clips_fts USING fts5(
                clip_id UNINDEXED,
                action_verb,
                scene_caption,
                subject,
                camera,
                tokenize='porter'
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def has_file_sha256(self, file_sha256: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM clips WHERE file_sha256 = ? LIMIT 1",
            (file_sha256,),
        ).fetchone()
        return row is not None

    def delete_file_sha256(self, file_sha256: str) -> None:
        ids = [
            r["clip_id"]
            for r in self.conn.execute(
                "SELECT clip_id FROM clips WHERE file_sha256 = ?",
                (file_sha256,),
            ).fetchall()
        ]
        for cid in ids:
            self.conn.execute("DELETE FROM clips_fts WHERE clip_id = ?", (cid,))
        self.conn.execute("DELETE FROM clips WHERE file_sha256 = ?", (file_sha256,))
        self.conn.commit()

    def upsert_clip(self, seg: dict[str, Any], embedding: np.ndarray | None = None) -> None:
        doc = build_indexed_text(
            action_verb=str(seg["action_verb"]),
            scene_caption=str(seg["scene_caption"]),
            subject=str(seg["subject"]),
            camera=str(seg["camera"]),
            energy=int(seg["energy"]),
        )
        emb = embedding if embedding is not None else self.embedder.embed(doc)
        emb = np.asarray(emb, dtype=np.float32).reshape(EMBED_DIM)
        contams = seg.get("contaminants") or ["none"]
        cid = str(seg["clip_id"])

        self.conn.execute("DELETE FROM clips_fts WHERE clip_id = ?", (cid,))
        self.conn.execute(
            """
            INSERT OR REPLACE INTO clips (
                clip_id, file_path, file_sha256, in_sec, out_sec, duration_sec,
                action_verb, scene_caption, subject, camera, energy,
                contaminants_json, strip_path, embedding, domain
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cid,
                str(seg["file_path"]),
                str(seg["file_sha256"]),
                float(seg["in_sec"]),
                float(seg["out_sec"]),
                float(seg["duration_sec"]),
                str(seg["action_verb"]),
                str(seg["scene_caption"]),
                str(seg["subject"]),
                str(seg["camera"]),
                int(seg["energy"]),
                json.dumps(contams),
                str(seg["strip_path"]),
                emb.tobytes(),
                str(seg.get("domain", "general")),
            ),
        )
        self.conn.execute(
            """
            INSERT INTO clips_fts (clip_id, action_verb, scene_caption, subject, camera)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                cid,
                str(seg["action_verb"]).replace("_", " "),
                str(seg["scene_caption"]),
                str(seg["subject"]).replace("_", " "),
                str(seg["camera"]).replace("_", " "),
            ),
        )
        self.conn.commit()

    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM clips").fetchone()[0])

    def _fts_bm25_scores(self, query: str) -> dict[str, float]:
        tokens = re.findall(r"[a-z0-9]+", query.lower())
        if not tokens:
            return {}
        fts_query = " OR ".join(f'"{t}"' for t in tokens[:16])
        try:
            rows = self.conn.execute(
                "SELECT clip_id, bm25(clips_fts) AS rank FROM clips_fts WHERE clips_fts MATCH ?",
                (fts_query,),
            ).fetchall()
        except sqlite3.OperationalError:
            return {}
        if not rows:
            return {}
        # SQLite bm25() returns lower (more negative) = better match
        raw = {str(r["clip_id"]): max(0.0, -float(r["rank"])) for r in rows}
        max_v = max(raw.values()) or 1.0
        return {k: v / max_v for k, v in raw.items()}

    def search_vault(
        self,
        query: str,
        *,
        top_k: int = 5,
        used_clip_ids: Iterable[str] = (),
        min_duration_sec: float = 0.0,
        target_duration_sec: float | None = None,
        must_not_contain: Iterable[str] = (),
        min_energy: int | None = None,
        domain: str | None = None,
    ) -> list[VaultCandidate]:
        """Hybrid SQL pre-filter + cosine (0.65) + BM25 (0.25) + duration_fit (0.10)."""
        used_set = set(used_clip_ids)
        banned = [b.strip().lower() for b in must_not_contain if b and b.strip()]

        where = ["duration_sec >= ?"]
        params: list[Any] = [float(min_duration_sec)]
        if min_energy is not None:
            where.append("energy >= ?")
            params.append(int(min_energy))
        if domain and domain != "general":
            where.append("(domain = ? OR domain = 'general')")
            params.append(domain)

        rows = self.conn.execute(
            f"SELECT * FROM clips WHERE {' AND '.join(where)}",
            params,
        ).fetchall()
        if not rows:
            return []

        q_emb = self.embedder.embed(query)
        bm25_map = self._fts_bm25_scores(query)
        t_dur = target_duration_sec if (target_duration_sec and target_duration_sec > 0) else max(1.0, min_duration_sec)

        candidates: list[VaultCandidate] = []
        for r in rows:
            cid = str(r["clip_id"])
            if cid in used_set:
                continue
            verb = str(r["action_verb"]).lower()
            contams = [str(c).lower() for c in json.loads(r["contaminants_json"])]
            blob = f"{verb} {' '.join(contams)}"
            if any(b in blob for b in banned):
                continue

            emb = np.frombuffer(r["embedding"], dtype=np.float32)
            if emb.shape[0] != EMBED_DIM:
                continue
            cos_sim = float(np.dot(q_emb, emb))
            # Normalize cosine [-1, 1] -> [0, 1] cleanly
            cos_norm = float(np.clip((cos_sim + 0.1) / 1.1, 0.0, 1.0)) if cos_sim > 0 else 0.0
            bm25_n = float(bm25_map.get(cid, 0.0))
            dur = float(r["duration_sec"])
            dur_fit = float(min(1.0, t_dur / dur)) if dur >= t_dur else float(max(0.0, dur / t_dur))
            score = 0.65 * cos_norm + 0.25 * bm25_n + 0.10 * dur_fit

            candidates.append(
                VaultCandidate(
                    clip_id=cid,
                    file_path=str(r["file_path"]),
                    in_sec=float(r["in_sec"]),
                    out_sec=float(r["out_sec"]),
                    duration_sec=dur,
                    action_verb=str(r["action_verb"]),
                    scene_caption=str(r["scene_caption"]),
                    subject=str(r["subject"]),
                    camera=str(r["camera"]),
                    energy=int(r["energy"]),
                    contaminants=contams,
                    strip_path=str(r["strip_path"]),
                    domain=str(r["domain"]),
                    score=round(score, 4),
                    cosine_sim=round(cos_sim, 4),
                    bm25_norm=round(bm25_n, 4),
                    duration_fit=round(dur_fit, 4),
                )
            )

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[: max(1, int(top_k))]
