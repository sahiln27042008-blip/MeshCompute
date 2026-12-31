from __future__ import annotations

import math
import os
import shlex
import struct
import subprocess
import wave
from pathlib import Path

from plugins.base import BasePlugin, TaskContext

# Frozen clean uniform Orpheus-3B settings (NEVER silently fall back to Kokoro)
FROZEN_VOICE_REPO = "SAHIL2704/chess-voice-gguf"
FROZEN_VOICE_FILE = "ezra_fp16.Q4_K_M.gguf"
FROZEN_ORPHEUS_ENV = {
    "ORPHEUS_SOFTEN_EXCL": "1",
    "ORPHEUS_T_PROSODY": "0.60",
    "ORPHEUS_T_TEXTURE": "0.60",
    "ORPHEUS_TOP_P": "0.80",
    "ORPHEUS_REPEAT_PENALTY": "1.30",
    "ORPHEUS_BEST_OF": "1",
}


def _write_dry_run_wav(path: Path, duration_sec: float = 0.6, sample_rate: int = 24000) -> None:
    """Explicit chaos.dry_run=true test WAV generator (never used in production)."""
    n_samples = int(duration_sec * sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(12000 * math.sin(2.0 * math.pi * 440.0 * (i / sample_rate)))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))


class OrpheusTtsPlugin(BasePlugin):
    """Single-voice Orpheus-3B TTS Map plugin (SAHIL2704/chess-voice-gguf / ezra_fp16.Q4_K_M.gguf).

    Strict policy: NEVER falls back to Kokoro or another voice. If the Orpheus runner
    script (`ORPHEUS_RUNNER_CMD`) is missing or fails, raises RuntimeError loudly so
    the shard retries or quarantines to DLQ instead of silently changing voices.
    """

    name = "orpheus_tts"

    def execute(self, ctx: TaskContext) -> Path:
        text = str(ctx.payload.get("text") or "").strip()
        if not text:
            raise RuntimeError("orpheus_tts payload missing non-empty 'text'")

        shard_index = int(ctx.payload.get("shard_index", 0))
        out_wav = ctx.workdir / f"shard_{shard_index:04d}.wav"
        chaos = ctx.payload.get("chaos") or {}

        # Explicit test-only dry run for automated chaos suite
        if chaos.get("dry_run") is True:
            _write_dry_run_wav(out_wav, duration_sec=0.5)
            return out_wav

        runner_cmd = os.environ.get("ORPHEUS_RUNNER_CMD", "").strip()
        if not runner_cmd:
            raise RuntimeError(
                "ORPHEUS_RUNNER_CMD is not configured on this worker. "
                "Refusing to fall back to Kokoro; set ORPHEUS_RUNNER_CMD to your Orpheus-3B GGUF synth script "
                "(e.g. 'python3 /opt/orpheus/synth_shard.py')."
            )

        voice_repo = str(ctx.payload.get("voice_repo") or FROZEN_VOICE_REPO)
        voice_file = str(ctx.payload.get("voice_file") or FROZEN_VOICE_FILE)
        text_file = ctx.workdir / "shard_text.txt"
        text_file.write_text(text, encoding="utf-8")

        env = os.environ.copy()
        env.update(FROZEN_ORPHEUS_ENV)
        env.update({k: str(v) for k, v in (ctx.payload.get("orpheus_env") or {}).items()})
        env["ORPHEUS_VOICE_REPO"] = voice_repo
        env["ORPHEUS_VOICE_FILE"] = voice_file
        env["ORPHEUS_INPUT_TEXT_FILE"] = str(text_file)
        env["ORPHEUS_OUTPUT_WAV"] = str(out_wav)

        cmd = shlex.split(runner_cmd) + [
            "--text-file",
            str(text_file),
            "--output",
            str(out_wav),
            "--repo",
            voice_repo,
            "--model",
            voice_file,
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out_wav.exists() or out_wav.stat().st_size < 100:
            raise RuntimeError(
                f"Orpheus-3B synthesis failed loudly (exit={proc.returncode}, no Kokoro fallback): "
                f"{proc.stderr[-800:] or proc.stdout[-800:]}"
            )

        return out_wav
