from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from plugins.base import BasePlugin, TaskContext, sha256_file


class AudioWhisperStitchPlugin(BasePlugin):
    """Reduce plugin for orpheus_tts: downloads all shard WAVs, verifies SHA-256,
    stitches final.wav via FFmpeg, runs Whisper word-level alignment (if available)
    and uploads transcript.json to the secondary presigned PUT URL under jobs/<job_id>/.
    """

    name = "audio_whisper_stitch"

    def execute(self, ctx: TaskContext) -> Path:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError("ffmpeg binary not found on PATH")

        shards = ctx.payload.get("shard_outputs") or []
        if not shards:
            raise RuntimeError("audio_whisper_stitch payload missing shard_outputs")

        wav_paths: list[Path] = []
        for shard in sorted(shards, key=lambda s: int(s["shard_index"])):
            output_key = shard["output_key"]
            expected_sha = shard.get("output_sha256")
            local_wav = ctx.download_input(output_key, ctx.workdir / f"shard_{int(shard['shard_index']):04d}.wav")
            if expected_sha:
                actual_sha = sha256_file(local_wav)
                if actual_sha != expected_sha:
                    raise RuntimeError(
                        f"SHA-256 mismatch on audio shard {shard['shard_index']}: "
                        f"expected {expected_sha}, got {actual_sha}"
                    )
            wav_paths.append(local_wav)

        concat_file = ctx.workdir / "wavs.txt"
        concat_file.write_text(
            "\n".join(f"file '{p.resolve().as_posix()}'" for p in wav_paths) + "\n",
            encoding="utf-8",
        )

        out_wav = ctx.workdir / "final.wav"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c:a",
            "pcm_s16le",
            "-ar",
            "24000",
            "-ac",
            "1",
            str(out_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out_wav.exists() or out_wav.stat().st_size == 0:
            raise RuntimeError(f"FFmpeg audio stitch failed: {proc.stderr[-600:]}")

        # Optional Whisper word-level alignment uploaded to jobs/<job_id>/transcript.json
        transcript_data: dict = {"status": "skipped", "words": [], "duration": 0.0}
        if shutil.which("ffprobe"):
            dur_proc = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(out_wav)],
                capture_output=True,
                text=True,
                check=False,
            )
            if dur_proc.returncode == 0 and dur_proc.stdout.strip():
                transcript_data["duration"] = round(float(dur_proc.stdout.strip()), 3)

        try:
            from faster_whisper import WhisperModel  # type: ignore

            model = WhisperModel("base", device="cpu", compute_type="int8")
            segments, _info = model.transcribe(str(out_wav), word_timestamps=True)
            words = []
            for seg in segments:
                for w in seg.words or []:
                    words.append({"word": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3)})
            transcript_data["status"] = "ready"
            transcript_data["words"] = words
        except ImportError:
            transcript_data["status"] = "whisper_not_installed"

        transcript_path = ctx.workdir / "transcript.json"
        transcript_path.write_text(json.dumps(transcript_data), encoding="utf-8")
        ctx.upload_secondary(transcript_path, content_type="application/json")

        return out_wav
