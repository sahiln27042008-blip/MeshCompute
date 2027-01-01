from __future__ import annotations

from typing import Dict

from plugins.audio_whisper_stitch import AudioWhisperStitchPlugin
from plugins.base import BasePlugin
from plugins.blender_frames import BlenderFramesPlugin
from plugins.clip_vault_merge import ClipVaultMergePlugin
from plugins.clip_vault_shard import ClipVaultShardPlugin
from plugins.ffmpeg_assemble import FfmpegAssemblePlugin
from plugins.orpheus_tts import OrpheusTtsPlugin
from plugins.remotion_chunks import RemotionChunksPlugin
from plugins.synthetic_frame import SyntheticFramePlugin

PLUGIN_REGISTRY: Dict[str, BasePlugin] = {
    BlenderFramesPlugin.name: BlenderFramesPlugin(),
    RemotionChunksPlugin.name: RemotionChunksPlugin(),
    OrpheusTtsPlugin.name: OrpheusTtsPlugin(),
    SyntheticFramePlugin.name: SyntheticFramePlugin(),
    ClipVaultShardPlugin.name: ClipVaultShardPlugin(),
    FfmpegAssemblePlugin.name: FfmpegAssemblePlugin(),
    AudioWhisperStitchPlugin.name: AudioWhisperStitchPlugin(),
    ClipVaultMergePlugin.name: ClipVaultMergePlugin(),
}


def get_plugin(name: str) -> BasePlugin:
    plugin = PLUGIN_REGISTRY.get(name)
    if not plugin:
        raise KeyError(f"Unknown plugin '{name}'. Registered: {sorted(PLUGIN_REGISTRY.keys())}")
    return plugin
