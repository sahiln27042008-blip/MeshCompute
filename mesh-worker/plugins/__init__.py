from __future__ import annotations

from typing import Dict

from plugins.base import BasePlugin
from plugins.blender_frames import BlenderFramesPlugin
from plugins.ffmpeg_assemble import FfmpegAssemblePlugin
from plugins.synthetic_frame import SyntheticFramePlugin

PLUGIN_REGISTRY: Dict[str, BasePlugin] = {
    BlenderFramesPlugin.name: BlenderFramesPlugin(),
    FfmpegAssemblePlugin.name: FfmpegAssemblePlugin(),
    SyntheticFramePlugin.name: SyntheticFramePlugin(),
}


def get_plugin(name: str) -> BasePlugin:
    plugin = PLUGIN_REGISTRY.get(name)
    if not plugin:
        raise KeyError(f"Unknown plugin '{name}'. Registered: {sorted(PLUGIN_REGISTRY.keys())}")
    return plugin
