"""
Headless Blender Python script: Locked Fern-Style Dawn + Volumetric Fog Template.
Optimized for fast CPU Cycles rendering (single-scatter bounded volume, adaptive sampling,
low bounces) and ready for 20-way parallel frame sharding in GitHub Actions.

Usage:
  blender --background --python fern_scene.py -- \
    --out ./frames \
    --start 1 --end 120 \
    --width 640 --height 360 \
    --samples 24 \
    --glb ./hero.glb   # optional; falls back to procedural Fern monolith
"""
import argparse
import math
import os
import sys

import bpy
from mathutils import Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="./frames", help="Output directory for PNG frames")
    parser.add_argument("--start", type=int, default=1, help="Start frame (inclusive)")
    parser.add_argument("--end", type=int, default=120, help="End frame (inclusive)")
    parser.add_argument("--total-frames", type=int, default=120, help="Total frames for camera push-in")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--glb", default="", help="Optional path to hero .glb asset")
    parser.add_argument("--save-blend", default="", help="Optional path to save .blend file")
    return parser.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def configure_cycles_cpu(scene: bpy.types.Scene, args: argparse.Namespace) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.render.threads_mode = "AUTO"

    # Low-calculation CPU Cycles optimizations
    scene.cycles.samples = args.samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.05
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 2

    # Huge CPU speedup: single-scatter fog (volume_bounces=0) + coarse step rate
    scene.cycles.volume_bounces = 0
    scene.cycles.volume_step_rate = 2.0
    scene.cycles.volume_max_steps = 32

    # Denoising if OpenImageDenoise is available
    try:
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        scene.cycles.use_denoising = False

    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.fps = args.fps
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    # Cinematic color management
    scene.view_settings.view_transform = "AgX" if "AgX" in [
        i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items
    ] else "Filmic"
    scene.view_settings.look = "Medium High Contrast" if scene.view_settings.view_transform == "Filmic" else "None"
    scene.view_settings.exposure = -0.35


def build_dawn_world(scene: bpy.types.Scene) -> None:
    world = bpy.data.worlds.new("FernDawnWorld")
    scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputWorld")
    bg = nodes.new("ShaderNodeBackground")
    sky = nodes.new("ShaderNodeTexSky")
    sky_items = [i.identifier for i in sky.bl_rna.properties["sky_type"].enum_items]
    sky.sky_type = "SINGLE_SCATTERING" if "SINGLE_SCATTERING" in sky_items else ("NISHITA" if "NISHITA" in sky_items else sky_items[0])
    for attr, val in (
        ("sun_disc", True),
        ("sun_elevation", math.radians(4.5)),
        ("sun_rotation", math.radians(155.0)),
        ("air_density", 1.6),
        ("dust_density", 2.2),
        ("aerosol_density", 2.2),
        ("ozone_density", 1.8),
    ):
        if hasattr(sky, attr):
            setattr(sky, attr, val)

    bg.inputs["Strength"].default_value = 0.28
    links.new(sky.outputs["Color"], bg.inputs["Color"])
    links.new(bg.outputs["Background"], out.inputs["Surface"])


def build_bounded_fog_box() -> None:
    """Bounded volume box is MUCH faster than infinite World volume on CPU Cycles."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 4.0, 5.0))
    fog = bpy.context.active_object
    fog.name = "FernFogVolume"
    fog.scale = (34.0, 46.0, 12.0)

    mat = bpy.data.materials.new("FernFogMat")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    vol = nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value = (0.58, 0.70, 0.84, 1.0)
    vol.inputs["Density"].default_value = 0.028
    vol.inputs["Anisotropy"].default_value = 0.65
    links.new(vol.outputs["Volume"], out.inputs["Volume"])

    fog.data.materials.append(mat)


def build_ground_plane() -> None:
    bpy.ops.mesh.primitive_plane_add(size=120.0, location=(0.0, 0.0, 0.0))
    ground = bpy.context.active_object
    ground.name = "GroundSlate"

    mat = bpy.data.materials.new("WetSlateMat")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.045, 0.052, 0.062, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.15

    # Low-cost procedural puddle roughness variation
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.2
    noise.inputs["Detail"].default_value = 5.0
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = (0.10, 0.10, 0.10, 1.0)
    ramp.color_ramp.elements[1].position = 0.72
    ramp.color_ramp.elements[1].color = (0.55, 0.55, 0.55, 1.0)

    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Roughness"])
    ground.data.materials.append(mat)


def build_procedural_hero() -> bpy.types.Object:
    """Sleek Fern-style dark monolith with subtle warm-amber glowing slit."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 1.45))
    hero = bpy.context.active_object
    hero.name = "HeroMonolith"
    hero.scale = (1.15, 0.42, 2.9)

    bpy.ops.object.modifier_add(type="BEVEL")
    hero.modifiers["Bevel"].width = 0.04
    hero.modifiers["Bevel"].segments = 2

    mat = bpy.data.materials.new("MonolithMat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.06, 0.065, 0.075, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.82
    bsdf.inputs["Roughness"].default_value = 0.28
    hero.data.materials.append(mat)

    # Thin amber emissive slit for focal contrast against cool dawn fog
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, -0.215, 1.45))
    slit = bpy.context.active_object
    slit.name = "HeroBeaconSlit"
    slit.scale = (0.055, 0.02, 1.75)

    emat = bpy.data.materials.new("AmberSlitMat")
    emat.use_nodes = True
    bsdf_e = emat.node_tree.nodes.get("Principled BSDF")
    bsdf_e.inputs["Base Color"].default_value = (1.0, 0.62, 0.22, 1.0)
    bsdf_e.inputs["Emission Color"].default_value = (1.0, 0.58, 0.18, 1.0)
    bsdf_e.inputs["Emission Strength"].default_value = 14.0
    slit.data.materials.append(emat)

    return hero


def import_glb_hero(glb_path: str) -> None:
    bpy.ops.import_scene.gltf(filepath=glb_path)
    meshes = [obj for obj in bpy.context.selected_objects if obj.type == "MESH"]
    if not meshes:
        build_procedural_hero()
        return

    # Compute combined world bbox and normalize to ~2.8m height grounded at z=0
    bpy.context.view_layer.update()
    min_v = Vector((1e9, 1e9, 1e9))
    max_v = Vector((-1e9, -1e9, -1e9))
    for obj in meshes:
        for corner in obj.bound_box:
            wc = obj.matrix_world @ Vector(corner)
            min_v.x, min_v.y, min_v.z = min(min_v.x, wc.x), min(min_v.y, wc.y), min(min_v.z, wc.z)
            max_v.x, max_v.y, max_v.z = max(max_v.x, wc.x), max(max_v.y, wc.y), max(max_v.z, wc.z)

    height = max(max_v.z - min_v.z, 1e-4)
    scale = 2.8 / height
    center_xy = Vector(((min_v.x + max_v.x) * 0.5, (min_v.y + max_v.y) * 0.5, min_v.z))
    for obj in meshes:
        obj.location = (obj.location - center_xy) * scale
        obj.scale *= scale


def build_depth_pillars() -> None:
    """Minimal kitbash-style receding pillars for fog depth and parallax."""
    mat = bpy.data.materials.new("PillarMat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.08, 0.09, 0.11, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.6

    for side in (-1, 1):
        for i in range(4):
            y = 4.5 + i * 5.2
            x = side * (4.6 + i * 0.9)
            h = 3.8 + (i % 2) * 1.4
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, y, h * 0.5))
            p = bpy.context.active_object
            p.name = f"DepthPillar_{side}_{i}"
            p.scale = (0.48, 0.48, h)
            p.data.materials.append(mat)


def build_lights() -> None:
    # Subtle cool rim light from behind-left to carve the silhouette out of the fog
    bpy.ops.object.light_add(type="AREA", location=(-5.5, 6.0, 5.2))
    rim = bpy.context.active_object
    rim.name = "DawnRimLight"
    rim.data.energy = 420.0
    rim.data.size = 4.0
    rim.data.color = (0.72, 0.85, 1.0)
    direction = Vector((0.0, 0.0, 1.5)) - rim.location
    rim.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def build_camera_push_in(scene: bpy.types.Scene, total_frames: int) -> None:
    bpy.ops.object.camera_add(location=(0.0, -10.8, 1.55))
    cam = bpy.context.active_object
    cam.name = "FernCamera"
    cam.data.lens = 50.0
    cam.data.dof.use_dof = True
    cam.data.dof.aperture_fstop = 2.8
    cam.data.dof.focus_distance = 9.0
    scene.camera = cam

    target = Vector((0.0, 0.0, 1.45))

    def aim(loc: Vector) -> None:
        cam.location = loc
        cam.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()

    # Keyframe start (slow push-in)
    aim(Vector((0.0, -10.8, 1.55)))
    cam.keyframe_insert(data_path="location", frame=1)
    cam.keyframe_insert(data_path="rotation_euler", frame=1)
    cam.data.dof.focus_distance = 10.8
    cam.data.dof.keyframe_insert(data_path="focus_distance", frame=1)

    # Keyframe end
    aim(Vector((0.0, -7.2, 1.48)))
    cam.keyframe_insert(data_path="location", frame=total_frames)
    cam.keyframe_insert(data_path="rotation_euler", frame=total_frames)
    cam.data.dof.focus_distance = 7.2
    cam.data.dof.keyframe_insert(data_path="focus_distance", frame=total_frames)


def main() -> None:
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    clear_scene()
    scene = bpy.context.scene
    configure_cycles_cpu(scene, args)
    build_dawn_world(scene)
    build_bounded_fog_box()
    build_ground_plane()

    if args.glb and os.path.isfile(args.glb):
        import_glb_hero(args.glb)
    else:
        build_procedural_hero()

    build_depth_pillars()
    build_lights()
    build_camera_push_in(scene, args.total_frames)

    if args.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=args.save_blend)

    scene.frame_start = args.start
    scene.frame_end = args.end
    scene.render.filepath = os.path.join(args.out, "frame_")
    bpy.ops.render.render(animation=True)
    print(f"Rendered frames {args.start}..{args.end} into {args.out}")


if __name__ == "__main__":
    main()
