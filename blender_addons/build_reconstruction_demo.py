"""Open a matched BVH export as a side-by-side Blender comparison."""
import argparse
import json
from pathlib import Path
import sys
import bpy
from mathutils import Vector

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--comparison", type=Path, default=root / "runs/limb_smoke/blender")
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
directory = args.comparison.resolve()
metadata = json.loads((directory / "comparison.json").read_text())
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
scene = bpy.context.scene
settings = scene.emo_anim
settings.scale = metadata["bvh_scale_for_blender"]
settings.source_bvh = str(directory / "ground_truth.bvh")
settings.generated_bvh = str(directory / "reconstruction.bvh")
settings.audio_path = str(directory / "audio.wav")
for role in ("SOURCE", "GENERATED"):
    if bpy.ops.emo_anim.load_motion(role=role) != {"FINISHED"}:
        raise RuntimeError("Comparison import failed")
if bpy.ops.emo_anim.attach_audio() != {"FINISHED"}:
    raise RuntimeError("Audio attachment failed")
scene.frame_start, scene.frame_end = 1, metadata["frames"]
scene.frame_set(1)
bpy.context.view_layer.update()
rigs = [o for o in scene.objects if o.type == "ARMATURE"]
for rig in rigs:
    rig["comparison_phase"] = metadata["phase"]
    rig["smoke_run"] = metadata["smoke_run"]
points = [rig.matrix_world @ bone.head for rig in rigs for bone in rig.pose.bones]
minimum = Vector(tuple(min(p[i] for p in points) for i in range(3)))
maximum = Vector(tuple(max(p[i] for p in points) for i in range(3)))
center = (minimum + maximum) / 2
camera_data = bpy.data.cameras.new("ComparisonCamera")
camera = bpy.data.objects.new("ComparisonCamera", camera_data)
bpy.context.collection.objects.link(camera)
camera.location = center + Vector((0, -8, 1.0))
camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
camera_data.type = "ORTHO"
camera_data.ortho_scale = max(4.2, (maximum.x - minimum.x) * 1.3)
scene.camera = camera
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.color_type = "MATERIAL"
scene.display.shading.light = "STUDIO"
scene.display.shading.show_cavity = True
scene.display.shading.background_type = "WORLD"
if not scene.world:
    scene.world = bpy.data.worlds.new("ComparisonWorld")
scene.world.color = (0.035, 0.04, 0.06)
scene.render.resolution_x, scene.render.resolution_y = 1400, 900
scene.render.resolution_percentage = 100
scene.render.use_sequencer = False
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = str(directory / "comparison.png")
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.region_3d.view_location = center
            space.region_3d.view_distance = 5.0
            space.region_3d.view_rotation = camera.rotation_euler.to_quaternion()
            space.region_3d.view_perspective = "ORTHO"
            space.show_region_ui = True
bpy.ops.wm.save_as_mainfile(filepath=str(directory / "comparison.blend"))
bpy.ops.render.render(write_still=True)
print("Saved matched reconstruction comparison:", directory / "comparison.blend")
