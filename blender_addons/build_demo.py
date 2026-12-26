"""Build an inspectable Blender scene with colored limbs and matching audio."""
from pathlib import Path
import sys
import json
import bpy
from mathutils import Vector
import emo_anim_viewer

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from project_env import get_path

preview = root / "assets/blender/beat_preview.fbx"
report = json.loads(preview.with_suffix(".export.json").read_text())
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
bpy.ops.import_scene.fbx(filepath=str(preview), anim_offset=0.0)
rig = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
rig["emo_anim_role"] = "source"
rig["emo_anim_note"] = "BEAT source preview; no trained limb model output"
emo_anim_viewer.make_proxy(rig)
scene = bpy.context.scene
scene.render.fps = round(report["fps"])
scene.render.fps_base = scene.render.fps / report["fps"]
scene.frame_start = 1
scene.frame_end = report["preview_frames"]
scene.frame_set(1)
bpy.context.view_layer.update()
source_bvh = Path(report["source_bvh"])
audio_root = get_path("BEAT_AUDIO_ROOT")
audio = audio_root / source_bvh.parent.name / source_bvh.with_suffix(".wav").name
scene.emo_anim.source_bvh = str(source_bvh)
scene.emo_anim.audio_path = str(audio)
if audio.is_file():
    if bpy.ops.emo_anim.attach_audio() != {"FINISHED"}:
        raise RuntimeError("Audio attachment failed")
emo_anim_viewer.apply_view_settings(bpy.context)

points = [rig.matrix_world @ bone.head for bone in rig.pose.bones]
minimum = Vector(tuple(min(p[i] for p in points) for i in range(3)))
maximum = Vector(tuple(max(p[i] for p in points) for i in range(3)))
center = (minimum + maximum) / 2
camera_data = bpy.data.cameras.new("MotionPreviewCamera")
camera = bpy.data.objects.new("MotionPreviewCamera", camera_data)
bpy.context.collection.objects.link(camera)
camera.location = center + Vector((3.5, -7, 1.8))
camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
camera_data.type = "ORTHO"
camera_data.ortho_scale = max(2.4, (maximum.z - minimum.z) * 1.4)
scene.camera = camera
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.color_type = "MATERIAL"
scene.display.shading.light = "STUDIO"
scene.display.shading.show_shadows = True
scene.display.shading.show_cavity = True
scene.display.shading.background_type = "WORLD"
if scene.world is None:
    scene.world = bpy.data.worlds.new("PreviewWorld")
scene.world.color = (0.035, 0.04, 0.06)
scene.render.resolution_x = 900
scene.render.resolution_y = 900
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.use_sequencer = False
scene.render.filepath = str(root / "assets/blender/limb_preview.png")
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.region_3d.view_location = center
            space.region_3d.view_distance = 3.5
            space.region_3d.view_rotation = camera.rotation_euler.to_quaternion()
            space.region_3d.view_perspective = "ORTHO"
            space.show_region_ui = True
bpy.ops.object.select_all(action="DESELECT")
rig.select_set(True)
bpy.context.view_layer.objects.active = rig
bpy.ops.wm.save_as_mainfile(filepath=str(root / "assets/blender/emo_anim_viewer.blend"))
bpy.ops.render.render(write_still=True)
print("Demo scene saved with", len(rig.pose.bones), "bones and", scene.frame_end, "frames")
