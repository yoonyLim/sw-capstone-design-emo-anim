"""Blender integration checks for viewer operators and mixed-FPS comparison."""
from pathlib import Path
import json
import tempfile
import sys
import bpy
from mathutils import Vector

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from project_env import get_path

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
assert bpy.ops.emo_anim.load_reference() == {"FINISHED"}
rig = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
assert len(rig.pose.bones) == 75
proxy = next(o for o in bpy.context.scene.objects if o.get("emo_anim_proxy_for") == rig.name)
assert len(proxy.vertex_groups) == 75
scene = bpy.context.scene
scene.emo_anim.part = "left_arm"
assert bpy.ops.emo_anim.select_part() == {"FINISHED"}
assert sum(b.select for b in rig.pose.bones) == 27
bpy.ops.object.mode_set(mode="OBJECT")
assert bpy.ops.emo_anim.make_proxy() == {"FINISHED"}
scene.emo_anim.audio_path = str(get_path("BEAT_AUDIO_ROOT") / "1/1_wayne_0_1_1.wav")
assert bpy.ops.emo_anim.attach_audio() == {"FINISHED"}
assert bpy.ops.emo_anim.attach_audio() == {"FINISHED"}
editor = scene.sequence_editor
assert len([s for s in editor.strips if s.get("emo_anim_audio")]) == 1

source = get_path("EMO_ANIM_SAMPLE_BVH")
header, motion = [], []
with source.open() as handle:
    for line in handle:
        if line.strip() == "MOTION":
            break
        header.append(line)
    for line in handle:
        if line.startswith("Frame Time:"):
            frame_time = float(line.split(":", 1)[1])
            break
    for _ in range(128):
        motion.append(next(handle))
cache = root / ".cache"
cache.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir=cache) as directory:
    directory = Path(directory)
    source_path, result_path = directory / "source.bvh", directory / "result.bvh"
    source_path.write_text("".join(header) + f"MOTION\nFrames: 128\nFrame Time: {frame_time}\n" + "".join(motion))
    result_path.write_text("".join(header) + f"MOTION\nFrames: 64\nFrame Time: {frame_time * 2}\n" + "".join(motion[::2]))
    scene.emo_anim.source_bvh = str(source_path)
    scene.emo_anim.generated_bvh = str(result_path)
    assert bpy.ops.emo_anim.load_motion(role="SOURCE") == {"FINISHED"}
    source_rig = bpy.context.active_object
    assert bpy.ops.emo_anim.load_motion(role="GENERATED") == {"FINISHED"}
    result_rig = bpy.context.active_object
    errors = []
    for frame in (1, 31, 63, 127):
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        # Remove intentional side-by-side displacement; compare common source times.
        shift = Vector((scene.emo_anim.comparison_spacing, 0, 0))
        for bone in source_rig.pose.bones:
            a = source_rig.matrix_world @ bone.head
            b = result_rig.matrix_world @ result_rig.pose.bones[bone.name].head
            errors.append((b - shift - a).length)
    maximum = max(errors)
    if maximum > 0.001:
        raise RuntimeError(f"Mixed-FPS comparison drift: {maximum}")
report = {"reference_joints": 75, "left_arm_selected_bones": 27,
          "audio_replace_check": "passed", "source_and_generated_import": "passed",
          "maximum_mixed_fps_joint_position_error_metres": maximum,
          "note": "Synthetic downsampled source tests viewer timebase, not model accuracy."}
(root / "blender_addons/viewer_test_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
