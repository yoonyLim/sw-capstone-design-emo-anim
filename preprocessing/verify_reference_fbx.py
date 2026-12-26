"""Blender round-trip check of exported joint positions on preview frames."""
import argparse
import json
from pathlib import Path
import sys


def main():
    import bpy
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset", type=Path, default=Path("assets/skeletons/beat_reference.fbx"))
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    bpy.ops.wm.open_mainfile(filepath=str(args.asset.with_suffix(".blend").resolve()))
    scene = bpy.context.scene
    source = next(o for o in scene.objects if o.type == "ARMATURE")
    frames = sorted({scene.frame_start, (scene.frame_start + scene.frame_end) // 2, scene.frame_end})
    reference = {}
    for frame in frames:
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        reference[frame] = {bone.name: (source.matrix_world @ bone.head).copy() for bone in source.pose.bones}
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.import_scene.fbx(filepath=str(args.asset.resolve()), anim_offset=0.0)
    imported = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    errors = {}
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        bpy.context.view_layer.update()
        if set(reference[frame]) != {b.name for b in imported.pose.bones}:
            raise RuntimeError("FBX round-trip changed joint names/count")
        errors[frame] = max(((imported.matrix_world @ bone.head) - reference[frame][bone.name]).length for bone in imported.pose.bones)
    report = {"joints": len(imported.pose.bones), "frames_checked": frames,
              "maximum_joint_position_error_metres": max(errors.values()),
              "frame_errors_metres": errors, "tolerance_metres": 0.001}
    args.asset.with_suffix(".roundtrip.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["maximum_joint_position_error_metres"] > report["tolerance_metres"]:
        raise RuntimeError("FBX round-trip joint position error exceeds tolerance")


if __name__ == "__main__":
    main()
