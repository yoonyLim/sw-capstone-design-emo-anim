"""Run with Blender --background --python this_file -- --scale 0.01."""
import argparse
import json
from pathlib import Path
import sys
import math


def main():
    import bpy
    from mathutils import Matrix, Vector
    parser = argparse.ArgumentParser(description="Export BEAT skeleton and a short BVH animation preview")
    parser.add_argument("--skeleton", type=Path, default=Path("assets/skeletons/beat_skeleton.json"))
    parser.add_argument("--output", type=Path, default=Path("assets/skeletons/beat_reference.fbx"))
    parser.add_argument("--scale", type=float, required=True, help="Source length units to metres; explicit to avoid hidden unit assumptions")
    parser.add_argument("--preview-frames", type=int, default=64)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if args.scale <= 0 or args.preview_frames < 0:
        parser.error("scale must be positive; preview frames must be nonnegative")
    skeleton = json.loads(args.skeleton.read_text(encoding="utf-8"))
    joints = skeleton["joints"]
    # BVH source Y-up -> Blender Z-up: (x, y, z) -> (x, -z, y).
    conversion = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
    convert_point = lambda v: conversion.to_3x3() @ (Vector(v) * args.scale)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    armature = bpy.data.armatures.new("BEAT_75")
    obj = bpy.data.objects.new("BEAT_Reference", armature)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    obj.show_in_front = True
    armature.display_type = "STICK"
    bpy.ops.object.mode_set(mode="EDIT")
    heads = []
    for index, joint in enumerate(joints):
        parent = joint["parent"]
        head = convert_point(joint["offset"])
        if parent >= 0:
            head += heads[parent]
        heads.append(head)
        bone = armature.edit_bones.new(joint["name"])
        bone.head = head
        children = [j for j in joints if j["parent"] == index]
        if children:
            direction = convert_point(children[0]["offset"])
        elif joint["end_sites"]:
            direction = convert_point(joint["end_sites"][0])
        else:
            direction = Vector((0, 0, 0.02))
        if direction.length < 1e-6:
            direction = Vector((0, 0, 0.02))
        bone.tail = head + direction
        if parent >= 0:
            bone.parent = armature.edit_bones[joints[parent]["name"]]
        bone.use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
    rest = [armature.bones[j["name"]].matrix_local.copy() for j in joints]
    frames = []
    frame_time = None
    with Path(skeleton["source_bvh"]).open() as handle:
        for line in handle:
            if line.strip().startswith("Frame Time:"):
                frame_time = float(line.split(":", 1)[1])
                break
        for line in handle:
            if len(frames) >= args.preview_frames:
                break
            if line.strip():
                values = [float(x) for x in line.split()]
                if len(values) != skeleton["channel_count"]:
                    raise ValueError("BVH motion channel count mismatch")
                frames.append(values)
    if frame_time is None:
        raise ValueError("Missing frame time")
    scene = bpy.context.scene
    scene.render.fps = 60
    scene.render.fps_base = 60 * frame_time
    scene.frame_start, scene.frame_end = 1, max(1, len(frames))
    for frame_index, values in enumerate(frames, 1):
        source_world, desired = [], []
        for index, joint in enumerate(joints):
            position = Vector(joint["offset"]) * args.scale
            rotation = Matrix.Identity(4)
            begin = joint["channel_start"]
            for channel, value in zip(joint["channels"], values[begin:begin + len(joint["channels"])]):
                if channel.endswith("position"):
                    position["XYZ".index(channel[0])] += value * args.scale
                elif channel.endswith("rotation"):
                    rotation = rotation @ Matrix.Rotation(math.radians(value), 4, channel[0])
            local = Matrix.Translation(position) @ rotation
            parent = joint["parent"]
            world = source_world[parent] @ local if parent >= 0 else local
            source_world.append(world)
            joint_world = conversion @ world @ conversion.inverted()
            # Align the BVH joint frame to the Blender rest bone frame.
            correction = Matrix.Translation(heads[index]).inverted() @ rest[index]
            desired.append(joint_world @ correction)
            basis = rest[index].inverted() @ (rest[parent] @ desired[parent].inverted() if parent >= 0 else Matrix.Identity(4)) @ desired[index]
            pose = obj.pose.bones[joint["name"]]
            pose.rotation_mode = "QUATERNION"
            pose.matrix_basis = basis
            for field in ("location", "rotation_quaternion", "scale"):
                pose.keyframe_insert(data_path=field, frame=frame_index, group=joint["name"])
        scene.frame_set(frame_index)
        bpy.context.view_layer.update()
        for index, joint in enumerate(joints):
            actual = obj.pose.bones[joint["name"]].matrix
            error = max(abs(actual[r][c] - desired[index][r][c]) for r in range(4) for c in range(4))
            if error > 0.001:
                raise RuntimeError(f"Pose/FK mismatch at frame {frame_index}, {joint['name']}: {error}")
    scene.frame_set(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.output.with_suffix(".blend").resolve()))
    bpy.ops.export_scene.fbx(filepath=str(args.output.resolve()), use_selection=True,
        object_types={"ARMATURE"}, add_leaf_bones=False, axis_forward="-Z", axis_up="Y",
        bake_anim=bool(frames), bake_anim_use_all_bones=True,
        bake_anim_use_nla_strips=False, bake_anim_use_all_actions=False,
        bake_anim_simplify_factor=0.0)
    record = {"source_bvh": skeleton["source_bvh"], "joints": len(joints),
              "source_units_to_metres": args.scale,
              "axis_transform": "source BVH Y-up to Blender Z-up: x,-z,y",
              "preview_frames": len(frames), "fps": 1 / frame_time,
              "fbx": str(args.output.resolve()),
              "pose_validation": "Blender pose matrices matched channel-order BVH forward kinematics within 0.001 for every preview frame",
              "note": "Reference/preview asset; no emotion embedding is encoded in the FBX. Scale is an explicit user/project assumption."}
    args.output.with_suffix(".export.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
