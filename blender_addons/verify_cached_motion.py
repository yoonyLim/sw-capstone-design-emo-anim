"""Cross-check exported ground-truth BVH against cached FK in Blender."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import bpy

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--comparison", type=Path, default=root / "runs/limb_smoke/blender")
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
directory = args.comparison.resolve()
comparison = json.loads((directory / "comparison.json").read_text())
skeleton = json.loads((root / "assets/skeletons/beat_skeleton.json").read_text())
# Find this source in the debug cache index; no torch/scipy is needed inside Blender.
cache = root / ".cache/limb_smoke"
rows = [json.loads(line) for line in (cache / "beat_validation.jsonl").read_text().splitlines()]
row = next(r for r in rows if r["motion_path"] == comparison["source_bvh"])
recording = Path(row["cache_directory"])
features = np.load(recording / "rotations_6d.npy")
translation = np.load(recording / "root_translation.npy")
offsets = np.load(recording / "offsets.npy")
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
bpy.ops.import_anim.bvh(filepath=str(directory / "ground_truth.bvh"), target="ARMATURE",
    global_scale=comparison["bvh_scale_for_blender"], frame_start=1, rotate_mode="NATIVE",
    axis_forward="-Z", axis_up="Y", update_scene_fps=True, update_scene_duration=True)
rig = bpy.context.active_object
errors = []
for frame in (1, 32, 64):
    index = comparison["target_start_frame"] + frame - 1
    first = features[index, :, :3]
    first = first / np.linalg.norm(first, axis=-1, keepdims=True)
    second = features[index, :, 3:]
    second = second - (first * second).sum(-1, keepdims=True) * first
    second /= np.linalg.norm(second, axis=-1, keepdims=True)
    rotations = np.stack((first, second, np.cross(first, second)), axis=-2)
    worlds, positions = [], []
    for i, joint in enumerate(skeleton["joints"]):
        parent = joint["parent"]
        worlds.append(rotations[i] if parent == -1 else worlds[parent] @ rotations[i])
        positions.append(translation[index] + offsets[i] if parent == -1 else positions[parent] + worlds[parent] @ offsets[i])
    bpy.context.scene.frame_set(frame)
    bpy.context.view_layer.update()
    for i, joint in enumerate(skeleton["joints"]):
        p = positions[i]
        expected = np.array((p[0], -p[2], p[1]))
        actual = np.array(rig.matrix_world @ rig.pose.bones[joint["name"]].head)
        errors.append(float(np.linalg.norm(actual - expected)))
report = {"frames_checked": [1, 32, 64], "joints": len(skeleton["joints"]),
          "maximum_joint_position_error_metres": max(errors),
          "tolerance_metres": 0.001, "note": "Cache -> BVH -> Blender world-space FK agreement; not learned reconstruction quality."}
(directory / "cache_blender_verification.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
if max(errors) > report["tolerance_metres"]:
    raise RuntimeError("Cached rotations/root offsets do not match Blender BVH playback")
