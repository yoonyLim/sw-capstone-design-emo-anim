"""Channel-aware BVH hierarchy parsing. Does not load the motion into memory."""
import hashlib
import json
from pathlib import Path


def read_bvh_header(path):
    path = Path(path)
    hierarchy = []
    frames = frame_time = None
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            text = line.strip()
            if text == "MOTION":
                break
            hierarchy.extend(text.split())
        else:
            raise ValueError(f"Missing MOTION section: {path}")
        for line in handle:
            text = line.strip()
            if text.startswith("Frames:"):
                frame_value = float(text.split(":", 1)[1])
                if not frame_value.is_integer():
                    raise ValueError(f"Non-integral frame count: {path}")
                frames = int(frame_value)
            elif text.startswith("Frame Time:"):
                frame_time = float(text.split(":", 1)[1])
                break
            elif text:
                raise ValueError(f"Invalid motion header: {path}")
    if not frames or frame_time is None or frame_time <= 0:
        raise ValueError(f"Invalid frame count/time: {path}")
    cursor = channel_count = 0
    joints = []

    def take(expected=None):
        nonlocal cursor
        if cursor >= len(hierarchy):
            raise ValueError(f"Truncated hierarchy: {path}")
        token = hierarchy[cursor]
        cursor += 1
        if expected is not None and token != expected:
            raise ValueError(f"Expected {expected}, got {token}: {path}")
        return token

    def node(parent):
        nonlocal channel_count
        kind = take()
        if kind not in ("ROOT", "JOINT"):
            raise ValueError(f"Expected joint, got {kind}")
        name = take()
        index = len(joints)
        joint = {"name": name, "parent": parent, "offset": None,
                 "channels": [], "channel_start": channel_count, "end_sites": []}
        joints.append(joint)
        take("{")
        while hierarchy[cursor] != "}":
            token = hierarchy[cursor]
            if token == "OFFSET":
                take()
                joint["offset"] = [float(take()) for _ in range(3)]
            elif token == "CHANNELS":
                take()
                count = int(take())
                joint["channel_start"] = channel_count
                joint["channels"] = [take() for _ in range(count)]
                valid = {axis + suffix for axis in "XYZ" for suffix in ("position", "rotation")}
                if any(c not in valid for c in joint["channels"]):
                    raise ValueError(f"Unsupported channels: {name}")
                channel_count += count
            elif token == "JOINT":
                node(index)
            elif token == "End":
                take("End"); take("Site"); take("{"); take("OFFSET")
                joint["end_sites"].append([float(take()) for _ in range(3)])
                take("}")
            else:
                raise ValueError(f"Unexpected hierarchy token {token}: {path}")
        take("}")
        if joint["offset"] is None:
            raise ValueError(f"Missing offset: {name}")

    take("HIERARCHY")
    node(-1)
    if cursor != len(hierarchy) or len({j["name"] for j in joints}) != len(joints):
        raise ValueError(f"Extra hierarchy data or duplicate joint names: {path}")
    skeleton = {"schema_version": 1, "joints": joints, "channel_count": channel_count}
    skeleton["topology_signature"] = signature([
        {k: j[k] for k in ("name", "parent", "channels")} for j in joints])
    skeleton["skeleton_signature"] = signature(joints)
    return {"path": str(path.resolve()), "frames": frames, "frame_time": frame_time,
            "fps": 1.0 / frame_time, "duration_seconds": frames * frame_time,
            "skeleton": skeleton}


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def body_parts(skeleton):
    """Assign outputs once; allow shared spine/pelvis input context."""
    names = [j["name"] for j in skeleton["joints"]]
    parts = {part: [] for part in ("torso", "left_arm", "right_arm", "left_leg", "right_leg")}
    for index, name in enumerate(names):
        part = "torso"
        for side in ("Left", "Right"):
            if name.startswith(side):
                tail = name[len(side):]
                if tail.startswith(("Shoulder", "Arm", "ForeArm", "Hand")):
                    part = side.lower() + "_arm"
                elif tail.startswith(("UpLeg", "Leg", "Foot", "ForeFoot", "Toe")):
                    part = side.lower() + "_leg"
                else:
                    raise ValueError(f"Unrecognized limb joint: {name}")
        parts[part].append(index)
    if any(not indices for indices in parts.values()):
        raise ValueError("Expected torso and four limbs; use a dataset-specific mapping")
    context = {"torso": [], "left_arm": ["Spine3"], "right_arm": ["Spine3"],
               "left_leg": ["Hips"], "right_leg": ["Hips"]}
    return {"schema_version": 1, "topology_signature": skeleton["topology_signature"],
            "parts": {part: {"output_indices": ids,
                              "output_names": [names[i] for i in ids],
                              "context_indices": [names.index(n) for n in context[part]],
                              "context_names": context[part]} for part, ids in parts.items()}}
