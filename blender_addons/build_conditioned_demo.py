"""Build a four-way Blender comparison from a matched emotion export."""

import argparse
import json
from math import pi
from pathlib import Path
import sys

import bpy
from mathutils import Vector


def add_label(title, center, depth, size):
    lettering = bpy.data.curves.new(title, "FONT")
    lettering.body = title
    lettering.align_x = "CENTER"
    lettering.size = size
    text = bpy.data.objects.new(title, lettering)
    bpy.context.collection.objects.link(text)
    text.location = (center.x, depth, center.z)
    text.rotation_euler.x = pi / 2
    material = bpy.data.materials.get("Comparison Labels") or bpy.data.materials.new("Comparison Labels")
    material.diffuse_color = (0.76, 0.84, 0.98, 1.0)
    lettering.materials.append(material)


def load_rigs(scene, directory, metadata):
    targets = metadata["target_emotions"]
    if len(targets) != 2:
        raise ValueError("The comparison requires exactly two target emotions")
    prefix = "Style" if metadata["phase"] == "empirical_body_style_control" else "Target"
    variants = [
        (f"Original | {metadata['source_emotion'].title()}", "ground_truth.bvh", "SOURCE"),
        ("Reconstruction", "reconstruction.bvh", "GENERATED"),
        *((f"{prefix} | {emotion.title()}", variant["file"], "GENERATED") for emotion, variant in targets.items()),
    ]
    scene.emo_anim.scale = metadata["bvh_scale_for_blender"]
    scene.emo_anim.comparison_spacing = 0
    rigs = []
    for title, name, role in variants:
        if role == "SOURCE":
            scene.emo_anim.source_bvh = str(directory / name)
        else:
            scene.emo_anim.generated_bvh = str(directory / name)
        if bpy.ops.emo_anim.load_motion(role=role) != {"FINISHED"}:
            raise RuntimeError(f"Unable to import {name}")
        rig = bpy.context.active_object
        proxy = next(child for child in rig.children if child.get("emo_anim_proxy_for") == rig.name)
        rig.name = title
        proxy.name = title + " Limb Colors"
        proxy["emo_anim_proxy_for"] = rig.name
        rig["comparison_phase"] = metadata["phase"]
        rig["smoke_run"] = metadata["smoke_run"]
        if rig.animation_data and rig.animation_data.action:
            rig.animation_data.action.name = title
        rigs.append(rig)
    scene.emo_anim.generated_bvh = str(directory / "reconstruction.bvh")
    return rigs


def arrange(scene, rigs):
    # Sample poses across the clip so the opening camera also fits later motion.
    points = []
    largest_pose_width = 0
    for index in range(17):
        scene.frame_set(1 + round(index * (scene.frame_end - 1) / 16))
        bpy.context.view_layer.update()
        current = [[rig.matrix_world @ bone.head for bone in rig.pose.bones] for rig in rigs]
        all_current = [point for pose in current for point in pose]
        points.extend(all_current)
        largest_pose_width = max(largest_pose_width,
                                 max(point.x for point in all_current) - min(point.x for point in all_current))
    minimum = Vector([min(point[i] for point in points) for i in range(3)])
    maximum = Vector([max(point[i] for point in points) for i in range(3)])
    center_x = (minimum.x + maximum.x) / 2
    height = maximum.z - minimum.z
    spacing = max(largest_pose_width + 0.55, 1.8, height * 0.9)
    label_size = min(0.17, spacing / 9)
    label_height = minimum.z - label_size * 1.75
    for index, rig in enumerate(rigs):
        column = (index - (len(rigs) - 1) / 2) * spacing
        rig.location.x += column - center_x
        add_label(rig.name, Vector((column, 0, label_height)), minimum.y - 0.08, label_size)
    scene.frame_set(1)
    bpy.context.view_layer.update()
    center = Vector((0, (minimum.y + maximum.y) / 2, (maximum.z + label_height) / 2))
    width = (len(rigs) - 1) * spacing + max(maximum.x - minimum.x, spacing) + 0.40
    return center, width, maximum.z - label_height


def configure_camera(scene, center, width, height):
    camera_data = bpy.data.cameras.new("Comparison Camera")
    camera = bpy.data.objects.new(camera_data.name, camera_data)
    bpy.context.collection.objects.link(camera)
    camera.location = center + Vector((0, -max(8, width), 0))
    camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera_data.type = "ORTHO"
    scene.camera = camera
    scene.render.resolution_x = 1800
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    camera_data.ortho_scale = max(width, height * (1800 / 720) * 1.20)
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.use_sequencer = False
    scene.render.image_settings.file_format = "PNG"
    background = (0.055, 0.065, 0.09)
    scene.display.shading.color_type = "MATERIAL"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.background_type = "WORLD"
    scene.world = scene.world or bpy.data.worlds.new("Comparison World")
    scene.world.color = background
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            space.overlay.show_overlays = False
            space.shading.type = "SOLID"
            space.shading.color_type = "MATERIAL"
            space.shading.background_type = "VIEWPORT"
            space.shading.background_color = background
            space.region_3d.view_location = center
            space.region_3d.view_distance = width
            space.region_3d.view_rotation = camera.rotation_euler.to_quaternion()
            space.region_3d.view_perspective = "CAMERA"
            space.region_3d.view_camera_zoom = 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--render", action="store_true", help="Also render the first frame to comparison.png")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    directory = args.comparison.resolve()
    metadata = json.loads((directory / "comparison.json").read_text(encoding="utf-8"))
    if not hasattr(bpy.context.scene, "emo_anim"):
        raise RuntimeError("Start Blender with the installed Emo Anim Viewer and BVH importer enabled")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    rigs = load_rigs(scene, directory, metadata)
    fps = metadata["fps"]
    scene.render.fps = round(fps)
    scene.render.fps_base = round(fps) / fps
    scene.frame_start, scene.frame_end = 1, metadata["frames"]
    if any(tuple(round(frame) for frame in rig.animation_data.action.frame_range) != (1, scene.frame_end)
           for rig in rigs):
        raise RuntimeError("Imported actions have different time ranges")
    scene.emo_anim.audio_path = str(directory / "audio.wav")
    if bpy.ops.emo_anim.attach_audio() != {"FINISHED"}:
        raise RuntimeError("Unable to attach synchronized source audio")
    strip, = [strip for strip in scene.sequence_editor.strips if strip.get("emo_anim_audio")]
    if round(strip.left_handle) != 1 or round(strip.right_handle) != scene.frame_end + 1:
        raise RuntimeError("Source audio does not cover the motion timeline")
    strip.sound.pack()
    scene["recording_id"] = metadata["recording_id"]
    scene["source_emotion"] = metadata["source_emotion"]
    center, width, height = arrange(scene, rigs)
    configure_camera(scene, center, width, height)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = rigs[0]
    bpy.ops.wm.save_as_mainfile(filepath=str(directory / "comparison.blend"))
    if args.render:
        scene.render.filepath = str(directory / "comparison.png")
        bpy.ops.render.render(write_still=True)
    print(f"Saved {len(rigs)} synchronized armatures, {scene.frame_end} frames at {fps:g} FPS: {directory / 'comparison.blend'}")


if __name__ == "__main__":
    main()
