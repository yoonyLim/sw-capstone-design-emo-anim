"""Blender-side inspection tools. Does not train models or retarget rigs."""
bl_info = {
    "name": "Emo Anim Viewer", "author": "emo-anim project", "version": (0, 1, 0),
    "blender": (5, 1, 0), "location": "3D View > Sidebar > Emo Anim",
    "description": "Load motion, show body parts and compare training outputs",
    "category": "Animation",
}

from pathlib import Path
import math
import bpy
from bpy.props import StringProperty, FloatProperty, EnumProperty, PointerProperty
from mathutils import Vector, Matrix

COLORS = {
    "torso": (0.62, 0.67, 0.74, 1), "left_arm": (0.08, 0.65, 0.95, 1),
    "right_arm": (0.95, 0.25, 0.2, 1), "left_leg": (0.2, 0.8, 0.35, 1),
    "right_leg": (0.65, 0.3, 0.95, 1),
}


def classify(name):
    for side in ("Left", "Right"):
        if name.startswith(side):
            suffix = name[len(side):]
            if suffix.startswith(("Shoulder", "Arm", "ForeArm", "Hand")):
                return side.lower() + "_arm"
            if suffix.startswith(("UpLeg", "Leg", "Foot", "ForeFoot", "Toe")):
                return side.lower() + "_leg"
    return "torso"


def active_rig(context):
    obj = context.active_object
    if obj and obj.type == "ARMATURE":
        return obj
    if obj and obj.parent and obj.parent.type == "ARMATURE":
        return obj.parent
    return None


def project_root(context):
    addon = context.preferences.addons.get(__name__)
    return Path(addon.preferences.project_root) if addon and addon.preferences.project_root else None


def make_proxy(rig):
    """One weighted mesh; rest-space vertices follow the actual armature pose."""
    for obj in list(bpy.data.objects):
        if obj.get("emo_anim_proxy_for") == rig.name:
            bpy.data.objects.remove(obj, do_unlink=True)
    vertices, faces, face_parts, weights = [], [], [], {}
    sides = 8

    def segment(start, end, weight_bone, part):
        length = (end - start).length
        if length < 1e-7:
            return
        transform = (end - start).to_track_quat("Y", "Z").to_matrix().to_4x4()
        transform.translation = start
        begin = len(vertices)
        radius = max(0.001, min(0.015, length * 0.09))
        for y in (0.0, length):
            for i in range(sides):
                angle = i * math.tau / sides
                point = transform @ Vector((math.cos(angle) * radius, y, math.sin(angle) * radius))
                vertices.append(tuple(point))
        faces.append(tuple(begin + i for i in reversed(range(sides))))
        faces.append(tuple(begin + sides + i for i in range(sides)))
        for i in range(sides):
            n = (i + 1) % sides
            faces.append((begin + i, begin + n, begin + sides + n, begin + sides + i))
        face_parts.extend([list(COLORS).index(part)] * (sides + 2))
        weights.setdefault(weight_bone, []).extend(range(begin, begin + 2 * sides))

    for bone in rig.data.bones:
        if not bone.use_deform or bone.length < 1e-7:
            continue
        segment(bone.head_local, bone.tail_local, bone.name, classify(bone.name))
        # BVH shoulders/hips/fingers branch away from the parent's display tail.
        # Their rest offsets move with the parent; these tubes make those links visible.
        for child in bone.children:
            if (bone.tail_local - child.head_local).length > 1e-5:
                segment(bone.head_local, child.head_local, bone.name, classify(child.name))
    mesh = bpy.data.meshes.new(rig.name + "_LimbMesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    proxy = bpy.data.objects.new(rig.name + "_LimbColors", mesh)
    bpy.context.collection.objects.link(proxy)
    proxy.parent = rig
    proxy.matrix_parent_inverse = Matrix.Identity(4)
    proxy.matrix_basis = Matrix.Identity(4)
    proxy["emo_anim_proxy_for"] = rig.name
    for part, color in COLORS.items():
        material = bpy.data.materials.get("EmoAnim_" + part) or bpy.data.materials.new("EmoAnim_" + part)
        material.diffuse_color = color
        mesh.materials.append(material)
    for polygon, index in zip(mesh.polygons, face_parts):
        polygon.material_index = index
    for name, indices in weights.items():
        proxy.vertex_groups.new(name=name).add(indices, 1.0, "REPLACE")
    modifier = proxy.modifiers.new("FollowMotion", "ARMATURE")
    modifier.object = rig
    rig.show_in_front = True
    rig.data.display_type = "STICK"
    return proxy


def apply_view_settings(context):
    scene = context.scene
    scene.sync_mode = "AUDIO_SYNC"
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.shading.type = "SOLID"
                area.spaces.active.shading.color_type = "MATERIAL"
                area.spaces.active.clip_end = 1000


class EMO_Preferences(bpy.types.AddonPreferences):
    bl_idname = __name__
    project_root: StringProperty(name="Project Folder", subtype="DIR_PATH")

    def draw(self, context):
        self.layout.prop(self, "project_root")


class EMO_Settings(bpy.types.PropertyGroup):
    source_bvh: StringProperty(name="Source BVH", subtype="FILE_PATH")
    generated_bvh: StringProperty(name="Generated BVH", subtype="FILE_PATH")
    audio_path: StringProperty(name="WAV", subtype="FILE_PATH")
    scale: FloatProperty(name="BVH Scale", default=0.01, min=0.0001,
                         description="Source units to metres; 0.01 assumes centimetres")
    comparison_spacing: FloatProperty(name="Comparison Spacing", default=2.5, min=0.0)
    part: EnumProperty(name="Part", items=[("ALL", "All", "")] + [(name, name.replace("_", " ").title(), "") for name in COLORS])


class EMO_OT_reference(bpy.types.Operator):
    bl_idname = "emo_anim.load_reference"
    bl_label = "Load Reference FBX"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        root = project_root(context)
        path = root / "assets/skeletons/beat_reference.fbx" if root else None
        if path is None or not path.is_file():
            self.report({"ERROR"}, "Set Project Folder to the emo-anim repository")
            return {"CANCELLED"}
        existing = set(context.scene.objects)
        bpy.ops.import_scene.fbx(filepath=str(path), anim_offset=0.0)
        rigs = [o for o in context.scene.objects if o not in existing and o.type == "ARMATURE"]
        if not rigs:
            self.report({"ERROR"}, "No armature imported")
            return {"CANCELLED"}
        rig = rigs[0]
        rig["emo_anim_role"] = "reference_preview"
        make_proxy(rig)
        report_path = path.with_suffix(".export.json")
        if report_path.exists():
            import json
            info = json.loads(report_path.read_text(encoding="utf-8"))
            context.scene.render.fps = round(info["fps"])
            context.scene.render.fps_base = round(info["fps"]) / info["fps"]
            context.scene.frame_start = 1
            context.scene.frame_end = info["preview_frames"]
        context.view_layer.objects.active = rig
        apply_view_settings(context)
        self.report({"INFO"}, "Loaded source-motion reference preview; not a trained output")
        return {"FINISHED"}


class EMO_OT_motion(bpy.types.Operator):
    bl_idname = "emo_anim.load_motion"
    bl_label = "Load Motion"
    bl_options = {"REGISTER", "UNDO"}
    role: EnumProperty(items=[("SOURCE", "Source", ""), ("GENERATED", "Generated", "")])

    def execute(self, context):
        settings = context.scene.emo_anim
        raw_path = settings.source_bvh if self.role == "SOURCE" else settings.generated_bvh
        path = Path(bpy.path.abspath(raw_path))
        if not raw_path or not path.is_file() or path.suffix.lower() != ".bvh":
            self.report({"ERROR"}, "Choose an existing BVH file")
            return {"CANCELLED"}
        # Keep comparison outputs on the source scene's timebase.
        have_source = any(o.get("emo_anim_role") == "source" for o in context.scene.objects)
        settings_fps = self.role == "SOURCE" or not have_source
        bpy.ops.import_anim.bvh(filepath=str(path), target="ARMATURE",
            global_scale=settings.scale, frame_start=1, rotate_mode="NATIVE",
            axis_forward="-Z", axis_up="Y", update_scene_fps=settings_fps,
            use_fps_scale=not settings_fps, update_scene_duration=True)
        rig = context.active_object
        rig.name = "EmoAnim_" + self.role.title() + "_" + path.stem
        rig["emo_anim_role"] = self.role.lower()
        rig["emo_anim_path"] = str(path)
        if self.role == "GENERATED" and have_source:
            rig.location.x += settings.comparison_spacing
        make_proxy(rig)
        apply_view_settings(context)
        self.report({"INFO"}, "Motion loaded. Comparison requires matching recording/segment start.")
        return {"FINISHED"}


class EMO_OT_proxy(bpy.types.Operator):
    bl_idname = "emo_anim.make_proxy"
    bl_label = "Color Selected Skeleton"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        rig = active_rig(context)
        if rig is None:
            self.report({"ERROR"}, "Select an armature or its limb mesh")
            return {"CANCELLED"}
        if context.object and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        make_proxy(rig)
        apply_view_settings(context)
        return {"FINISHED"}


class EMO_OT_select(bpy.types.Operator):
    bl_idname = "emo_anim.select_part"
    bl_label = "Select Part Bones"

    def execute(self, context):
        rig = active_rig(context)
        if rig is None:
            self.report({"ERROR"}, "Select an armature or its limb mesh")
            return {"CANCELLED"}
        if context.object and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.select_all(action="DESELECT")
        rig.select_set(True)
        context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode="POSE")
        part = context.scene.emo_anim.part
        for bone in rig.pose.bones:
            bone.select = part == "ALL" or classify(bone.name) == part
        return {"FINISHED"}


class EMO_OT_audio(bpy.types.Operator):
    bl_idname = "emo_anim.attach_audio"
    bl_label = "Attach WAV at Frame 1"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        raw_path = context.scene.emo_anim.audio_path
        path = Path(bpy.path.abspath(raw_path))
        if not raw_path or not path.is_file() or path.suffix.lower() != ".wav":
            self.report({"ERROR"}, "Choose the matching WAV file")
            return {"CANCELLED"}
        editor = context.scene.sequence_editor_create()
        collection = editor.strips if hasattr(editor, "strips") else editor.sequences
        for strip in list(collection):
            if strip.get("emo_anim_audio"):
                collection.remove(strip)
        channel = max((strip.channel for strip in collection), default=0) + 1
        strip = collection.new_sound("EmoAnimAudio", str(path), channel=channel, frame_start=1)
        strip["emo_anim_audio"] = True
        apply_view_settings(context)
        return {"FINISHED"}


class EMO_PT_panel(bpy.types.Panel):
    bl_label = "Emo Anim Viewer"
    bl_idname = "EMO_PT_viewer"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Emo Anim"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.emo_anim
        prefs = context.preferences.addons.get(__name__)
        if prefs:
            layout.prop(prefs.preferences, "project_root")
        layout.operator("emo_anim.load_reference")
        layout.label(text="Reference is a source-motion preview.")
        layout.separator()
        layout.prop(settings, "scale")
        layout.prop(settings, "source_bvh")
        layout.operator("emo_anim.load_motion", text="Load Source BVH").role = "SOURCE"
        layout.prop(settings, "generated_bvh")
        layout.prop(settings, "comparison_spacing")
        layout.operator("emo_anim.load_motion", text="Load Generated BVH").role = "GENERATED"
        layout.separator()
        layout.prop(settings, "audio_path")
        layout.operator("emo_anim.attach_audio")
        layout.prop(settings, "part")
        layout.operator("emo_anim.select_part")
        layout.operator("emo_anim.make_proxy")
        layout.separator()
        for name in COLORS:
            layout.label(text=name.replace("_", " ").title())


CLASSES = (EMO_Preferences, EMO_Settings, EMO_OT_reference, EMO_OT_motion,
           EMO_OT_proxy, EMO_OT_select, EMO_OT_audio, EMO_PT_panel)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.emo_anim = PointerProperty(type=EMO_Settings)


def unregister():
    del bpy.types.Scene.emo_anim
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
