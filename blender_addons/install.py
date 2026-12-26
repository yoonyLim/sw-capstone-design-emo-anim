"""Run in Blender background without --factory-startup to preserve preferences."""
from pathlib import Path
import zipfile
import json
import bpy

root = Path(__file__).resolve().parents[1]
package = root / "blender_addons" / "emo_anim_viewer.zip"
with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as archive:
    source = root / "blender_addons" / "emo_anim_viewer" / "__init__.py"
    archive.write(source, "emo_anim_viewer/__init__.py")
bpy.ops.preferences.addon_install(filepath=str(package), overwrite=True)
for module in ("io_anim_bvh", "io_scene_fbx", "emo_anim_viewer"):
    bpy.ops.preferences.addon_enable(module=module)
    if module not in bpy.context.preferences.addons:
        raise RuntimeError(f"Addon was not enabled: {module}")
bpy.context.preferences.addons["emo_anim_viewer"].preferences.project_root = str(root)
bpy.ops.wm.save_userpref()
report = {"blender": bpy.app.version_string, "enabled": ["io_anim_bvh", "io_scene_fbx", "emo_anim_viewer"],
          "project_root": str(root), "addon_package": str(package),
          "addon_directory": bpy.utils.user_resource("SCRIPTS", path="addons"),
          "note": "Existing preferences loaded; only these addons and project path were configured."}
(root / "blender_addons" / "installation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
