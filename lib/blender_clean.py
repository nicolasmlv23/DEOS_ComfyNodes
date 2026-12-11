"""Runs inside Blender, in the background (blender -b --factory-startup --python blender_clean.py -- <in.glb> <out.glb> <settings.json>), after a Low poly
made by ComfyUI (Reduce / Rebuild): closes and joins the mesh (blender_fix.fix), Smart UV with the job's margin, exports a .glb.
Any problem is written to <out.glb>.error."""
import json
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blender_fix  # noqa: E402

src, dst, cfg = sys.argv[sys.argv.index("--") + 1:][:3]
settings = json.load(open(cfg, encoding="utf-8"))


def fail(msg):
    open(dst + ".error", "w", encoding="utf-8").write(msg)
    sys.exit(0)


bpy.ops.wm.read_homefile(use_empty=True)
try:
    bpy.ops.import_scene.gltf(filepath=src)
except Exception as e:  # noqa: BLE001
    fail(f"Blender could not open the model: {e}")
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
if not meshes:
    fail("The model has no mesh")
for o in bpy.data.objects:
    o.select_set(o in meshes)
bpy.context.view_layer.objects.active = meshes[0]
bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")   # exported alone, a mesh must not lose a parent's transform
if len(meshes) > 1:
    bpy.ops.object.join()
obj = bpy.context.view_layer.objects.active
try:
    blender_fix.fix(obj)
except Exception as e:  # noqa: BLE001
    fail(f"The mesh could not be fixed: {e}")
try:
    blender_fix.unwrap(obj, settings.get("uv_margin", 4))
except Exception as e:  # noqa: BLE001   the fixed mesh is kept even if the unwrap fails
    print("[Frame Runner] Smart UV failed:", e)
    try:
        bpy.ops.object.mode_set(mode="OBJECT")
    except Exception:  # noqa: BLE001
        pass
for o in bpy.data.objects:
    o.select_set(o == obj)
try:
    bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB", use_selection=True)
except Exception as e:  # noqa: BLE001
    fail(f"The result could not be exported: {e}")
