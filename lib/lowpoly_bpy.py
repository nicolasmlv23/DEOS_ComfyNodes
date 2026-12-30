"""Run with the DEOS bpy python: high.glb -> low.glb with Blender's collapse decimation (used when fast_simplification is not installed).
usage: python lowpoly_bpy.py -- src.glb dst.glb faces"""
import sys

import bpy

src, dst, faces = sys.argv[sys.argv.index("--") + 1:][:3]
faces = int(faces)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not meshes:
    raise SystemExit("no mesh in " + src)
bpy.ops.object.select_all(action="DESELECT")
for o in meshes:
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
if len(meshes) > 1:
    bpy.ops.object.join()
o = bpy.context.view_layer.objects.active
tri = sum(len(p.vertices) - 2 for p in o.data.polygons)
if tri > faces:
    m = o.modifiers.new("deos_decimate", "DECIMATE")
    m.decimate_type = "COLLAPSE"
    m.ratio = faces / tri
    m.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=m.name)
print("faces", tri, "->", sum(len(p.vertices) - 2 for p in o.data.polygons))
bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB", use_selection=True)
