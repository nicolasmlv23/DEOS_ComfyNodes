"""Mesh clean-up used inside Blender by the Low poly step (blender_quad.py after Quad Remesher, blender_clean.py for the other methods):
a low poly must leave closed and joined, whatever made it.
- joins vertices that sit at the same place (cracks between pieces of the decimation),
- removes degenerate faces, loose vertices / edges and tiny floating pieces (Quad Remesher can leave a few faces apart from the body, next to a hole),
- fills every hole (a character is a closed shape),
- makes the face normals point outwards consistently (flipped faces look like holes in a viewer),
- smooth shading, with sharp edges only above 60 degrees (or where Quad Remesher marked them), so the export does not split every face.
Then Smart UV Project with the job's margin. Library only: nothing runs on import."""
import math

import bmesh
import bpy


def fix(obj) -> dict:
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    size = max(obj.dimensions) or 1.0
    n0 = (len(bm.verts), len(bm.faces))
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=size * 1e-5)
    bmesh.ops.dissolve_degenerate(bm, dist=size * 1e-7, edges=bm.edges)
    loose = [e for e in bm.edges if not e.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="EDGES")
    lv = [v for v in bm.verts if not v.link_faces]
    if lv:
        bmesh.ops.delete(bm, geom=lv, context="VERTS")
    # tiny floating pieces: under 0.3% of the faces (eyes and other real parts are bigger than that)
    seen, islands = set(), []
    for f in bm.faces:
        if f in seen:
            continue
        stack, part = [f], []
        seen.add(f)
        while stack:
            g = stack.pop()
            part.append(g)
            for e in g.edges:
                for h in e.link_faces:
                    if h not in seen:
                        seen.add(h)
                        stack.append(h)
        islands.append(part)
    small = max(8, int(len(bm.faces) * 0.003))
    junk = [f for part in islands if len(part) < small and len(islands) > 1 for f in part]
    if junk:
        bmesh.ops.delete(bm, geom=junk, context="FACES_ONLY")
        lv = [v for v in bm.verts if not v.link_faces]
        if lv:
            bmesh.ops.delete(bm, geom=lv, context="VERTS")
        le = [e for e in bm.edges if not e.link_faces]
        if le:
            bmesh.ops.delete(bm, geom=le, context="EDGES")
    filled = 0
    for _ in range(6):   # an edge with 3+ faces (where a hole meets a fold) blocks the fill: its faces go, then the holes are filled again
        nm = [e for e in bm.edges if len(e.link_faces) > 2]
        if nm:
            bad = list({f for e in nm for f in e.link_faces})
            bmesh.ops.delete(bm, geom=bad, context="FACES_ONLY")
            le = [e for e in bm.edges if not e.link_faces]
            if le:
                bmesh.ops.delete(bm, geom=le, context="EDGES")
            lv = [v for v in bm.verts if not v.link_faces]
            if lv:
                bmesh.ops.delete(bm, geom=lv, context="VERTS")
        holes = [e for e in bm.edges if e.is_boundary]
        if not holes:
            if nm:
                continue
            break
        r = bmesh.ops.holes_fill(bm, edges=holes, sides=0)
        new = r.get("faces") or []
        filled += len(new)
        if new:   # the new n-gons as triangles (an n-gon on a curved hole is not flat)
            bmesh.ops.triangulate(bm, faces=new)
        elif not nm:
            break
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    lim = math.radians(60)
    for f in bm.faces:
        f.smooth = True
    for e in bm.edges:
        if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > lim:
            e.smooth = False
    left = sum(1 for e in bm.edges if e.is_boundary)
    bm.to_mesh(me)
    bm.free()
    me.update()
    out = {"verts": [n0[0], len(me.vertices)], "faces": [n0[1], len(me.polygons)], "pieces_removed": sum(1 for p in islands if len(p) < small and len(islands) > 1), "holes_filled": filled, "open_edges_left": left}
    print("[Frame Runner] mesh fix", out)
    return out


def unwrap(obj, margin_px: float = 4.0) -> None:
    """Smart UV Project (66 degrees), margin in pixels of a 2048 texture."""
    for o in bpy.context.view_layer.objects:
        o.select_set(o == obj)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=1.15192, island_margin=float(margin_px) / 2048.0)
    bpy.ops.object.mode_set(mode="OBJECT")
