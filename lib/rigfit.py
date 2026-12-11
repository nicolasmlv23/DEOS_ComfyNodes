"""Frame Runner rig fitting (runs with bpy, Blender as a Python module, in its own environment: no Blender install is used).

    python rigfit.py <base.blend> <target.glb> <out.fbx> [iterations] [smooth]

The base .blend holds ONE generic character: an armature (your hierarchy, names, rolls) and the mesh skinned to it, in the same T-pose
the characters are made from. The target is a new character built on that template. Steps:
  1. align: the base is scaled onto the target by its width (hand to hand in the T-pose; or by height) and moved (feet on the floor, centred);
  2. fit: the base mesh is pulled onto the target surface a few times (closest point, displacements smoothed over the mesh, so it stays
     in one piece); every bone head / tail moves with the base vertices around it (inverse distance), so the joints stay inside the volume
     (move_bones off: the bones stay exactly where the base has them, not scaled, not moved; the fit then serves the weights alone);
  (the target's vertices split at the UV seams by the .glb are joined again first)
  2b. (optional, off: tried and it pulled elbows into the sleeves) center each joint in the cut across its limb
  3. weights: copied from the fitted base mesh to the target (Data Transfer, nearest face, interpolated), normalized, 4 per vertex;
     or (weights="auto") Blender's Automatic Weights (bone heat), (weights="voxel") Frame Runner's own voxel skinning (voxelskin.py:
     distances inside the volume, numpy + scipy, runs anywhere), or (weights="vhd") the Voxel Heat Diffuse Skinning add-on's own
     solver (vhd.exe of the user's installed add-on, run on files in a temporary folder of this run);
  4. export: the armature + the target mesh only, as .fbx (no animation, no leaf bones)."""
import sys

import bpy
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree


def _name_images():
    """Embedded pictures need a file name with its extension: a .glb's pictures have none, and FBX readers (three.js, engines) then skip
    the texture (the model shows black / see-through)."""
    import re
    for im in bpy.data.images:
        if im.source == "FILE" and not re.search(r"\.(png|jpe?g|tga|bmp|tiff?)$", im.filepath or "", re.I):
            if im.file_format not in ("PNG", "JPEG"):
                im.file_format = "PNG"
            im.filepath_raw = "//" + re.sub(r"[^A-Za-z0-9_-]", "_", im.name) + (".jpg" if im.file_format == "JPEG" else ".png")


def log(*a):
    print("[rigfit]", *a, flush=True)


def world_verts(o):
    m = np.array(o.matrix_world)
    v = np.empty(len(o.data.vertices) * 3)
    o.data.vertices.foreach_get("co", v)
    v = v.reshape(-1, 3)
    return (v @ m[:3, :3].T) + m[:3, 3]


def neighbours(o):
    """The mesh edges both ways (a -> b, b -> a) and each vertex's count: what smooth() averages over."""
    n = len(o.data.vertices)
    e = np.empty(len(o.data.edges) * 2, dtype=np.int64)
    o.data.edges.foreach_get("vertices", e)
    e = e.reshape(-1, 2)
    src, dst = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])
    cnt = np.bincount(src, minlength=n).astype(np.float64)
    return src, dst, cnt


def smooth(d, nb, it):
    """Half the move of each vertex, half its neighbours' average, `it` times: the fit stays smooth and in one piece."""
    src, dst, cnt = nb
    has = cnt > 0
    for _ in range(it):
        acc = np.zeros_like(d)
        np.add.at(acc, src, d[dst])
        avg = d.copy()
        avg[has] = acc[has] / cnt[has, None]
        d = (d + avg) * 0.5
    return d


def _vhd_exe():
    """vhd(.exe) of the Voxel Heat Diffuse Skinning add-on installed in the user's Blender (the newest version folder that has it);
    FR_VHD (an environment variable) can point to it instead."""
    import glob
    import os
    import platform
    if os.environ.get("FR_VHD") and os.path.isfile(os.environ["FR_VHD"]):
        return os.environ["FR_VHD"]
    sysname, mach = platform.system(), platform.machine().lower()
    arch = "x64" if mach.endswith(("amd64", "x86_64")) else "arm64" if mach.endswith(("arm64", "aarch64")) else "x86"
    exe = "vhd.exe" if sysname == "Windows" else "vhd"
    roots = [os.path.join(os.environ.get("APPDATA", ""), "Blender Foundation", "Blender"), os.path.expanduser("~/.config/blender"),
             os.path.expanduser("~/Library/Application Support/Blender")]
    found = []
    for r in roots:
        for d in glob.glob(os.path.join(r, "*", "scripts", "addons", "voxel_skinning", "bin", sysname)):
            for c in (os.path.join(d, arch, exe), os.path.join(d, exe)):
                if os.path.isfile(c):
                    found.append(c)
    def ver(p):
        try:
            return tuple(int(x) for x in p.replace("\\", "/").split("/Blender/")[1].split("/")[0].split("."))
        except Exception:  # noqa: BLE001
            return (0,)
    return max(found, key=ver) if found else ""


def end_bone(b):
    """An end bone, which runs on to the surface and owns the volume past its start (voxelskin: the head, a hand or toe tip): no deform
    bone below it, and the only deforming branch of its parent. A helper bone added beside others (on the hips, along the spine) is
    a leaf too, but it shares its parent: it only weighs by distance, it never takes the volume around it."""
    if any(c.use_deform for c in b.children_recursive):
        return False
    p = b.parent
    if p is None:
        return True
    branches = [c for c in p.children if c.use_deform or any(cc.use_deform for cc in c.children_recursive)]
    return len(branches) <= 1


def own_voxel_weights(arm, tgt, resolution=128, falloff=0.05):
    """Frame Runner's voxel skinning (voxelskin.py) on the target: one vertex group per deform bone."""
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import voxelskin
    mw = tgt.matrix_world
    me = tgt.data
    V = np.array([tuple(mw @ v.co) for v in me.vertices])
    me.calc_loop_triangles()
    F = np.array([tuple(t.vertices) for t in me.loop_triangles], int)
    E = np.array([tuple(e.vertices) for e in me.edges], int)
    bones = [(b.name, np.array(tuple(arm.matrix_world @ b.head_local)), np.array(tuple(arm.matrix_world @ b.tail_local)),
              end_bone(b), b.parent.name if b.parent else None) for b in arm.data.bones if b.use_deform]
    if not bones:
        raise RuntimeError("The base rig has no deform bones")
    names, W = voxelskin.solve(V, F, bones, resolution=resolution, falloff=falloff, influence=LIMIT[0], edges=E, log=log)
    for g in list(tgt.vertex_groups):
        tgt.vertex_groups.remove(g)
    for k, name in enumerate(names):
        g = tgt.vertex_groups.new(name=name)
        col = W[:, k]
        for i in np.nonzero(col > 1e-4)[0]:
            g.add([int(i)], float(col[i]), "REPLACE")


def voxel_weights(arm, tgt, resolution=128, loops=5, samples=64, influence=4, falloff=0.2):
    """The Voxel Heat Diffuse Skinning add-on's solver on the target (its file formats, run from a temporary folder of this run)."""
    import os
    import subprocess
    import tempfile
    exe = _vhd_exe()
    if not exe:
        raise RuntimeError("Voxel Heat Diffuse Skinning is not installed in your Blender (scripts/addons/voxel_skinning)")
    work = tempfile.mkdtemp(prefix="fr_vhd_", dir=os.path.dirname(os.path.abspath(out_path[0])) if out_path else None)
    mw = tgt.matrix_world
    with open(os.path.join(work, "untitled-mesh.txt"), "w", encoding="utf-8") as f:
        f.write("# voxel heat diffuse mesh export.\n")
        for v in tgt.data.vertices:
            w = mw @ v.co
            f.write(f"v,{w[0]},{w[1]},{w[2]}\n")
        for p in tgt.data.polygons:
            f.write("f" + "".join(f",{i}" for i in p.vertices) + "\n")
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    n = 0
    with open(os.path.join(work, "untitled-bone.txt"), "w", encoding="utf-8") as f:
        f.write("# voxel heat diffuse bone export.\n")
        for b in arm.data.edit_bones:
            if b.use_deform:
                h, t = arm.matrix_world @ b.head, arm.matrix_world @ b.tail
                f.write("b,{},{},{},{},{},{},{}\n".format(b.name.replace(",", "\\;"), h[0], h[1], h[2], t[0], t[1], t[2]))
                n += 1
    bpy.ops.object.mode_set(mode="OBJECT")
    if not n:
        raise RuntimeError("The base rig has no deform bones")
    r = subprocess.run([exe, "untitled-mesh.txt", "untitled-bone.txt", "untitled-weight.txt", str(resolution), str(loops), str(samples),
                        str(influence), str(falloff), "n", "n"], cwd=work, capture_output=True, text=True)
    log((r.stdout or "")[-600:])
    wf = os.path.join(work, "untitled-weight.txt")
    if not os.path.isfile(wf):
        raise RuntimeError("Voxel skinning gave no weights: " + ((r.stderr or r.stdout or "").strip().splitlines() or ["?"])[-1])
    for g in list(tgt.vertex_groups):
        tgt.vertex_groups.remove(g)
    bones = []
    with open(wf, encoding="utf-8") as f:
        for line in f:
            tk = line.strip("\r\n").split(",")
            if tk[0] == "b":
                name = tk[1].replace("\\;", ",")
                bones.append(tgt.vertex_groups.new(name=name))
            elif tk[0] == "w":
                bones[int(tk[2])].add([int(tk[1])], float(tk[3]), "REPLACE")
    import shutil
    shutil.rmtree(work, ignore_errors=True)


def arm_depth(P):
    """Front / back middle of a T-pose character's arms: the middle of the arm's cross-section (forearm and upper arm, the hands left out),
    slice by slice, both arms. A hand that hooks forward or down, or a rough mesh, no longer pulls it (the hands' tips used to set it).
    P: (n, 3) points as (side, depth, up). None when the arms cannot be found."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    if not len(x):
        return None
    cx, half = (x.max() + x.min()) / 2, (x.max() - x.min()) / 2
    if half <= 0:
        return None
    mids = []
    for sgn in (1, -1):
        r = sgn * (x - cx) / half
        tip = r > 0.9
        if tip.sum() < 5:
            continue
        hz = np.median(z[tip])
        band = np.abs(z - hz) < 0.12 * half
        for a in np.linspace(0.5, 0.82, 7)[:-1]:
            sel = (r >= a) & (r < a + 0.32 / 6) & band
            if sel.sum() >= 10:
                mids.append((np.percentile(y[sel], 5) + np.percentile(y[sel], 95)) / 2)
    return float(np.median(mids)) if mids else None


out_path = []
LIMIT = [4]   # bones per vertex (max_influence)


def torso_center(arm, nh, nt, heads, tv):
    """Align model, bones kept: the character was moved so its hands meet the rig's hands. Now the spine, the legs and the head (every bone
    but the arms) go front / back to the middle of the character's LEGS (the torso is not measured: backpacks, vests, bellies and capes
    move it from one character to the next); the arms stay where they are, on the hands, and the bone that carries each arm (clavicle)
    keeps its tail on the arm."""
    names = [b.name for b in arm.data.bones]
    parent = {b.name: (b.parent.name if b.parent else None) for b in arm.data.bones}
    idx = {n: i for i, n in enumerate(names)}
    w = float(np.ptp(tv[:, 0])) or 1.0
    thr = 0.06 * w   # a bone this far from the middle (sideways) belongs to an arm
    arm_set, roots = set(), set()
    for i in np.argsort(np.abs(heads[:, 0]))[-4:]:   # the hands: up the chain while the bones stay out to the side
        n = names[i]
        while n and abs(heads[idx[n], 0]) > thr:
            arm_set.add(n)
            top = n
            n = parent[n]
        roots.add(top)
    for b in arm.data.bones:   # the arms' other bones (thumbs, fingers)
        if any(a.name in roots for a in b.parent_recursive):
            arm_set.add(b.name)
    if not roots:
        return
    rest = [i for i, n in enumerate(names) if n not in arm_set]
    # measured on the legs, between the feet and the hips: a backpack, a belly, a vest or a cape change the torso from one character to
    # the next, the legs hardly ever do
    root = next((i for i, n in enumerate(names) if parent[n] is None), None)
    root_z = heads[root, 2] if root is not None else float(np.median(heads[rest, 2]))
    z0 = tv[:, 2].min()
    lo_z, hi_z = z0 + 0.5 * (root_z - z0), z0 + 0.85 * (root_z - z0)   # shins and knees: above the shoes (they reach forward), below the hips
    mids = []
    for z in np.linspace(lo_z, hi_z, 6):   # slice by slice, each leg on its own: the middle of its cross-section
        for sgn in (1, -1):
            sl = tv[(np.abs(tv[:, 2] - z) < 0.01 * w) & (sgn * tv[:, 0] > 0.01 * w) & (sgn * tv[:, 0] < 0.35 * w)]
            if len(sl) >= 12:
                mids.append((np.percentile(sl[:, 1], 3) + np.percentile(sl[:, 1], 97)) / 2)
    if len(mids) < 4:
        log("body centre: legs not found, bones kept")
        return
    mid = float(np.median(mids))
    leg_b = [i for i in rest if lo_z - 0.05 * w <= heads[i, 2] <= hi_z + 0.05 * w and i != root]
    ref = leg_b or rest
    d = float(mid - np.median(heads[ref, 1]))
    for i in rest:
        nh[i, 1] += d
        nt[i, 1] += d
    for r in roots:   # the bone that carries the arm keeps its tail on the arm's start
        p = parent[r]
        if p is not None and p not in arm_set:
            nt[idx[p]] = nh[idx[r]]
    log(f"body centre (legs): spine, legs and head moved {d * 100:+.1f} cm front/back, {len(arm_set)} arm bones kept on the hands")


def main(base, target, out, iters=4, sm=12, center=0.0, scale_by="width", move_bones=True, align=True, weights="transfer", limit=4):
    out_path[:] = [out]
    LIMIT[0] = max(1, min(8, int(limit)))
    bpy.ops.wm.open_mainfile(filepath=base)
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if len(arms) != 1:
        raise SystemExit(f"The base .blend must have exactly one armature (found {len(arms)})")
    arm = arms[0]
    arm.data.pose_position = "REST"
    skinned = [o for o in bpy.data.objects if o.type == "MESH" and any(m.type == "ARMATURE" and m.object == arm for m in o.modifiers)]
    if not skinned:
        raise SystemExit("The base .blend has no mesh skinned to its armature (an Armature modifier)")
    if len(skinned) > 1:   # one body: join a copy of every skinned part
        bpy.ops.object.select_all(action="DESELECT")
        for o in skinned:
            o.select_set(True)
        bpy.context.view_layer.objects.active = skinned[0]
        bpy.ops.object.join()
    body = skinned[0]
    for o in [o for o in bpy.data.objects if o not in (arm, body)]:
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.context.view_layer.update()

    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=target)
    parts = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    if not parts:
        raise SystemExit("The target has no mesh")
    for o in parts:   # out of the glTF's nodes (the app's .glb keeps its height / floor in a root node), keeping where they are
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    bpy.ops.object.select_all(action="DESELECT")
    for o in parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    if len(parts) > 1:
        bpy.ops.object.join()
    tgt = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for o in [o for o in bpy.data.objects if o not in before and o != tgt]:
        bpy.data.objects.remove(o, do_unlink=True)
    tgt.name = "Body"
    bm = bmesh.new()   # a .glb splits every UV seam (one UV per vertex): joined again, the UVs stay per corner, as the .fbx keeps them
    bm.from_mesh(tgt.data)
    n0 = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=max(tgt.dimensions) * 1e-6)
    bm.to_mesh(tgt.data)
    bm.free()
    try:
        bpy.ops.object.shade_smooth_by_angle(angle=1.0472)
    except Exception:  # noqa: BLE001
        pass
    log(f"target welded: {n0} -> {len(tgt.data.vertices)} vertices")

    # 1. align the base (armature + body) to the target: height, floor, centre
    bv, tv = world_verts(body), world_verts(tgt)
    bh, th = np.ptp(bv[:, 2]), np.ptp(tv[:, 2])
    bw, tw = np.ptp(bv[:, 0]), np.ptp(tv[:, 0])
    if not move_bones:   # the base rig as it is: the characters are sized like it (Generate, by width), so nothing moves or scales
        s = 1.0
    elif scale_by == "height":
        s = th / bh if bh > 1e-6 else 1.0
    else:   # width: hand to hand in the T-pose (heads, hats and crests change from one character to the next; the arms' span does not)
        s = tw / bw if bw > 1e-6 else 1.0
    log(f"scale by {scale_by}: base {bw:.3f} wide {bh:.3f} tall, target {tw:.3f} wide {th:.3f} tall")
    bc = np.array([(bv[:, 0].min() + bv[:, 0].max()) / 2, (bv[:, 1].min() + bv[:, 1].max()) / 2, bv[:, 2].min()])
    tc = np.array([(tv[:, 0].min() + tv[:, 0].max()) / 2, (tv[:, 1].min() + tv[:, 1].max()) / 2, tv[:, 2].min()])
    log(f"scale {s:.3f}")

    eb_mw = np.array(arm.matrix_world)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    ebs = arm.data.edit_bones
    heads = np.array([eb_mw[:3, :3] @ np.array(b.head) + eb_mw[:3, 3] for b in ebs])
    tails = np.array([eb_mw[:3, :3] @ np.array(b.tail) + eb_mw[:3, 3] for b in ebs])
    bpy.ops.object.mode_set(mode="OBJECT")
    if not move_bones:
        bc = tc = np.zeros(3)
    if not move_bones and align:
        # the character goes to the rig, not the reverse: moved (never scaled) so its hands meet the rig's hands. Front / back and left /
        # right from the hands (a beak, a tail or a hat would move the box), the feet stay on the floor
        hb = heads[np.argsort(np.abs(heads[:, 0]))[-4:]]   # the bones furthest out: hands / fingers
        w = np.ptp(tv[:, 0])
        hand = (tv[:, 0] > tv[:, 0].max() - 0.06 * w) | (tv[:, 0] < tv[:, 0].min() + 0.06 * w)
        dx = (hb[:, 0].max() + hb[:, 0].min()) / 2 - (tv[:, 0].max() + tv[:, 0].min()) / 2
        ad = arm_depth(tv[:, [0, 1, 2]])   # the middle of the arms' cross-section (not the hands' tips: a hooked hand or a rough mesh)
        dy = float(np.median(hb[:, 1])) - (ad if ad is not None else float(np.median(tv[hand, 1])))
        tgt.location = (tgt.location.x + dx, tgt.location.y + dy, tgt.location.z)
        bpy.context.view_layer.update()
        bpy.ops.object.select_all(action="DESELECT")
        tgt.select_set(True)
        bpy.context.view_layer.objects.active = tgt
        bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)
        tv = world_verts(tgt)
        bpy.context.view_layer.objects.active = arm
        log(f"character moved to the rig's hands: {dx * 100:+.1f} cm sideways, {dy * 100:+.1f} cm front/back")
    heads, tails = (heads - bc) * s + tc, (tails - bc) * s + tc
    v0 = (bv - bc) * s + tc   # the base body, aligned (world space)

    # 2. fit: pull the base body onto the target, smoothly; joints follow
    dg = bpy.context.evaluated_depsgraph_get()
    # from the mesh data itself (world space), not through the depsgraph: a target from some pipelines (a textured .glb) is not always
    # found there ("Cannot get a mesh from object") and the fit stopped
    tvw0 = world_verts(tgt)
    if not len(tgt.data.polygons):
        raise SystemExit("The model has no faces to fit the rig to")
    bvh = BVHTree.FromPolygons([tuple(p) for p in tvw0], [tuple(p.vertices) for p in tgt.data.polygons])
    nb = neighbours(body)
    v = v0.copy()
    for k in range(iters):
        near = np.array([bvh.find_nearest(Vector(p))[0] or Vector(p) for p in v])
        d = smooth(near - v, nb, sm)
        v = v + d * (0.6 if k < iters - 1 else 1.0)
        log(f"fit {k + 1}/{iters}: mean move {np.linalg.norm(d, axis=1).mean():.4f}")
    disp = v - v0
    kd = KDTree(len(v0))
    for i, p in enumerate(v0):
        kd.insert(Vector(p), i)
    kd.balance()

    def moved(p):
        hits = kd.find_n(Vector(p), 300)   # a wide, soft average: the joint keeps its place inside the limb as in the base (24 / 1/d^2 pulled elbows ~2 cm down)
        w = np.array([1.0 / max(h[2], 1e-4) for h in hits])
        dd = np.array([disp[h[1]] for h in hits])
        return p + (dd * w[:, None]).sum(axis=0) / w.sum()

    if move_bones:
        nh = np.array([moved(p) for p in heads])
        nt = np.array([moved(p) for p in tails])
    else:   # bones as in the base (only scaled and placed): the fit is used for the weights alone
        nh, nt = heads.copy(), tails.copy()
    if center and move_bones:   # each joint to the middle of the character's limb around it (the cut across the bone), along the bone it stays put
        tvw = world_verts(tgt)
        tkd = KDTree(len(tvw))
        for i, p in enumerate(tvw):
            tkd.insert(Vector(p), i)
        tkd.balance()
        parents = [arm.data.bones[n].parent.name if arm.data.bones[n].parent else None for n in [b.name for b in arm.data.bones]]
        order = [b.name for b in arm.data.bones]
        for i, n in enumerate(order):
            if parents[i] is None:
                continue   # the root (hip) stays where the fit put it
            h, t = nh[i], nt[i]
            ax = t - h
            ln = np.linalg.norm(ax)
            if ln < 1e-6:
                continue
            ax /= ln
            loc, _, _, d0 = bvh.find_nearest(Vector(h))
            if loc is None or not d0:
                continue
            r = max(d0 * 2.5, ln * 0.25)
            ids = np.array([j for _, j, _ in tkd.find_range(Vector(h), r)], dtype=np.int64)
            if len(ids) < 12:
                continue
            q = tvw[ids] - h
            along = q @ ax
            sl = np.abs(along) < max(d0 * 0.6, ln * 0.12)   # a thin cut across the bone
            if sl.sum() < 8:
                continue
            perp = q[sl] - np.outer(along[sl], ax)
            nh[i] = h + perp.mean(axis=0) * center
        for i, n in enumerate(order):   # tails: to the connected child's head, or moved with their own head
            kids = [j for j, pp in enumerate(parents) if pp == n]
            nt[i] = nh[kids[0]] if len(kids) == 1 else nt[i] + (nh[i] - np.array([moved(heads[i])][0]))
    if not move_bones and align:
        torso_center(arm, nh, nt, heads, world_verts(tgt))
    inv = np.linalg.inv(eb_mw)
    bpy.ops.object.mode_set(mode="EDIT")
    names = [b.name for b in arm.data.edit_bones]
    for i, n in enumerate(names):
        b = arm.data.edit_bones[n]
        roll = b.roll
        b.head = Vector(inv[:3, :3] @ nh[i] + inv[:3, 3])
        b.tail = Vector(inv[:3, :3] @ nt[i] + inv[:3, 3])
        b.roll = roll
    for b in arm.data.edit_bones:   # connected bones keep their joint shared
        if b.use_connect and b.parent:
            b.head = b.parent.tail
    bpy.ops.object.mode_set(mode="OBJECT")

    # the fitted base body (in world space) gives the weights
    for o in (body,):
        for m in list(o.modifiers):
            if m.type == "ARMATURE":
                o.modifiers.remove(m)
    body.parent = None
    body.matrix_world = __import__("mathutils").Matrix.Identity(4)
    body.data.vertices.foreach_set("co", v.ravel())
    body.data.update()

    # 3. weights: base body -> target (or Blender's Automatic Weights / the Voxel Heat Diffuse solver on the target itself)
    if weights in ("auto", "voxel", "vhd"):
        bpy.data.objects.remove(body, do_unlink=True)
        bpy.ops.object.select_all(action="DESELECT")
        if weights in ("voxel", "vhd"):
            own_voxel_weights(arm, tgt) if weights == "voxel" else voxel_weights(arm, tgt, influence=LIMIT[0])
            tgt.parent = arm
            tgt.matrix_parent_inverse = arm.matrix_world.inverted()
            tgt.modifiers.new("Armature", "ARMATURE").object = arm
        else:
            tgt.select_set(True); arm.select_set(True)
            bpy.context.view_layer.objects.active = arm
            bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        bpy.context.view_layer.objects.active = tgt
        bpy.ops.object.select_all(action="DESELECT")
        tgt.select_set(True)
        if tgt.vertex_groups:
            bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=LIMIT[0])
            bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
        log(f"weights: {weights}, {len(tgt.vertex_groups)} groups")
    else:
        _transfer(body, tgt, arm)
    tgt.parent = arm
    tgt.matrix_parent_inverse = arm.matrix_world.inverted()
    if not any(m.type == "ARMATURE" for m in tgt.modifiers):
        tgt.modifiers.new("Armature", "ARMATURE").object = arm
    arm.data.pose_position = "POSE"
    for pb in arm.pose.bones:   # rest pose = the fitted T-pose
        pb.matrix_basis.identity()

    # 4. export
    _name_images()
    if out.lower().endswith(".glb"):   # DEOS: a rigged, textured .glb for the game (armature + skinned mesh, textures inside)
        bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", use_selection=False, export_skins=True, export_animations=False,
                                  export_morph=False, export_yup=True, export_apply=False)
    else:
        bpy.ops.export_scene.fbx(filepath=out, use_selection=False, use_visible=False, use_active_collection=False,
                                 object_types={"ARMATURE", "MESH"}, add_leaf_bones=False, bake_anim=False,
                                 path_mode="COPY", embed_textures=True, mesh_smooth_type="FACE")
    log(f"saved {out}: {len(names)} bones, {len(tgt.data.vertices)} vertices")


def _fold_orphans(arm, tgt):
    """Weights copied for bones the rig no longer has (a base body still painted for thumbs that were removed from the armature): each such
    vertex gives that weight to the nearest bone that is there (the thumb's to the palm), so nothing stays behind when the rig moves."""
    bones = [b for b in arm.data.bones if b.use_deform]
    have = {b.name for b in bones}
    orphans = [g for g in tgt.vertex_groups if g.name not in have]
    if not orphans:
        return
    mw = arm.matrix_world
    H = np.array([tuple(mw @ b.head_local) for b in bones])
    T = np.array([tuple(mw @ b.tail_local) for b in bones])
    gi = {g.index: g for g in orphans}
    moved = 0
    for v in tgt.data.vertices:
        w = sum(g.weight for g in v.groups if g.group in gi)
        if w <= 0:
            continue
        p = np.array(tuple(tgt.matrix_world @ v.co))
        ab = T - H
        u = np.clip(((p - H) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
        k = int(np.argmin(np.linalg.norm(H + ab * u[:, None] - p, axis=1)))
        g = tgt.vertex_groups.get(bones[k].name) or tgt.vertex_groups.new(name=bones[k].name)
        g.add([v.index], w, "ADD")
        moved += 1
    names = sorted(g.name for g in orphans)
    for g in orphans:
        tgt.vertex_groups.remove(g)
    log(f"weights of {len(names)} bones not in the rig ({', '.join(names)[:200]}) given to the nearest bones: {moved} vertices")


def _transfer(body, tgt, arm=None):
    for g in body.vertex_groups:
        if g.name not in tgt.vertex_groups:
            tgt.vertex_groups.new(name=g.name)
    dt = tgt.modifiers.new("weights", "DATA_TRANSFER")
    dt.object = body
    dt.use_vert_data = True
    dt.data_types_verts = {"VGROUP_WEIGHTS"}
    dt.vert_mapping = "POLYINTERP_NEAREST"
    dt.layers_vgroup_select_src = "ALL"
    dt.layers_vgroup_select_dst = "NAME"
    bpy.context.view_layer.objects.active = tgt
    bpy.ops.object.select_all(action="DESELECT")
    tgt.select_set(True)
    bpy.ops.object.modifier_apply(modifier=dt.name)
    if arm is not None:
        _fold_orphans(arm, tgt)
    bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=LIMIT[0])
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
    bpy.data.objects.remove(body, do_unlink=True)


if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    main(a[0], a[1], a[2], int(a[3]) if len(a) > 3 else 4, int(a[4]) if len(a) > 4 else 12, float(a[5]) if len(a) > 5 else 0.0,
         a[6] if len(a) > 6 else "width", (a[7] != "0") if len(a) > 7 else True,
         (a[8] != "0") if len(a) > 8 else True, a[9] if len(a) > 9 else "transfer", int(a[10]) if len(a) > 10 else 4)
