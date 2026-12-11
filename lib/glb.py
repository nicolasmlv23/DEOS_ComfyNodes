"""Reads a .glb's glTF header (the JSON chunk) without a 3D library: triangle / vertex counts and whether it has UVs."""
from __future__ import annotations

import json
import struct
from pathlib import Path


def header(path: Path) -> dict:
    with open(path, "rb") as f:
        magic, _, _ = struct.unpack("<4sII", f.read(12))
        clen, ctype = struct.unpack("<I4s", f.read(8))
        if magic != b"glTF" or ctype != b"JSON":
            raise ValueError("not a GLB")
        return json.loads(f.read(clen))


def stats(path: Path) -> dict:
    js = header(path)
    acc, tris, verts, uvs, prims = js.get("accessors") or [], 0, 0, 0, 0
    for m in js.get("meshes") or []:
        for p in m.get("primitives") or []:
            a = p.get("attributes") or {}
            pos = acc[a["POSITION"]]["count"] if "POSITION" in a else 0
            n = acc[p["indices"]]["count"] if "indices" in p else pos
            mode = p.get("mode", 4)
            verts += pos
            prims += 1
            uvs += "TEXCOORD_0" in a
            tris += n // 3 if mode == 4 else max(0, n - 2) if mode in (5, 6) else 0
    return {"tris": tris, "verts": verts, "uvs": prims > 0 and uvs == prims}


def has_uvs(path: Path) -> bool:
    """True when every part of the mesh has texture coordinates; False when one has none (or the file cannot be read)."""
    try:
        return stats(path)["uvs"]
    except (OSError, ValueError, KeyError, IndexError, struct.error):
        return False


def has_base_texture(path: Path) -> bool:
    """True when a material of the file has a base colour picture (False when none, or the file cannot be read)."""
    try:
        return any(((m.get("pbrMetallicRoughness") or {}).get("baseColorTexture")) for m in header(path).get("materials") or [])
    except (OSError, ValueError, KeyError, IndexError, struct.error):
        return False


def _mat(n: dict) -> list:
    """The node's local 4x4 matrix (column-major, glTF), from "matrix" or translation / rotation / scale."""
    if "matrix" in n:
        return list(n["matrix"])
    tx, ty, tz = n.get("translation") or (0, 0, 0)
    x, y, z, w = n.get("rotation") or (0, 0, 0, 1)
    sx, sy, sz = n.get("scale") or (1, 1, 1)
    r = [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w),
         2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w),
         2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)]
    return [r[0] * sx, r[1] * sx, r[2] * sx, 0, r[3] * sy, r[4] * sy, r[5] * sy, 0, r[6] * sz, r[7] * sz, r[8] * sz, 0, tx, ty, tz, 1]


def _mul(a: list, b: list) -> list:
    return [sum(a[k * 4 + r] * b[c * 4 + k] for k in range(4)) for c in range(4) for r in range(4)]


def _pt(m: list, p) -> tuple:
    return tuple(m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r] for r in range(3))


def normalize(path: Path, height: float, by: str = "height") -> dict | None:
    """Feet at y = 0, centred on x / z, scaled so the model is `height` tall (by="width": that wide, hand to hand) (glTF units = metres, Y up). Only the JSON chunk changes:
    a new root node holds the old ones (the mesh data is not touched). -> the box before ({min, max}) or None when it cannot be read."""
    with open(path, "rb") as f:
        raw = f.read()
    magic, ver, _ = struct.unpack_from("<4sII", raw, 0)
    clen, ctype = struct.unpack_from("<I4s", raw, 12)
    if magic != b"glTF" or ctype != b"JSON":
        return None
    js = json.loads(raw[20:20 + clen])
    rest = raw[20 + clen:]
    nodes, acc = js.get("nodes") or [], js.get("accessors") or []
    sc = (js.get("scenes") or [{}])[js.get("scene", 0)]
    roots = list(sc.get("nodes") or [])
    lo, hi = [float("inf")] * 3, [float("-inf")] * 3
    prims = []   # (world matrix, POSITION accessor): read for the hands when sizing by width

    def walk(i, parent):
        n = nodes[i]
        m = _mul(parent, _mat(n))
        for p in (js.get("meshes") or [])[n["mesh"]]["primitives"] if "mesh" in n else []:
            a = acc[p["attributes"]["POSITION"]] if "POSITION" in (p.get("attributes") or {}) else None
            if a:
                prims.append((m, p["attributes"]["POSITION"]))
            if not a or "min" not in a or "max" not in a:
                continue
            for c in [(x, y, z) for x in (a["min"][0], a["max"][0]) for y in (a["min"][1], a["max"][1]) for z in (a["min"][2], a["max"][2])]:
                q = _pt(m, c)
                for k in range(3):
                    lo[k], hi[k] = min(lo[k], q[k]), max(hi[k], q[k])
        for ch in n.get("children") or []:
            walk(ch, m)
    ident = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    for r in roots:
        walk(r, ident)
    if lo[1] == float("inf") or hi[1] - lo[1] <= 1e-9:
        return None
    span = hi[0] - lo[0] if by == "width" else hi[1] - lo[1]   # width: X, hand to hand in the T-pose (heads, hats and crests vary; the arms' span does not)
    s = height / span if height > 0 and span > 1e-9 else 1.0
    zc = (lo[2] + hi[2]) / 2
    if by == "width":   # front / back from the hands (at 0, where a base rig has them), not the box: a beak, a tail or a hat would move it
        try:
            zc = _hands_depth(js, rest, prims, lo[0], hi[0])
        except Exception:  # noqa: BLE001   unreadable buffers: the box centre
            pass
    t = [-(lo[0] + hi[0]) / 2 * s, -lo[1] * s, -zc * s]
    nodes.append({"name": "frame_runner_normalized", "children": roots, "translation": t, "scale": [s, s, s]})
    js["nodes"] = nodes
    sc["nodes"] = [len(nodes) - 1]
    body = json.dumps(js, separators=(",", ":")).encode("utf-8")
    body += b" " * (-len(body) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", ver, 12 + 8 + len(body) + len(rest)) + struct.pack("<I4s", len(body), b"JSON") + body + rest)
    return {"min": lo, "max": hi, "scale": s}


def _hands_depth(js: dict, rest: bytes, prims: list, x0: float, x1: float) -> float:
    """Depth (Z) of the arms of a T-pose (the middle of their cross-section, arm_depth), in the model's world space; the median depth of the
    vertices at the far left and right ends (the hands) when the arms cannot be found."""
    import numpy as np
    bl, bt = struct.unpack_from("<I4s", rest, 0)
    binc = rest[8:8 + bl]
    acc, views = js.get("accessors") or [], js.get("bufferViews") or []
    band = (x1 - x0) * 0.06
    zs, ws = [], []
    for m, ai in prims:
        a = acc[ai]
        bv = views[a["bufferView"]]
        stride = bv.get("byteStride") or 12
        v = np.ndarray(shape=(a["count"], 3), dtype="<f4", buffer=binc, offset=bv.get("byteOffset", 0) + a.get("byteOffset", 0), strides=(stride, 4)).astype(np.float64)
        M = np.array(m, dtype=np.float64).reshape(4, 4).T   # glTF matrices are column-major
        w = v @ M[:3, :3].T + M[:3, 3]
        sel = (w[:, 0] > x1 - band) | (w[:, 0] < x0 + band)
        zs.append(w[sel, 2])
        ws.append(w)
    z = np.concatenate(zs) if zs else np.zeros(0)
    if not len(z):
        raise ValueError("no hands")
    allw = np.concatenate(ws) if ws else np.zeros((0, 3))
    d = arm_depth(allw[:, [0, 2, 1]]) if len(allw) else None   # side, depth, up
    return float(d) if d is not None else float(np.median(z))


def arm_depth(P):
    """Front / back middle of a T-pose character's arms: the middle of the arm's cross-section (forearm and upper arm, the hands left out),
    slice by slice, both arms. A hand that hooks forward or down, or a rough mesh, no longer pulls it (the hands' tips used to set it).
    P: (n, 3) points as (side, depth, up). None when the arms cannot be found."""
    import numpy as np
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


# ---- weld: rejoin vertices that a pipeline left split (UltraTex / SaveGLB write every face's corners apart, so each quad was loose)
_NP = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1", 5122: "<i2", 5120: "i1"}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def weld(path: Path) -> dict | None:
    """Merges the vertices of each primitive that share position and every other attribute (UVs, colours) except the normal: UV seams stay
    split (a glTF vertex has one UV), everything else is joined again; the joined vertex's normal is the average of its corners' normals.
    A model with a normal map is joined only where vertices are equal in everything. Rewrites the .glb (images kept). Skips files with skins, animations or morph targets. Returns {"before", "after"} vertices, or None."""
    import numpy as np
    data = Path(path).read_bytes()
    if data[:4] != b"glTF":
        return None
    jl = struct.unpack("<I", data[12:16])[0]
    js = json.loads(data[20:20 + jl])
    off = 20 + jl
    binc = b""
    if off + 8 <= len(data):
        bl = struct.unpack("<I", data[off:off + 4])[0]
        binc = data[off + 8:off + 8 + bl]
    if js.get("skins") or js.get("animations") or len(js.get("buffers") or []) != 1 or js["buffers"][0].get("uri"):
        return None
    # a baked normal map is tied to the normals and tangents it was baked with: averaging normals or dropping tangents breaks its shading
    # (jagged steps around the nose and lips). Such a model is only joined where the vertices are the same in everything, normal and
    # tangent included: nothing it shows changes, the duplicated vertices go.
    exact = any(m.get("normalTexture") for m in js.get("materials") or []) or any("TANGENT" in (p.get("attributes") or {}) for me in js.get("meshes") or [] for p in me.get("primitives") or [])
    acc, views = js.get("accessors") or [], js.get("bufferViews") or []

    def read(i):
        a = acc[i]
        if "bufferView" not in a or a.get("sparse"):
            raise ValueError("sparse")
        bv = views[a["bufferView"]]
        n, dt = _NC[a["type"]], np.dtype(_NP[a["componentType"]])
        stride = bv.get("byteStride") or n * dt.itemsize
        o = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        arr = np.ndarray(shape=(a["count"], n), dtype=dt, buffer=binc, offset=o, strides=(stride, dt.itemsize)) if a["count"] else np.zeros((0, n), dt)
        arr = np.array(arr, dtype=np.float64 if dt.kind == "f" else np.int64)
        if a.get("normalized") and dt.kind != "f":
            arr = arr / float(np.iinfo(dt).max)
        return arr

    blob, nviews, nacc = bytearray(), [], []

    def put(b: bytes, target=None) -> int:
        while len(blob) % 4:
            blob.append(0)
        v = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(b)}
        if target:
            v["target"] = target
        blob.extend(b)
        nviews.append(v)
        return len(nviews) - 1

    def add(arr, typ, comp=5126, target=34962, minmax=False) -> int:
        a = np.ascontiguousarray(arr, dtype=_NP[comp])
        d = {"bufferView": put(a.tobytes(), target), "componentType": comp, "count": int(len(arr)), "type": typ}
        if minmax and len(arr):
            d["min"], d["max"] = [float(x) for x in a.min(0)], [float(x) for x in a.max(0)]
        nacc.append(d)
        return len(nacc) - 1

    before = after = 0
    try:
        for m in js.get("meshes") or []:
            for p in m.get("primitives") or []:
                if p.get("targets") or p.get("mode", 4) != 4:
                    return None
                at = p["attributes"]
                cols = {k: read(i) for k, i in at.items() if exact or k != "TANGENT"}   # a tangent no longer matches the joined normals: engines make their own
                pos = cols["POSITION"]
                idx = read(p["indices"]).ravel() if "indices" in p else np.arange(len(pos))
                keyparts = [np.round(cols[k] / (1e-6 if k == "POSITION" else 1e-5)) for k in sorted(cols) if exact or k != "NORMAL"]
                key = np.ascontiguousarray(np.hstack(keyparts).astype(np.int64))
                _, first, inv = np.unique(key.view([("", np.int64)] * key.shape[1]).ravel(), return_index=True, return_inverse=True)
                before += len(pos); after += len(first)
                out = {}
                for k, arr in cols.items():
                    if k == "NORMAL" and not exact:
                        s = np.zeros((len(first), 3))
                        np.add.at(s, inv, arr)
                        ln = np.linalg.norm(s, axis=1, keepdims=True)
                        s = np.where(ln > 1e-12, s / np.maximum(ln, 1e-12), arr[first])
                        out[k] = add(s, "VEC3")
                    else:
                        out[k] = add(arr[first], {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}[arr.shape[1]], minmax=(k == "POSITION"))
                p["attributes"] = out
                p["indices"] = add(inv[idx].reshape(-1, 1), "SCALAR", 5125, 34963)
    except (ValueError, KeyError):
        return None
    if after >= before:
        return {"before": before, "after": after}
    for im in js.get("images") or []:   # the textures: copied as they are
        if "bufferView" in im:
            bv = views[im["bufferView"]]
            im["bufferView"] = put(binc[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]])
    js["accessors"], js["bufferViews"] = nacc, nviews
    while len(blob) % 4:
        blob.append(0)
    js["buffers"][0]["byteLength"] = len(blob)
    jb = json.dumps(js, separators=(",", ":")).encode("utf-8")
    jb += b" " * (-len(jb) % 4)
    outb = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(blob)) + struct.pack("<I4s", len(jb), b"JSON") + jb + struct.pack("<I4s", len(blob), b"BIN\x00") + bytes(blob)
    tmp = Path(str(path) + ".weld")
    tmp.write_bytes(outb)
    tmp.replace(path)
    return {"before": before, "after": after}
