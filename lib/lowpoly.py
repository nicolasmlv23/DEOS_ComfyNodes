"""High mesh -> closed low poly with UVs, without Blender.
sculta: github.com/wrong-nebula/sculta (MIT), a single CPU binary. hybrid: fast-simplification, then sculta. fast: fast-simplification + xatlas."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import struct
import subprocess
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
RELEASES = "https://github.com/wrong-nebula/sculta/releases"


def sculta_bin() -> str:
    """DEOS_SCULTA, a 'sculta' on the PATH, or the Linux release downloaded once into the pack (SHA-256 checked)."""
    given = os.environ.get("DEOS_SCULTA") or shutil.which("sculta")
    if given:
        return given
    d = HERE / "_sculta"
    exe = d / "sculta"
    if exe.is_file():
        return str(exe)
    arch = {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64"}.get(platform.machine().lower())
    if os.name == "nt" or platform.system() != "Linux" or not arch:
        raise RuntimeError("Install sculta and set DEOS_SCULTA to the executable")
    version = os.environ.get("DEOS_SCULTA_VERSION", "latest")
    base = f"{RELEASES}/latest/download" if version == "latest" else f"{RELEASES}/download/{version}"
    asset = f"sculta-linux-{arch}-musl.tar.gz"
    d.mkdir(exist_ok=True)
    tgz = d / asset
    urllib.request.urlretrieve(f"{base}/{asset}", tgz)
    sums = urllib.request.urlopen(f"{base}/{asset[:-len('.tar.gz')]}.sha256", timeout=60).read().decode()
    want = next((ln.split()[0] for ln in sums.splitlines() if ln.split()[1:] == [asset]), None)
    if hashlib.sha256(tgz.read_bytes()).hexdigest() != want:
        tgz.unlink()
        raise RuntimeError("sculta download: SHA-256 does not match")
    with tarfile.open(tgz) as t:
        exe.write_bytes(t.extractfile("sculta").read())
    exe.chmod(0o755)
    tgz.unlink()
    return str(exe)


def _has_uv(glb: Path) -> bool:
    b = glb.read_bytes()
    j = json.loads(b[20:20 + struct.unpack("<I", b[12:16])[0]])
    return all("TEXCOORD_0" in p["attributes"] for m in j["meshes"] for p in m["primitives"])


def sculta(V, F, tmp: Path, faces: int, margin_px: int) -> Path:
    import trimesh
    trimesh.Trimesh(V, F, process=False).export(tmp / "high.glb")
    margin = margin_px / 4096
    (tmp / "low.sc").write_text(
        f'm = import("high.glb") | repair(fill_holes=true, fix_winding=true) | decimate(faces={int(faces)}) | unwrap(margin={margin:.6f})\n',
        encoding="utf-8")
    env = {**os.environ, "SCULTA_MAX_FACES": "30000000", "SCULTA_MAX_IMPORT_BYTES": "3000000000"}
    r = subprocess.run([sculta_bin(), "eval", "--no-strict", "--allow-import-dir", ".", "-o", "low.glb", "low.sc"],
                       cwd=tmp, env=env, capture_output=True, text=True, timeout=900)
    print(r.stdout[-3000:], flush=True)
    out = tmp / "low.glb"
    if r.returncode or not out.is_file():
        raise RuntimeError(f"Sculta failed: {(r.stderr or r.stdout)[-1500:]}")
    if not _has_uv(out):
        raise RuntimeError("Sculta made a mesh without UVs")
    return out


def fast(V, F, tmp: Path, faces: int, margin_px: int) -> Path:
    import fast_simplification
    import numpy as np
    import trimesh
    import xatlas
    m = trimesh.Trimesh(V, F, process=True)
    v, f = m.vertices.astype(np.float32), m.faces
    if len(f) > faces:
        v, f = fast_simplification.simplify(v, f, target_reduction=1 - faces / len(f))
    n = trimesh.Trimesh(v, f, process=True)
    atlas = xatlas.Atlas()
    atlas.add_mesh(n.vertices, n.faces, n.vertex_normals)
    pack = xatlas.PackOptions()
    pack.padding, pack.resolution = int(margin_px), 4096
    atlas.generate(pack_options=pack)
    vmap, idx, uv = atlas[0]
    out = tmp / "low.glb"
    mat = trimesh.visual.material.PBRMaterial()
    trimesh.Trimesh(n.vertices[vmap], idx, vertex_normals=n.vertex_normals[vmap], process=False,
                    visual=trimesh.visual.TextureVisuals(uv=uv, material=mat)).export(out, include_normals=True)
    return out


def hybrid(V, F, tmp: Path, faces: int, margin_px: int, pre: int = 300000) -> Path:
    """fast-simplification takes the heavy mesh down to 'pre' faces, then Sculta repairs, finishes the decimation and unwraps."""
    import fast_simplification
    import numpy as np
    import trimesh
    m = trimesh.Trimesh(V, F, process=True)
    v, f = m.vertices, m.faces
    pre = max(pre, faces * 4)
    if len(f) > pre:
        v, f = fast_simplification.simplify(v.astype(np.float32), f, target_reduction=1 - pre / len(f))
    return sculta(v, f, tmp, faces, margin_px)
