"""High mesh -> closed low poly (no UVs: DEOSLowPoly then unwraps it with Blender's Smart UV Project).
sculta: github.com/wrong-nebula/sculta (MIT), a single CPU binary. hybrid: fast-simplification, then sculta. fast: fast-simplification only."""
from __future__ import annotations

import hashlib
import os
import platform
import shutil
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


def sculta(V, F, tmp: Path, faces: int) -> Path:
    import trimesh
    trimesh.Trimesh(V, F, process=False).export(tmp / "high.glb")
    (tmp / "low.sc").write_text(
        f'm = import("high.glb") | repair(fill_holes=true, fix_winding=true) | decimate(faces={int(faces)})\n',
        encoding="utf-8")
    env = {**os.environ, "SCULTA_MAX_FACES": "30000000", "SCULTA_MAX_IMPORT_BYTES": "3000000000"}
    r = subprocess.run([sculta_bin(), "eval", "--no-strict", "--allow-import-dir", ".", "-o", "low.glb", "low.sc"],
                       cwd=tmp, env=env, capture_output=True, text=True, timeout=900)
    print(r.stdout[-3000:], flush=True)
    out = tmp / "low.glb"
    if r.returncode or not out.is_file():
        raise RuntimeError(f"Sculta failed: {(r.stderr or r.stdout)[-1500:]}")
    return out


def _fast_bpy(V, F, tmp: Path, faces: int) -> Path:
    """No fast_simplification (e.g. a Windows PC): Blender's collapse decimation in the DEOS bpy environment."""
    import sys
    import trimesh
    sys.path.insert(0, str(HERE)) if str(HERE) not in sys.path else None
    from nodes3d import bpy_python
    trimesh.Trimesh(V, F, process=False).export(tmp / "high.glb")
    out = tmp / "low.glb"
    r = subprocess.run([bpy_python(), str(HERE / "lib" / "lowpoly_bpy.py"), "--", str(tmp / "high.glb"), str(out), str(faces)],
                       cwd=str(tmp), capture_output=True, text=True, timeout=900)
    if not out.is_file():
        raise RuntimeError("bpy decimate failed: " + " | ".join([l for l in (r.stdout + r.stderr).splitlines() if l.strip()][-4:]))
    return out


def fast(V, F, tmp: Path, faces: int) -> Path:
    try:
        import fast_simplification
    except ImportError:
        return _fast_bpy(V, F, tmp, faces)
    import numpy as np
    import trimesh
    m = trimesh.Trimesh(V, F, process=True)
    v, f = m.vertices.astype(np.float32), m.faces
    if len(f) > faces:
        v, f = fast_simplification.simplify(v, f, target_reduction=1 - faces / len(f))
    out = tmp / "low.glb"
    trimesh.Trimesh(v, f, process=True).export(out)
    return out


def hybrid(V, F, tmp: Path, faces: int, pre: int = 300000) -> Path:
    """fast-simplification takes the heavy mesh down to 'pre' faces, then Sculta repairs, finishes the decimation."""
    import fast_simplification
    import numpy as np
    import trimesh
    m = trimesh.Trimesh(V, F, process=True)
    v, f = m.vertices, m.faces
    pre = max(pre, faces * 4)
    if len(f) > pre:
        v, f = fast_simplification.simplify(v.astype(np.float32), f, target_reduction=1 - pre / len(f))
    return sculta(v, f, tmp, faces)
