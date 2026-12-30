"""DEOS 3D nodes (DEOS_3D workflow): the steps around ComfyUI's own 3D nodes, Hi3D, LODTailor and UltraTex.

  DEOSLoadConcept      output/DEOS/<ID>_front.png + _back.png (made by DEOS_Concept) -> + _left.png (left made by DEOS_Concept) -> front, back, both side by side, left
  DEOSSplitGrid        the 4-view Model Sheet (2 x 2) -> front (top left), left (top right), back (bottom left), right (bottom right)
  DEOSAlignViews       the views cut out (BiRefNet masks) and framed together for Hunyuan3D 2 multi-view: same height in every view,
                       the widest extent spans 1/pad of the frame, each centred, on white
  DEOSCleanHigh        a generated high poly -> one closed surface (inner shells, double walls, holes, floating bits out)
  DEOSNormalizeMesh    feet at 0, centred, scaled to a width (hand to hand) or a height, front / back from the arms
  DEOSBlenderClean     a low poly closed, joined and unwrapped (Smart UV) in Blender, in the background
  DEOSWeldGLB          vertices split at every face corner joined again (UV seams kept)
  DEOSMetalRough       UltraTex maps: metal kept only where it is clearly metal, roughness raised
  DEOSSoftenAO         ambient occlusion never darker than a floor (only creases shade)
  DEOSRigFit           the base rig (.blend: armature + generic body skinned to it) fitted to the character -> rigged .glb (bpy)
  DEOSSaveFile3D       output/DEOS/<ID>_<suffix>.glb, a fixed name the game finds by the character ID

bpy (and numpy / scipy / scikit-image when ComfyUI's own Python lacks them) run in an environment made the first time beside this file
(_bpy/, Python 3.11 + bpy via uv, several minutes once)."""
from __future__ import annotations

import copy
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LIB = HERE / "lib"
BPY = "5.0.1"
F3D = "FILE_3D_GLB,FILE_3D"


def _cid(t: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", str(t or "").strip()).strip("_") or "character"


def _out(folder: str) -> Path:
    import folder_paths
    d = Path(folder_paths.get_output_directory()) / re.sub(r"[^A-Za-z0-9_\-/]+", "_", folder or "DEOS").strip("/")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _tmp(prefix: str) -> Path:
    import folder_paths
    return Path(tempfile.mkdtemp(prefix=prefix, dir=folder_paths.get_temp_directory()))


def bpy_python() -> str:
    """The Python of the DEOS bpy environment (beside this file), made the first time with uv: Python 3.11 + bpy + numpy / scipy / scikit-image."""
    env_dir = HERE / "_bpy"
    py = env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    ok = env_dir / f"bpy-{BPY}.ok"
    if py.is_file() and ok.is_file():
        return str(py)
    env = {**os.environ, "UV_PYTHON_INSTALL_DIR": str(HERE / "_uv" / "python"), "UV_CACHE_DIR": str(HERE / "_uv" / "cache")}
    print("[DEOS] first run: making the bpy environment (Python 3.11 + bpy, several minutes)...", flush=True)
    run = lambda *a: subprocess.run([str(x) for x in a], check=True, env=env)   # noqa: E731
    try:
        import uv  # noqa: F401
    except ImportError:
        run(sys.executable, "-m", "pip", "install", "uv")
    if not py.is_file():
        run(sys.executable, "-m", "uv", "venv", env_dir, "--python", "3.11")
    run(sys.executable, "-m", "uv", "pip", "install", "--python", py, f"bpy=={BPY}", "numpy", "scipy", "scikit-image")
    ok.write_text("ok")
    return str(py)


def _arrays(m):
    nv = int(m.vertex_counts[0]) if getattr(m, "vertex_counts", None) is not None else m.vertices.shape[1]
    nf = int(m.face_counts[0]) if getattr(m, "face_counts", None) is not None else m.faces.shape[1]
    return m.vertices[0, :nv].detach().cpu().numpy().astype(np.float64), m.faces[0, :nf].detach().cpu().numpy().astype(np.int64)


def _file3d(path: str):
    from comfy_api.latest import Types
    return Types.File3D(str(path))


def _glb_of(model_3d, d: Path, name: str) -> Path:
    """A FILE_3D -> a .glb on disk."""
    p = d / name
    if hasattr(model_3d, "save_to"):
        model_3d.save_to(str(p))
    else:
        shutil.copy2(str(model_3d), p)
    return p


# ---------------------------------------------------------------- images

class DEOSLoadConcept:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"character_id": ("STRING", {"forceInput": True}), "folder": ("STRING", {"default": "DEOS"})},
                "optional": {"front": ("IMAGE",), "back": ("IMAGE",), "left": ("IMAGE",)}}
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("front", "back", "front_back", "left")
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, character_id, folder, front=None, back=None, left=None):
        import torch
        from PIL import Image

        def load(img, suffix):
            if img is not None:
                return img[:1]
            p = _out(folder) / f"{_cid(character_id)}_{suffix}.png"
            if not p.is_file():
                raise FileNotFoundError(f"{p.name} not found in output/{folder}: run DEOS_Concept for this ID first")
            a = np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255.0
            return torch.from_numpy(a)[None]
        f, b, lf = load(front, "front"), load(back, "back"), load(left, "left")
        if b.shape[1:3] != f.shape[1:3]:
            import torch.nn.functional as Fn
            b = Fn.interpolate(b.movedim(-1, 1), size=f.shape[1:3], mode="bilinear", align_corners=False).movedim(1, -1)
        return (f, b, torch.cat([f, b], dim=2), lf)


class DEOSSplitGrid:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",)}}
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("front", "left", "back", "right")
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, image):
        h, w = image.shape[1], image.shape[2]
        q = lambda r, c: image[:, (h * r) // 2:(h * (r + 1)) // 2, (w * c) // 2:(w * (c + 1)) // 2, :]   # noqa: E731
        return (q(0, 0), q(0, 1), q(1, 0), q(1, 1))


def _box(m: np.ndarray):
    """(x0, y0, x1, y1) of the object in a mask (specks ignored)."""
    from PIL import Image, ImageFilter
    im = Image.fromarray((m > 0.5).astype(np.uint8) * 255)
    b = im.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3)).getbbox() or im.getbbox()
    return b or (0, 0, m.shape[1], m.shape[0])


class DEOSAlignViews:
    """Framed together, like Frame Runner's aligned multi-view: same height in every view, the widest extent spans 1/pad of the frame."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"front": ("IMAGE",), "front_mask": ("MASK",), "left": ("IMAGE",), "left_mask": ("MASK",),
                             "back": ("IMAGE",), "back_mask": ("MASK",),
                             "pad": ("FLOAT", {"default": 1.15, "min": 1.0, "max": 2.0, "step": 0.01}), "size": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 64})}}
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("front", "left", "back")
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, front, front_mask, left, left_mask, back, back_mask, pad, size):
        import torch
        from PIL import Image
        cuts = []
        for img, msk in ((front, front_mask), (left, left_mask), (back, back_mask)):
            a = (img[0].cpu().numpy().clip(0, 1) * 255).astype(np.uint8)
            m = msk[0].cpu().numpy() if msk.dim() == 3 else msk.cpu().numpy()
            if m.shape != a.shape[:2]:
                m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((a.shape[1], a.shape[0]), Image.BILINEAR)).astype(np.float32) / 255.0
            x0, y0, x1, y1 = _box(m)
            rgb = Image.fromarray(a).crop((x0, y0, x1, y1))
            al = Image.fromarray((m.clip(0, 1) * 255).astype(np.uint8)).crop((x0, y0, x1, y1))
            white = Image.new("RGB", rgb.size, (255, 255, 255))
            white.paste(rgb, (0, 0), al)
            cuts.append(white)
        extent = max([1.0] + [c.width / max(1, c.height) for c in cuts])
        hpx = size / (pad * extent)
        out = []
        for c in cuts:
            k = hpx / max(1, c.height)
            c = c.resize((max(1, round(c.width * k)), max(1, round(c.height * k))), Image.LANCZOS)
            sq = Image.new("RGB", (size, size), (255, 255, 255))
            sq.paste(c, ((size - c.width) // 2, (size - c.height) // 2))
            out.append(torch.from_numpy(np.asarray(sq).astype(np.float32) / 255.0)[None])
        return tuple(out)


# ---------------------------------------------------------------- Blender (for LODTailor)

BLENDER_SERIES = ("Blender4.5", "Blender4.2")   # LTS series looked up on download.blender.org, newest first


def _download_blender() -> str:
    """A portable Blender for this OS, downloaded once into the pack (_blender/): RunComfy and any machine without Blender."""
    import platform
    import urllib.request
    base = HERE / "_blender"
    exe_name = "blender.exe" if os.name == "nt" else "blender"
    for p in sorted(base.glob(f"*/{exe_name}")) if base.is_dir() else []:
        return str(p)
    if os.name == "nt":
        kind, ext = "windows-x64", ".zip"
    elif sys.platform == "darwin":
        raise RuntimeError("Set the Blender path on macOS (no portable download)")
    else:
        kind, ext = ("linux-x64" if platform.machine().lower() in ("x86_64", "amd64") else "linux-arm64"), ".tar.xz"
    url = None
    for series in BLENDER_SERIES:
        try:
            html = urllib.request.urlopen(f"https://download.blender.org/release/{series}/", timeout=30).read().decode("utf-8", "ignore")
        except Exception:  # noqa: BLE001
            continue
        found = re.findall(r'href="(blender-(\d+)\.(\d+)\.(\d+)-' + re.escape(kind) + re.escape(ext) + r')"', html)
        if found:
            name = max(found, key=lambda f: tuple(int(x) for x in f[1:]))[0]
            url = f"https://download.blender.org/release/{series}/{name}"
            break
    if not url:
        raise RuntimeError("Could not find a Blender download (download.blender.org): set the Blender path")
    base.mkdir(parents=True, exist_ok=True)
    arc = base / url.rsplit("/", 1)[1]
    print(f"[DEOS] downloading Blender (once): {url}", flush=True)
    urllib.request.urlretrieve(url, arc)
    if ext == ".zip":
        import zipfile
        with zipfile.ZipFile(arc) as z:
            z.extractall(base)
    else:
        import tarfile
        with tarfile.open(arc, "r:xz") as t:
            t.extractall(base)
    arc.unlink(missing_ok=True)
    for p in sorted(base.glob(f"*/{exe_name}")):
        if os.name != "nt":
            p.chmod(0o755)
        return str(p)
    raise RuntimeError("The Blender download has no executable")


class DEOSBlender:
    """The Blender executable for LODTailor: the path given when it exists (this PC), else a 'blender' on the PATH, else a portable Blender
    downloaded once into the pack (RunComfy). "auto" = skip the path."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"blender": ("STRING", {"default": "auto", "tooltip": "Path to blender(.exe), or auto"})}}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("blender_path",)
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, blender):
        b = str(blender or "").strip().strip('"')
        if b and b.lower() != "auto" and os.path.isfile(b):
            return (b,)
        w = shutil.which("blender")
        if w:
            return (w,)
        return (_download_blender(),)


# ---------------------------------------------------------------- meshes

class DEOSCleanHigh:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mesh": ("MESH",), "resolution": (["512", "768", "1024"], {"default": "768"}),
                             "close_holes": ("INT", {"default": 3, "min": 0, "max": 12}), "min_part": ("FLOAT", {"default": 0.005, "min": 0.0, "max": 0.5, "step": 0.001})}}
    RETURN_TYPES = ("MESH",)
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, mesh, resolution, close_holes, min_part):
        import torch
        V, F = _arrays(mesh)
        try:
            import scipy.ndimage  # noqa: F401
            import skimage.measure  # noqa: F401
            sys.path.insert(0, str(LIB)) if str(LIB) not in sys.path else None
            import hiclean
            v, f = hiclean.clean(V, F, int(resolution), int(close_holes), float(min_part), log=lambda s: print(s, flush=True))
        except ImportError:
            tmp = _tmp("deos_clean_")
            a, b = tmp / "in.npz", tmp / "out.npz"
            np.savez(a, V=V, F=F)
            r = subprocess.run([bpy_python(), str(LIB / "hiclean.py"), str(a), str(b), str(int(resolution)), str(int(close_holes)), str(float(min_part))], capture_output=True, text=True)
            print(r.stdout[-3000:], flush=True)
            if r.returncode or not b.is_file():
                raise RuntimeError(f"Clean High failed: {(r.stderr or r.stdout)[-1500:]}")
            d = np.load(b)
            v, f = d["V"], d["F"]
        vt = torch.from_numpy(np.ascontiguousarray(v)).to(mesh.vertices.dtype)[None]
        ft = torch.from_numpy(np.ascontiguousarray(f)).to(mesh.faces.dtype)[None]
        return (type(mesh)(vt, ft),)


class DEOSNormalizeMesh:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mesh": ("MESH",), "size_by": (["width", "height"], {"default": "width"}),
                             "size": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01, "tooltip": "metres; 0 = keep the size"})}}
    RETURN_TYPES = ("MESH",)
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, mesh, size_by, size):
        import torch
        sys.path.insert(0, str(LIB)) if str(LIB) not in sys.path else None
        import glb
        V, _ = _arrays(mesh)
        lo, hi = V.min(0), V.max(0)
        span = (hi[0] - lo[0]) if size_by == "width" else (hi[1] - lo[1])
        s = size / span if size > 0 and span > 1e-9 else 1.0
        zc = (lo[2] + hi[2]) / 2
        if size_by == "width":   # front / back from the arms of the T-pose, not the box (a beak, a tail or a hat would move it)
            d = glb.arm_depth(V[:, [0, 2, 1]])
            zc = d if d is not None else zc
        t = np.array([-(lo[0] + hi[0]) / 2, -lo[1], -zc])
        out = copy.copy(mesh)
        nv = V.shape[0]
        vt = mesh.vertices.clone()
        vt[0, :nv] = torch.from_numpy((V + t) * s).to(vt.dtype)
        out.vertices = vt
        print(f"[DEOS] normalized: scale {s:.4f}, by {size_by}", flush=True)
        return (out,)


class DEOSBlenderClean:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model_3d": (F3D,), "uv_margin": ("INT", {"default": 4, "min": 0, "max": 64})}}
    RETURN_TYPES = ("FILE_3D",)
    RETURN_NAMES = ("model_3d",)
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, model_3d, uv_margin):
        import json
        tmp = _tmp("deos_low_")
        src = _glb_of(model_3d, tmp, "low.glb")
        dst = tmp / "low.clean.glb"
        cfg = tmp / "clean.json"
        cfg.write_text(json.dumps({"uv_margin": int(uv_margin)}), encoding="utf-8")
        env = {**os.environ, "TEMP": str(tmp), "TMP": str(tmp), "TMPDIR": str(tmp)}
        # bpy (Blender as a Python module, the DEOS environment): no Blender install needed, the same on this PC and on RunComfy
        r = subprocess.run([bpy_python(), str(LIB / "blender_clean.py"), "--", str(src), str(dst), str(cfg)],
                           cwd=str(tmp), env=env, capture_output=True, text=True, timeout=900)
        err = Path(str(dst) + ".error")
        if err.is_file():
            raise RuntimeError("Blender clean: " + err.read_text(encoding="utf-8"))
        if not dst.is_file():
            raise RuntimeError("Blender clean failed: " + " | ".join([l for l in (r.stdout + r.stderr).splitlines() if l.strip()][-4:]))
        return (_file3d(dst),)


PRESETS = {  # steps, Hunyuan latent, octree, clean, remesh. High = the settings the pack always used
    "High": (50, 3072, 384, "768", 1024),
    "Medium": (30, 3072, 256, "512", 768),
    "Low": (20, 2048, 192, "512", 512),
}


class DEOSQuality:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"preset": (list(PRESETS), {"default": "High"})}}
    RETURN_TYPES = ("INT", "INT", "INT", ["512", "768", "1024"], "INT")
    RETURN_NAMES = ("steps", "latent", "octree", "clean", "remesh")
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, preset):
        return PRESETS[preset]


class DEOSLowPoly:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mesh": ("MESH",), "engine": (["hybrid", "sculta", "fast"], {"default": "hybrid"}),
                             "faces": ("INT", {"default": 30000, "min": 500, "max": 1000000}), "uv_margin": ("INT", {"default": 4, "min": 0, "max": 64})}}
    RETURN_TYPES = ("FILE_3D",)
    RETURN_NAMES = ("model_3d",)
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, mesh, engine, faces, uv_margin):
        import time
        sys.path.insert(0, str(LIB)) if str(LIB) not in sys.path else None
        import lowpoly
        V, F = _arrays(mesh)
        t = time.time()
        low = getattr(lowpoly, engine)(V, F, _tmp("deos_lowpoly_"), int(faces))
        print(f"[DEOS] low poly ({engine}): {len(F)} -> {faces} faces in {time.time() - t:.1f}s", flush=True)
        # UVs: Blender's Smart UV Project, the same step (and weld) the pipeline used before
        clean = DEOSBlenderClean().run(_file3d(low), uv_margin)[0]
        return DEOSWeldGLB().run(clean)


class DEOSWeldGLB:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model_3d": (F3D,)}}
    RETURN_TYPES = ("FILE_3D",)
    RETURN_NAMES = ("model_3d",)
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, model_3d):
        sys.path.insert(0, str(LIB)) if str(LIB) not in sys.path else None
        import glb
        p = _glb_of(model_3d, _tmp("deos_weld_"), "model.glb")
        try:
            r = glb.weld(p)
            print(f"[DEOS] weld: {r}", flush=True)
        except Exception as e:  # noqa: BLE001   kept as it came
            print(f"[DEOS] weld skipped: {e}", flush=True)
        return (_file3d(p),)


# ---------------------------------------------------------------- texture maps

def _mono(img):
    return img[..., 0]


class DEOSMetalRough:
    """metal: full = as painted; reduced = only clear metal stays (m*m - 0.2) * 1.5; none = all non-metal. rough_add: roughness raised (0.1 = +10%)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"metallic": ("IMAGE",), "roughness": ("IMAGE",), "metal": (["reduced", "full", "none"], {"default": "reduced"}),
                             "rough_add": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01})}}
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("metallic", "roughness")
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, metallic, roughness, metal, rough_add):
        m = _mono(metallic)
        if metal == "none":
            m = m * 0
        elif metal == "reduced":
            m = ((m * m - 0.2) * 1.5).clamp(0, 1)
        r = (_mono(roughness) + float(rough_add)).clamp(0, 1)
        return (m[..., None].repeat(1, 1, 1, 3), r[..., None].repeat(1, 1, 1, 3))


class DEOSSoftenAO:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"ao": ("IMAGE",), "floor": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05})}}
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, ao, floor):
        a = float(floor) + (1 - float(floor)) * _mono(ao)
        return (a.clamp(0, 1)[..., None].repeat(1, 1, 1, 3),)


# ---------------------------------------------------------------- rig and save

class DEOSRigFit:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model_3d": (F3D,), "base_rig": ("STRING", {"default": "DEOS_BaseRig_Gen3.blend", "tooltip": "In ComfyUI's input folder (or an absolute path)"}),
                             "weights": (["transfer", "voxel", "auto"], {"default": "voxel", "tooltip": "transfer: from the base body. voxel: voxel heat diffusion (built in). auto: Blender's Automatic Weights"}),
                             "scale_by": (["width", "height"], {"default": "width"}), "move_bones": ("BOOLEAN", {"default": False}),
                             "align": ("BOOLEAN", {"default": True}), "iterations": ("INT", {"default": 4, "min": 1, "max": 12}),
                             "smooth": ("INT", {"default": 12, "min": 0, "max": 60}), "max_influence": ("INT", {"default": 4, "min": 1, "max": 8})}}
    RETURN_TYPES = ("FILE_3D",)
    RETURN_NAMES = ("model_3d",)
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, model_3d, base_rig, weights, scale_by, move_bones, align, iterations, smooth, max_influence):
        import folder_paths
        base = base_rig if os.path.isabs(base_rig) else os.path.join(folder_paths.get_input_directory(), *base_rig.replace("\\", "/").split("/"))
        if not os.path.isfile(base) and (HERE / "assets" / os.path.basename(base_rig)).is_file():
            base = str(HERE / "assets" / os.path.basename(base_rig))   # the rig bundled with the pack (RunComfy)
        if not os.path.isfile(base):
            raise FileNotFoundError(f"Base rig not found: {base_rig} (put it in ComfyUI's input folder)")
        tmp = _tmp("deos_rig_")
        src = _glb_of(model_3d, tmp, "model.glb")
        dst = tmp / "rigged.glb"
        r = subprocess.run([bpy_python(), str(LIB / "rigfit.py"), base, str(src), str(dst), str(iterations), str(smooth), "0", scale_by,
                            "1" if move_bones else "0", "1" if align else "0", weights, str(int(max_influence))], capture_output=True, text=True)
        print(r.stdout[-4000:], r.stderr[-4000:], flush=True)
        if r.returncode or not dst.is_file():
            raise RuntimeError("Rig fit failed: " + " | ".join([l for l in (r.stdout + r.stderr).splitlines() if l.strip()][-3:]))
        return (_file3d(dst),)


class DEOSSaveFile3D:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model_3d": (F3D,), "character_id": ("STRING", {"forceInput": True}),
                             "suffix": ("STRING", {"default": "rigged"}), "folder": ("STRING", {"default": "DEOS"})}}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("file",)
    OUTPUT_NODE = True
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, model_3d, character_id, suffix, folder):
        import folder_paths
        d = _out(folder)
        p = d / f"{_cid(character_id)}_{_cid(suffix)}.glb"
        _glb_of(model_3d, d, p.name)
        sub = os.path.relpath(d, folder_paths.get_output_directory()).replace("\\", "/")
        print(f"[DEOS] saved {p}", flush=True)
        sub = "" if sub == "." else sub
        # "3d" like ComfyUI's SaveGLB: the API (RunComfy) lists the file as an output to download
        return {"ui": {"3d": [{"filename": p.name, "subfolder": sub, "type": "output"}], "text": [f"{sub}/{p.name}"]}, "result": (str(p),)}


NODES3D = {"DEOSBlender": DEOSBlender, "DEOSLoadConcept": DEOSLoadConcept, "DEOSSplitGrid": DEOSSplitGrid, "DEOSAlignViews": DEOSAlignViews, "DEOSCleanHigh": DEOSCleanHigh,
           "DEOSNormalizeMesh": DEOSNormalizeMesh, "DEOSBlenderClean": DEOSBlenderClean, "DEOSWeldGLB": DEOSWeldGLB, "DEOSMetalRough": DEOSMetalRough,
           "DEOSSoftenAO": DEOSSoftenAO, "DEOSRigFit": DEOSRigFit, "DEOSSaveFile3D": DEOSSaveFile3D,
           "DEOSQuality": DEOSQuality, "DEOSLowPoly": DEOSLowPoly}
NAMES3D = {k: "DEOS " + re.sub(r"(?<!^)(?=[A-Z])", " ", k[4:]).replace("G L B", "GLB").replace("A O", "AO").replace("File3 D", "File 3D") for k in NODES3D}
