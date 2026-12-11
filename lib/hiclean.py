"""Clean High: one closed surface out of a generated high poly (numpy + scipy + scikit-image only: runs in ComfyUI's Python or the bpy one).

Generators (TRELLIS.2, Hunyuan3D, Hi3D, Direct3D) leave shells inside the body, double walls, holes and floating bits. Here:
  1. the surface is voxelized (resolution cells along the longest side),
  2. it is thickened by `close` cells and the inside filled: anything not reachable from outside is solid, so inner shells and the gap
     of a double wall go away and holes up to about 2*close cells are sealed,
  3. the outside grows back by `close` cells (not through the surface), so narrow gaps between parts (fingers, arms) open again,
  4. marching cubes (in slabs, little memory) -> one closed, consistently oriented surface; small floating pieces dropped,
  5. every vertex goes back onto the nearest point of the original surface (the detail returns); the ones over a sealed hole have
     nothing near and are smoothed in instead.
CLI: python hiclean.py in.npz out.npz [resolution close min_part]   (npz: V float (N,3), F int (M,3))
"""
from __future__ import annotations

import sys
import time

import numpy as np


def _samples(V, F, step, chunk=200000):
    """Points on every triangle no farther than `step` apart (the vertices, plus a barycentric grid on the big ones)."""
    out = [V]
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    L = np.maximum(np.maximum(np.linalg.norm(B - A, axis=1), np.linalg.norm(C - B, axis=1)), np.linalg.norm(A - C, axis=1))
    n = np.clip(np.ceil(L / step), 1, 96).astype(np.int32)
    for k in np.unique(n):
        if k == 1:
            out.append((A[n == 1] + B[n == 1] + C[n == 1]) / 3.0)
            continue
        ii, jj = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        m = (ii + jj) <= k
        w1, w2 = (ii[m] / k).astype(np.float32), (jj[m] / k).astype(np.float32)
        w0 = 1.0 - w1 - w2
        sel = np.nonzero(n == k)[0]
        per = max(1, chunk // len(w0))
        for s in range(0, len(sel), per):
            f = sel[s:s + per]
            a, b, c = A[f][:, None], B[f][:, None], C[f][:, None]
            out.append((a * w0[None, :, None] + b * w1[None, :, None] + c * w2[None, :, None]).reshape(-1, 3))
    return out


def _closest_tri(P, A, B, C):
    """Closest point on triangles ABC to points P (all (n,3)), Ericson's region test, vectorized."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = P - B
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = P - C
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = va + vb + vc
    den = np.where(np.abs(den) < 1e-30, 1e-30, den)
    v, w = vb / den, vc / den
    R = A + ab * v[:, None] + ac * w[:, None]   # inside the face
    with np.errstate(divide="ignore", invalid="ignore"):
        m = (vb <= 0) & (d1 >= 0) & (d5 <= 0)   # edge AC
        t = np.clip(d2 / np.where(d2 - d6 == 0, 1e-30, d2 - d6), 0, 1)
        R[m] = (A + ac * t[:, None])[m]
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)   # edge AB
        t = np.clip(d1 / np.where(d1 - d3 == 0, 1e-30, d1 - d3), 0, 1)
        R[m] = (A + ab * t[:, None])[m]
        m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)   # edge BC
        t = np.clip((d4 - d3) / np.where((d4 - d3) + (d5 - d6) == 0, 1e-30, (d4 - d3) + (d5 - d6)), 0, 1)
        R[m] = (B + (C - B) * t[:, None])[m]
    m = (d1 <= 0) & (d2 <= 0); R[m] = A[m]
    m = (d3 >= 0) & (d4 <= d3); R[m] = B[m]
    m = (d6 >= 0) & (d5 <= d6); R[m] = C[m]
    return R


def _mc(solid, sigma, slab=48):
    """Marching cubes of the blurred solid, slab by slab along x (vertices on a shared plane come out identical and are merged)."""
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes
    nx = solid.shape[0]
    mg = 4
    Vs, Fs, base = [], [], 0
    for x0 in range(0, nx - 1, slab):
        x1 = min(nx, x0 + slab + 1)
        a, b = max(0, x0 - mg), min(nx, x1 + mg)
        fld = gaussian_filter(solid[a:b].astype(np.float32), sigma) if sigma > 0 else solid[a:b].astype(np.float32)
        fld = fld[x0 - a:x0 - a + (x1 - x0)]
        if fld.max() < 0.5 or fld.min() > 0.5:
            continue
        v, f, _n, _ = marching_cubes(fld, 0.5, allow_degenerate=False)
        v[:, 0] += x0
        Vs.append(v); Fs.append(f + base); base += len(v)
    V = np.concatenate(Vs); F = np.concatenate(Fs)
    key = np.round(V * 4096).astype(np.int64)   # the same vertex from two slabs
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    V = V[first]; F = inv.reshape(-1)[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return V, F


def _shift(E, a, b):
    """E[y+a, z+b] (True past the edge: the ray left the grid)."""
    out = np.ones_like(E)
    ny, nz = E.shape
    ys, yd = (slice(a, ny), slice(0, ny - a)) if a >= 0 else (slice(0, ny + a), slice(-a, ny))
    zs, zd = (slice(b, nz), slice(0, nz - b)) if b >= 0 else (slice(0, nz + b), slice(-b, nz))
    out[yd, zd] = E[ys, zs]
    return out


def _escapes(shell):
    """For every cell, in how many of the 26 grid directions a straight ray gets out of the grid without touching the shell (uint8).
    A cell of a cavity that opens through a hole (a hollow torso, the pocket of a double wall) sees out only through that hole: few;
    a gap between fingers or under the chin sees out in many directions."""
    cnt = np.zeros(shell.shape, np.uint8)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                d = (dx, dy, dz)
                if d == (0, 0, 0):
                    continue
                p = next(i for i in range(3) if d[i] != 0)
                rest = [d[i] for i in range(3) if i != p]
                G = np.moveaxis(shell, p, 0); C = np.moveaxis(cnt, p, 0)
                if d[p] < 0:
                    G, C = G[::-1], C[::-1]
                n = G.shape[0]
                E = np.ones(G.shape[1:], bool)
                C[n - 1] += E
                for i in range(n - 2, -1, -1):
                    E = _shift(E & ~G[i + 1], rest[0], rest[1])
                    C[i] += E
    return cnt


def _neighbours(F, n):
    import scipy.sparse as sp
    i = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    j = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    A = sp.coo_matrix((np.ones(len(i), np.float32), (i, j)), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    return A


def _vnormals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)


def _rss():
    try:
        import resource
        return f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576:.1f} GB peak"
    except Exception:
        return ""


def clean(V, F, resolution=768, close=3, min_part=0.005, project=True, sigma=0.5, seen=3, relax=3, log=print):
    from scipy.ndimage import binary_dilation, binary_fill_holes, generate_binary_structure
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    t0 = time.time()
    V = np.asarray(V, np.float64); F = np.asarray(F, np.int64)
    F = F[(F >= 0).all(1) & (F < len(V)).all(1)]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    lo, hi = V.min(0), V.max(0)
    size = float((hi - lo).max())
    cell = size / int(resolution)
    pad = int(close) + 4
    origin = lo - pad * cell
    dims = tuple(int(x) for x in np.ceil((hi - lo) / cell).astype(int) + 2 * pad + 1)
    surf = np.zeros(dims, bool)
    for P in _samples(V.astype(np.float32), F, cell * 0.5):
        ix = np.floor((P - origin) / cell).astype(np.int32)
        surf[ix[:, 0], ix[:, 1], ix[:, 2]] = True
    log(f"[FR Clean High] {len(V)} verts {len(F)} faces, grid {dims} cell {cell:.5f}, close {close} {_rss()}")
    st = generate_binary_structure(3, 1)
    shell = binary_dilation(surf, st, iterations=int(close)) if close else surf
    inside = binary_fill_holes(shell, st)
    if seen:   # cavities that only open through a hole (bigger than `close` seals) count as inside too
        t1 = time.time()
        inside |= _escapes(shell) <= int(seen)
        log(f"[FR Clean High] cavities: {time.time() - t1:.1f}s {_rss()}")
    del shell
    outside = ~inside
    del inside
    if close:   # the outside comes back into narrow gaps (between fingers, arm and body), never through the surface
        outside = binary_dilation(outside, st, iterations=int(close), mask=~surf)
    solid = ~outside
    del outside
    nv, F2 = _mc(solid, sigma)
    V2 = nv * cell + origin
    log(f"[FR Clean High] marching cubes: {len(V2)} verts {len(F2)} faces ({time.time() - t0:.1f}s) {_rss()}")
    # one consistently outward surface: skimage orients by the gradient; check the volume sign
    vol = np.einsum("ij,ij->i", V2[F2[:, 0]], np.cross(V2[F2[:, 1]], V2[F2[:, 2]])).sum()
    if vol < 0:
        F2 = F2[:, ::-1].copy()
    # small floating pieces
    A = _neighbours(F2, len(V2))
    nc, lab = connected_components(A, directed=False)
    if nc > 1 and min_part > 0:
        cnt = np.bincount(lab[F2[:, 0]], minlength=nc)
        keep = cnt >= max(1, min_part * cnt.max())
        F2 = F2[keep[lab[F2[:, 0]]]]
        used = np.zeros(len(V2), bool); used[F2.ravel()] = True
        remap = -np.ones(len(V2), np.int64); remap[used] = np.arange(used.sum())
        V2 = V2[used]; F2 = remap[F2]
        log(f"[FR Clean High] pieces: {nc} -> {int(keep.sum())}")
        A = _neighbours(F2, len(V2))
    if not project:
        del solid
    if project:
        cen = (V[F[:, 0]] + V[F[:, 1]] + V[F[:, 2]]) / 3.0
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
        ext = np.zeros(len(F), bool)   # only faces with open air beside them: an inner wall / inner shell now inside the solid is never landed on
        hi_ix = np.array(solid.shape) - 1
        for sgn in (1.0, -1.0):
            for k in (0.75, 1.5, 2.5):
                ix = np.clip(np.floor((cen + sgn * k * cell * fn - origin) / cell).astype(np.int64), 0, hi_ix)
                ext |= ~solid[ix[:, 0], ix[:, 1], ix[:, 2]]
        log(f"[FR Clean High] outer faces {int(ext.sum())} of {len(F)}")
        del solid
        F = F[ext]; cen = cen[ext]
        tree = cKDTree(cen)

        def land(P, Nv, k=12, side=3.0):
            """The point of the original surface each vertex lands on: the nearest, but a sideways move costs `side` times more than
            one along the vertex normal (close to casting along the normal: no teeth where a bump meets the surface)."""
            best = P.copy(); dist = np.full(len(P), np.inf)
            for s0 in range(0, len(P), 150000):
                Q = P[s0:s0 + 150000]
                _d, ids = tree.query(Q, k=k, workers=-1)
                Qk = np.repeat(Q, k, axis=0); f = F[ids.reshape(-1)]
                R = _closest_tri(Qk, V[f[:, 0]], V[f[:, 1]], V[f[:, 2]])
                D = R - Qk
                dn = np.einsum("ij,ij->i", D, np.repeat(Nv[s0:s0 + 150000], k, axis=0))
                dt2 = np.maximum(np.einsum("ij,ij->i", D, D) - dn * dn, 0.0)
                d = np.sqrt(dn * dn + side * side * dt2).reshape(-1, k)
                j = d.argmin(1)
                best[s0:s0 + 150000] = R.reshape(-1, k, 3)[np.arange(len(Q)), j]
                dist[s0:s0 + 150000] = d[np.arange(len(Q)), j]
            return best, dist

        deg = np.asarray(A.sum(1)).ravel(); deg[deg == 0] = 1
        V0 = V2.copy()
        fn0 = np.cross(V0[F2[:, 1]] - V0[F2[:, 0]], V0[F2[:, 2]] - V0[F2[:, 0]])
        Vs = V2.copy()
        for _ in range(3):
            Vs = 0.5 * Vs + 0.5 * (A @ Vs) / deg[:, None]
        best, dist = land(V2, _vnormals(Vs, F2))
        on = dist < 2.5 * cell
        V2 = np.where(on[:, None], best, V2)
        off = ~on
        for _ in range(15 if off.any() else 0):   # over a sealed hole: nothing to land on -> smoothed in between the landed ones
            avg = (A @ V2) / deg[:, None]
            V2[off] = avg[off]
        for _ in range(int(relax)):   # relax + land again: the vertices spread evenly and creases stop zig-zagging between two faces
            avg = (A @ V2) / deg[:, None]
            V2 = 0.5 * V2 + 0.5 * avg
            best, dist = land(V2, _vnormals(V2, F2))
            ok = on & (dist < 1.5 * cell)
            V2[ok] = best[ok]
        if off.any():   # the seam between landed and sealed-over: two rings around the sealed patches eased in
            band = off.astype(np.float32)
            for _ in range(2):
                band = np.maximum(band, (A @ band) > 0)
            band = band > 0
            for _ in range(10):
                avg = (A @ V2) / deg[:, None]
                V2[band] = 0.5 * V2[band] + 0.5 * avg[band]
        fl = np.einsum("ij,ij->i", np.cross(V2[F2[:, 1]] - V2[F2[:, 0]], V2[F2[:, 2]] - V2[F2[:, 0]]), fn0) <= 0
        log(f"[FR Clean High] flipped faces {int(fl.sum())}")
        V2 = V2 + _vnormals(V2, F2) * (0.08 * cell) * on[:, None]   # a hair outward, so both sides of a thin sheet never meet
        log(f"[FR Clean High] landed {int(on.sum())} of {len(V2)} verts ({100 * on.mean():.1f}%), {relax} relax passes")
    log(f"[FR Clean High] done: {len(V2)} verts {len(F2)} faces in {time.time() - t0:.1f}s {_rss()}")
    return V2.astype(np.float32), F2.astype(np.int64)


if __name__ == "__main__":
    a = sys.argv[1:]
    d = np.load(a[0])
    res = int(a[2]) if len(a) > 2 else 768
    cl = int(a[3]) if len(a) > 3 else 3
    mp = float(a[4]) if len(a) > 4 else 0.005
    v, f = clean(d["V"], d["F"], res, cl, mp, log=lambda s: print(s, flush=True))
    np.savez(a[1], V=v, F=f)
