"""Frame Runner voxel skinning: bone weights from distances measured INSIDE the character's volume (geodesic voxel binding),
our own take on the idea behind voxel heat diffuse skinning, in numpy + scipy only (no Blender add-on, so it runs anywhere, RunComfy too).

  1. voxelize: the mesh's surface is marked in a grid (`resolution` voxels along its longest side), small gaps are closed and the
     inside is filled, so separate pieces (clothes, hats, belts) touching the body become one solid;
  2. every deform bone marks the voxels along its segment (head to tail);
  3. per bone, the shortest path through the solid (26-neighbour voxel graph) to every voxel: a weight cannot jump across empty space
     (an arm close to the body does not take the body's weights, the legs do not take each other's);
  4. per vertex: its voxel's distance + the step from the voxel centre (d); the nearest bone leads and
     each other bone weighs exp(-(d / d_nearest - 1) / falloff), so joints blend over a zone that follows the limb's thickness; smoothed a little,
     the `influence` strongest kept, normalized."""
from __future__ import annotations

import numpy as np


def _sample_tris(V, F, step):
    """Points over every triangle, about `step` apart (corners, plus a barycentric grid on the triangles bigger than `step`)."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    pts = [V, (a + b + c) / 3]
    longest = np.maximum(np.maximum(np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1)), np.linalg.norm(a - c, axis=1))
    k = np.ceil(longest / step).astype(int)
    for n in np.unique(k[k > 1]):
        sel = k == n
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = i + j <= n
        u, v = (i[keep] / n)[:, None], (j[keep] / n)[:, None]
        w = 1 - u - v
        A, B, C = a[sel], b[sel], c[sel]
        pts.append((A[:, None, :] * w[None] + B[:, None, :] * u[None] + C[:, None, :] * v[None]).reshape(-1, 3))
    return np.concatenate(pts)


def _own_ends(W, V, vc, vid, solid, src, segs, ends, origin, vs, size, cell, band, log):
    """For each end bone that runs on into the model (the head; a hand or foot tip too): the solid voxels past the plane across its start
    (the neck), connected to the bone without crossing back, are its own. Their vertices are led by it alone, after a short blend
    (`band`, a share of the model's size) above that plane: the cheeks of a big head over the shoulders are the head's, not the clavicles'."""
    from scipy import ndimage
    st = ndimage.generate_binary_structure(3, 3)
    grid = np.indices(solid.shape).reshape(3, -1).T
    centres = origin + (grid + 0.5) * vs
    b = max(band * size, vs)
    for k in ends:
        h, e, _t = segs[k]
        ax = e - h
        ln = float(np.linalg.norm(ax))
        if ln < 1e-9:
            continue
        ax = ax / ln
        # how wide the part is around its run (the head's radius, a toe's): measured outwards from several points along it, so the
        # region stays the part itself (a toe pointing forward must not take everything in front of it)
        u = np.cross(ax, [1.0, 0.0, 0.0] if abs(ax[0]) < 0.9 else [0.0, 1.0, 0.0])
        u /= np.linalg.norm(u)
        w2 = np.cross(ax, u)
        rmax = vs
        steps = np.arange(1, int(size / vs) + 1)[:, None] * vs
        for f in np.linspace(0.3, 0.9, 4):
            c0 = h + (e - h) * f
            rs = []
            for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                d = np.cos(a) * u + np.sin(a) * w2
                q = cell(c0[None] + steps * d[None])
                ins = solid[q[:, 0], q[:, 1], q[:, 2]]
                rs.append(float(np.argmin(ins) if not ins.all() else len(ins)) * vs)
            # the 75th percentile: a few directions can run on into the rest of the body (up a toe's leg), the part's own width is the rest
            rmax = max(rmax, float(np.percentile(rs, 75)))
        R = rmax * 1.15
        rel = centres - h
        along = rel @ ax
        perp = np.linalg.norm(rel - along[:, None] * ax[None], axis=1)
        past = (solid.reshape(-1) & (along > 0) & (perp < R) & (along < ln + R)).reshape(solid.shape)
        lab, _n = ndimage.label(past, st)
        pc = src[k]
        mine = np.unique(lab[pc[:, 0], pc[:, 1], pc[:, 2]])
        mine = mine[mine > 0]
        if not len(mine):
            continue
        region = np.isin(lab, mine)
        inr = region[vc[:, 0], vc[:, 1], vc[:, 2]]
        if not inr.any():
            continue
        sv = np.clip(((V[inr] - h) @ ax) / b, 0.0, 1.0)[:, None]   # 0 at the neck, 1 a band above it
        one = np.zeros((int(inr.sum()), W.shape[1]))
        one[:, k] = 1.0
        W[inr] = (1 - sv) * W[inr] + sv * one
        log(f"end bone {k}: {int(inr.sum())} vertices past its start are its own")
    return W


def _islands(V, W, edges, vs, log, passes=3):
    """Each bone should lead one region of the model. Every other, smaller patch it leads (an island of a few vertices inside another
    bone's region) goes to the bone that leads around it: neighbours by the mesh's edges and, between separate pieces, by distance."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    n = len(V)
    pairs = [np.asarray(edges, int)] if edges is not None and len(edges) else []
    near = cKDTree(V).query_pairs(r=vs * 1.5, output_type="ndarray")
    if len(near):
        pairs.append(near)
    if not pairs:
        return W
    P = np.concatenate(pairs)
    fixed = 0
    for _ in range(passes):
        lab = np.argmax(W, 1)
        same = lab[P[:, 0]] == lab[P[:, 1]]
        g = coo_matrix((np.ones(int(same.sum())), (P[same, 0], P[same, 1])), shape=(n, n))
        nc, comp = connected_components(g, directed=False)
        size = np.bincount(comp, minlength=nc)
        first = np.zeros(nc, int)
        first[comp[::-1]] = np.arange(n)[::-1]
        clab = lab[first]   # the bone that leads each patch
        big = np.zeros(W.shape[1])
        np.maximum.at(big, clab, size)   # each bone's biggest patch
        small = (size < big[clab]) & ((size < 0.25 * big[clab]) | (size < 25))   # never a bone's own main patch
        if not small.any():
            break
        a, b = P[~same, 0], P[~same, 1]
        cs = np.concatenate([comp[a], comp[b]])
        ol = np.concatenate([lab[b], lab[a]])
        keep = small[cs]
        if not keep.any():
            break
        cs, ol = cs[keep], ol[keep]
        key = cs.astype(np.int64) * W.shape[1] + ol
        uk, cnt = np.unique(key, return_counts=True)
        order = np.lexsort((-cnt, uk // W.shape[1]))
        uk, cnt = uk[order], cnt[order]
        firsts = np.r_[True, (uk[1:] // W.shape[1]) != (uk[:-1] // W.shape[1])]
        new_of = -np.ones(nc, int)
        new_of[uk[firsts] // W.shape[1]] = uk[firsts] % W.shape[1]   # the bone most of each small patch's border touches
        idx = np.nonzero(small[comp] & (new_of[comp] >= 0))[0]
        moved = len(idx)
        if moved:
            nb, ob = new_of[comp[idx]], lab[idx]
            W[idx, nb] = np.maximum(W[idx, nb], W[idx, ob])
            W[idx, ob] = 0
        W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
        fixed += moved
        if not moved:
            break
    if fixed:
        log(f"{fixed} vertices in small patches given to the bone around them")
    return W


def solve(V, F, bones, resolution=128, falloff=0.05, influence=4, edges=None, smooth_iters=3, close_gaps=0, skin_cost=4.0, visibility=True, vis_cost=8.0, islands=True, own_ends=True, own_band=0.05, behind_cost=2.0, log=print):
    """V: (n, 3) world vertices, F: (m, 3) triangles, bones: [(name, head, tail[, is_end_bone[, parent name or None]])] world. Returns (names, W) with W (n, len(bones))."""
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    V = np.asarray(V, float)
    F = np.asarray(F, int)
    H = np.array([b[1] for b in bones], float)
    T = np.array([b[2] for b in bones], float)
    lo = np.minimum(V.min(0), np.minimum(H.min(0), T.min(0)))
    hi = np.maximum(V.max(0), np.maximum(H.max(0), T.max(0)))
    size = float((hi - lo).max()) or 1.0
    vs = size / max(16, int(resolution))
    origin = lo - 3 * vs
    dims = np.ceil((hi - lo) / vs).astype(int) + 7
    log(f"voxel grid {tuple(dims)}, voxel {vs * 1000:.1f} mm")

    def cell(P):
        return np.clip(np.floor((P - origin) / vs).astype(int), 0, dims - 1)

    surf = np.zeros(dims, bool)
    c = cell(_sample_tris(V, F, vs * 0.5))
    surf[c[:, 0], c[:, 1], c[:, 2]] = True
    # fill the inside (close_gaps > 0: first close gaps that wide, in voxels; it can also fuse a big head to the shoulders)
    st = ndimage.generate_binary_structure(3, 3)
    solid = ndimage.binary_fill_holes(surf) if close_gaps == 0 else \
        ndimage.binary_erosion(ndimage.binary_fill_holes(ndimage.binary_dilation(surf, st, iterations=close_gaps)), st, iterations=close_gaps) | surf
    # a mesh that is not closed (an open neck, eye holes, a head made of pieces) is not filled by the above: a hollow head left the head's
    # vertices far from every bone. So also inside: every voxel the surface encloses on at least 5 of the 6 axis directions
    # (looking out through one hole still counts as inside)
    s1 = ndimage.binary_dilation(surf, st, iterations=1)
    blocked = np.zeros(dims, np.int8)
    for ax in range(3):
        fwd = np.flip(np.cumsum(np.flip(s1, ax), axis=ax), ax) > 0   # surface somewhere ahead
        bwd = np.cumsum(s1, axis=ax) > 0                              # surface somewhere behind
        blocked += fwd.astype(np.int8) + bwd.astype(np.int8)
    enclosed = blocked >= 5
    lab, nlab = ndimage.label(enclosed & ~surf, st)
    if nlab:   # only pockets that touch the surface (no free-floating blocks of air between parts)
        touch = np.unique(lab[ndimage.binary_dilation(surf, st) & (lab > 0)])
        enclosed = np.isin(lab, touch[touch > 0])
    solid |= enclosed

    # the bones' voxels (a bone outside the volume still gets its own voxels). An end bone (head, finger / toe tips: no bone starts
    # at its tail) goes on along its direction to the surface: a big cartoon head above a short head bone is all the head's
    def inside(P):
        q = cell(P)
        return solid[q[:, 0], q[:, 1], q[:, 2]]
    src, segs, ends = [], [], []
    for k, (h, t) in enumerate(zip(H, T)):
        seg = t - h
        ln = float(np.linalg.norm(seg))
        e = t
        leaf = bones[k][3] if len(bones[k]) > 3 else not any(np.linalg.norm(H[j] - t) < max(vs, ln * 0.3) for j in range(len(bones)) if j != k)
        if ln > 1e-9 and leaf:
            steps = t[None] + (seg / ln)[None] * (np.arange(1, int(size / (vs * 0.5)) + 1) * vs * 0.5)[:, None]
            ins = np.nonzero(inside(steps))[0]
            if len(ins):   # the last point still inside the model (through a mouth or a gap under a hat, on to the top)
                e = steps[ins[-1]]
                ends.append(k)
        n = max(2, int(np.ceil(np.linalg.norm(e - h) / (vs * 0.5))) + 1)
        pc = cell(h[None] + (e - h)[None] * np.linspace(0, 1, n)[:, None])
        solid[pc[:, 0], pc[:, 1], pc[:, 2]] = True
        src.append(pc)
        segs.append((h, e, t))

    skin = solid & ~ndimage.binary_erosion(solid, st, iterations=1)
    ids = -np.ones(dims, np.int64)
    nz = np.argwhere(solid)
    ids[nz[:, 0], nz[:, 1], nz[:, 2]] = np.arange(len(nz))
    log(f"{len(nz)} solid voxels, {len(bones)} bones")

    # 26-neighbour graph (13 directions, undirected), edge length in metres
    rows, cols, wts = [], [], []
    X, Y, Z = dims
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if (dx, dy, dz) <= (0, 0, 0):
                    continue
                sa = tuple(slice(0, L - d) if d > 0 else slice(-d, L) if d < 0 else slice(0, L) for d, L in zip((dx, dy, dz), (X, Y, Z)))
                sb = tuple(slice(d, L) if d > 0 else slice(0, L + d) if d < 0 else slice(0, L) for d, L in zip((dx, dy, dz), (X, Y, Z)))
                a, b = ids[sa], ids[sb]
                m = (a >= 0) & (b >= 0)
                rows.append(a[m]); cols.append(b[m])
                # a step from skin voxel to skin voxel costs `skin_cost` times more: where two parts only touch (a big head on the
                # shoulders, an arm on the body) the paths do not take that thin contact as a short cut
                sk = skin[sa][m] & skin[sb][m]
                wts.append(vs * float(np.sqrt(dx * dx + dy * dy + dz * dz)) * np.where(sk, skin_cost, 1.0))
    n = len(nz)
    G = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()

    # each vertex -> its voxel (or the nearest solid one) and the step from that voxel's centre
    vc = cell(V)
    near = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
    vc = np.stack([near[i][vc[:, 0], vc[:, 1], vc[:, 2]] for i in range(3)], 1)
    vid = ids[vc[:, 0], vc[:, 1], vc[:, 2]]
    off = np.linalg.norm(V - (origin + (vc + 0.5) * vs), axis=1)

    D = np.full((len(V), len(bones)), np.inf)
    for k, pc in enumerate(src):
        s = np.unique(ids[pc[:, 0], pc[:, 1], pc[:, 2]])
        d = dijkstra(G, directed=False, indices=s, min_only=True)
        D[:, k] = (d[vid] + off) / size
    # behind a bone's start (towards its parent: the hips above a leg, the chest inward of an arm, the chest below the head) it weighs
    # less: each metre behind its head adds `behind_cost` metres. The parent's side stays the parent's; the root bone has no "behind"
    if behind_cost:
        for k, (_n, h, t, *rest) in enumerate(bones):
            if len(rest) > 1 and rest[1] is None:
                continue
            ax = t - h
            ln = float(np.linalg.norm(ax))
            if ln < 1e-9:
                continue
            back = np.maximum(0.0, -((V - h) @ (ax / ln)))
            D[:, k] = D[:, k] + behind_cost * back / size
    # a bone a vertex cannot see through the volume does not weigh on it (the straight line to the bone leaves the model: a cheek of a
    # big head above the shoulders does not take the arm, though the arm is near); a vertex that sees no bone keeps them all
    if visibility:
        vis = np.zeros(D.shape)
        nsmp = 48
        tt = np.linspace(0.08, 1.0, nsmp)[None, :, None]
        def sees(h, e):
            ab = e - h
            u = np.clip(((V - h) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
            q = h[None] + u[:, None] * ab[None]
            P = (V[:, None, :] + (q - V)[:, None, :] * tt).reshape(-1, 3)
            return inside(P).reshape(len(V), nsmp).mean(1)
        for k, (h, e, t) in enumerate(segs):   # the bone itself, or its run on to the surface (an end bone)
            vis[:, k] = np.maximum(sees(h, t), sees(h, e) if e is not t else 0.0)
        # soft: a bone seen through some empty space is farther, never out (a hard cut made holes: goggles over a head, a vertex
        # in a crease saw no head bone and took the chest's). Each 10% of the line outside the model adds 80% to the distance
        D = D * (1.0 + vis_cost * (1.0 - vis))
    # the nearest bone (through the volume) leads; the others fade in only within `falloff` (a share of the model's size) of it,
    # so a joint blends over a short zone and a far vertex never gets a mix of everything
    dmin = D.min(1, keepdims=True)
    # the blend is relative to how far the nearest bone is (d / d_nearest - 1): a joint inside a thin limb blends over a short stretch,
    # a big head or a thick body over a wider one, and a face far from the neck no longer shares the neck's weight (a fixed distance did)
    rel = D / np.maximum(dmin, vs / size) - 1.0
    W = np.where(np.isfinite(D), np.exp(-rel / max(falloff, 1e-3)), 0.0)
    W /= np.maximum(W.sum(1, keepdims=True), 1e-12)

    if own_ends:   # an end bone (the head) owns all of the volume past its start: a big head is the head's, whatever is near it
        W = _own_ends(W, V, vc, vid, solid, src, segs, ends, origin, vs, size, cell, own_band, log)

    if islands:   # spots: a few vertices led by a bone whose own region is elsewhere (a patch of the head led by the chest)
        W = _islands(V, W, edges, vs, log)

    if edges is not None and smooth_iters:   # a little smoothing over the mesh (no voxel steps on the surface)
        e = np.asarray(edges, int)
        deg = np.bincount(e.ravel(), minlength=len(V)).astype(float)[:, None]
        for _ in range(smooth_iters):
            acc = np.zeros_like(W)
            np.add.at(acc, e[:, 0], W[e[:, 1]])
            np.add.at(acc, e[:, 1], W[e[:, 0]])
            W = np.where(deg > 0, 0.5 * W + 0.5 * acc / np.maximum(deg, 1), W)

    if influence and influence < W.shape[1]:   # the strongest `influence` bones per vertex
        cut = np.partition(W, -influence, axis=1)[:, -influence][:, None]
        W = np.where(W >= cut, W, 0)
    W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
    return [b[0] for b in bones], W
