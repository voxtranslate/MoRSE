"""
Utilities: seeding, priority-flood drainage routing (contributing area of every cell) and GeoTIFF writing.
"""
import heapq
import os

import numpy as np
import torch


def seed_all(s):
    np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def priority_flood(z):
    """Priority-flood (Barnes et al. 2014) on a rectangular DEM. Seeds are the border cells; every other cell is reached from the neighbour
    that floods it, which then is its downstream receiver. Returns (order, parent): pop order (receivers always precede the cells they drain)
    and the flat index of the receiver of every cell (-1 for border seeds)."""
    H, W = z.shape; Wp = W + 2
    zp = np.full((H + 2, Wp), np.inf); zp[1:-1, 1:-1] = z
    zf = zp.ravel().tolist()
    seen = bytearray((H + 2) * Wp)
    for i in range(H + 2):
        seen[i * Wp] = 1; seen[i * Wp + Wp - 1] = 1
    for j in range(Wp):
        seen[j] = 1; seen[(H + 1) * Wp + j] = 1
    nb = (-Wp - 1, -Wp, -Wp + 1, -1, 1, Wp - 1, Wp, Wp + 1)
    heap = []
    for i in range(1, H + 1):
        for j in ((1, W) if 1 < W else (1,)):
            heap.append((zf[i * Wp + j], i * Wp + j)); seen[i * Wp + j] = 1
    for j in range(2, W):
        for i in (1, H):
            if not seen[i * Wp + j]:
                heap.append((zf[i * Wp + j], i * Wp + j)); seen[i * Wp + j] = 1
    heapq.heapify(heap)
    parent = [-1] * ((H + 2) * Wp); order = []
    pop, push = heapq.heappop, heapq.heappush
    while heap:
        zc, c = pop(heap); order.append(c)
        for d in nb:
            n = c + d
            if not seen[n]:
                seen[n] = 1; parent[n] = c
                zn = zf[n]; push(heap, (zn if zn > zc else zc, n))
    order = np.array(order, dtype=np.int64); parent = np.array(parent, dtype=np.int64)
    def unpad(a):
        r, cc = np.divmod(a, Wp); return (r - 1) * W + (cc - 1)
    order = unpad(order)
    ii, jj = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    par = parent[((ii + 1) * Wp + jj + 1).ravel()]
    par = np.where(par >= 0, unpad(np.maximum(par, 0)), -1)
    return order, par


def drainage_area_km2(z, cell_m=30.0):
    """Contributing area (km2) of every cell from the priority-flood drainage tree of the DEM."""
    H, W = z.shape; order, par = priority_flood(z)
    pl = par.tolist(); al = [1.0] * (H * W)
    for cidx in order[::-1].tolist():
        p = pl[cidx]
        if p >= 0:
            al[p] += al[cidx]
    return (np.array(al) * cell_m ** 2 / 1e6).reshape(H, W)


def save_map(path, arr, tags=None):
    """Georeferenced float32 GeoTIFF (tags copied from the archive's DEM) when tifffile is available, else .npy next to it."""
    a = np.asarray(arr, "float32")
    try:
        import tifffile
        tifffile.imwrite(path, a, extratags=tags or [], compression="deflate")
    except Exception:
        np.save(os.path.splitext(path)[0] + ".npy", a)
