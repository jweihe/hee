import numpy as np
from scipy.sparse.csgraph import shortest_path

FORMALIZER = "@Estrellajer"
HARNESS = "antigravity"
MODEL = "gemini-4-neon"
MODE = "minimize"
TARGET = 0.005
CASES = 6
TIME_LIMIT_S = 15.0

N_CLUSTERS = 12
NX_PER_CLUSTER = 16
NY_PER_CLUSTER = 17


def sample_cluster_points(ctype: int, n_pts: int, rng) -> np.ndarray:
    if ctype == 1:
        half = n_pts // 2
        s = np.concatenate([np.full(half, -1.6), np.full(n_pts - half, 1.6)])
        return np.stack([
            s + 0.08 * rng.normal(size=n_pts),
            0.12 * rng.normal(size=n_pts),
            0.12 * rng.normal(size=n_pts),
        ], axis=1)
    if ctype == 2:
        ang = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
        rad = 1.2 + 0.35 * np.cos(3.0 * ang)
        return np.stack([
            rad * np.cos(ang) + 0.05 * rng.normal(size=n_pts),
            rad * np.sin(ang) + 0.05 * rng.normal(size=n_pts),
            0.35 * np.sin(3.0 * ang) + 0.05 * rng.normal(size=n_pts),
        ], axis=1)
    arm = np.arange(n_pts) % 3
    rad = np.linspace(0.08, 1.45, n_pts)
    ang = arm * (2.0 * np.pi / 3.0)
    return np.stack([rad * np.cos(ang), rad * np.sin(ang), 0.06 * rng.normal(size=n_pts)], axis=1)


def build_local_geodesic(z: np.ndarray, target_mean: float) -> np.ndarray:
    n = z.shape[0]
    diff = np.abs(z[:, None, :] - z[None, :, :])
    d_loc = np.sum(diff ** 1.5, axis=-1) ** (1.0 / 1.5)
    w_mat = np.full((n, n), np.inf, dtype=np.float64)
    np.fill_diagonal(w_mat, 0.0)
    for i in range(n):
        nbrs = np.argsort(d_loc[i])[1:5]
        for j in nbrs:
            w = float(d_loc[i, j]) + 1e-4
            if w < w_mat[i, j]:
                w_mat[i, j] = w
                w_mat[j, i] = w
    visited = [0]
    rem = set(range(1, n))
    while rem:
        best_u = 0
        best_v = 0
        best_d = np.inf
        for u in visited:
            for v in rem:
                if d_loc[u, v] < best_d:
                    best_d = float(d_loc[u, v])
                    best_u = u
                    best_v = v
        w = best_d + 1e-4
        if w < w_mat[best_u, best_v]:
            w_mat[best_u, best_v] = w
            w_mat[best_v, best_u] = w
        visited.append(best_v)
        rem.remove(best_v)
    c_loc = shortest_path(w_mat, directed=False)
    return w_mat * (target_mean / float(np.mean(c_loc)))


def build_full_space(n_per_c: int, pts_list, macro_edges, w1: float, w2: float, rng, jitter_bridges: bool) -> np.ndarray:
    tot = N_CLUSTERS * n_per_c
    w_mat = np.full((tot, tot), np.inf, dtype=np.float64)
    np.fill_diagonal(w_mat, 0.0)
    for c in range(N_CLUSTERS):
        wc = build_local_geodesic(pts_list[c], 0.80)
        idx = c * n_per_c
        w_mat[idx:idx + n_per_c, idx:idx + n_per_c] = wc
    for c1, c2, bw in macro_edges:
        jit = float(rng.uniform(0.96, 1.04)) if jitter_bridges else 1.0
        if abs(bw - w1) < 1e-6:
            off = 0
        elif abs(bw - w2) < 1e-6:
            off = n_per_c // 3
        else:
            off = (2 * n_per_c) // 3
        u = c1 * n_per_c + off
        v = c2 * n_per_c + off
        w = bw * jit
        if w < w_mat[u, v]:
            w_mat[u, v] = w
            w_mat[v, u] = w
    dist = shortest_path(w_mat, directed=False)
    dist = dist / float(np.sqrt(np.mean(dist * dist)))
    return dist


def generate(seed: int):
    rng = np.random.default_rng(seed)
    n_tot = N_CLUSTERS * NX_PER_CLUSTER
    m_tot = N_CLUSTERS * NY_PER_CLUSTER

    c_perm = rng.permutation(N_CLUSTERS)
    w1 = float(rng.uniform(0.55, 0.70))
    w2 = float(rng.uniform(0.95, 1.15))
    w3 = float(rng.uniform(1.45, 1.75))
    raw_edges = [
        (0, 6, w1), (1, 7, w1), (2, 8, w1), (3, 9, w1), (4, 10, w1), (5, 11, w1),
        (0, 1, w2), (2, 3, w2), (4, 5, w2), (6, 7, w2), (8, 9, w2), (10, 11, w2),
        (1, 2, w3), (3, 4, w3), (5, 0, w3), (7, 8, w3), (9, 10, w3), (11, 6, w3),
    ]
    macro_edges = [(int(c_perm[u]), int(c_perm[v]), w) for u, v, w in raw_edges]

    ctype = int(rng.integers(1, 4))

    pts_x = [sample_cluster_points(ctype, NX_PER_CLUSTER, rng) for _ in range(N_CLUSTERS)]
    pts_y = [sample_cluster_points(ctype, NY_PER_CLUSTER, rng) for _ in range(N_CLUSTERS)]

    cx = build_full_space(NX_PER_CLUSTER, pts_x, macro_edges, w1, w2, rng, False)
    cy_raw = build_full_space(NY_PER_CLUSTER, pts_y, macro_edges, w1, w2, rng, True)

    perm_y = rng.permutation(m_tot)
    cy = cy_raw[np.ix_(perm_y, perm_y)]

    p = np.empty(n_tot, dtype=np.float64)
    q_raw = np.empty(m_tot, dtype=np.float64)
    for c in range(N_CLUSTERS):
        wx = rng.uniform(0.85, 1.15, size=NX_PER_CLUSTER)
        p[c * NX_PER_CLUSTER:(c + 1) * NX_PER_CLUSTER] = (wx / float(np.sum(wx))) / float(N_CLUSTERS)
        wy = rng.uniform(0.85, 1.15, size=NY_PER_CLUSTER)
        q_raw[c * NY_PER_CLUSTER:(c + 1) * NY_PER_CLUSTER] = (wy / float(np.sum(wy))) / float(N_CLUSTERS)
    q = q_raw[perm_y]

    return {"Cx": cx, "Cy": cy, "p": p, "q": q}


def has_bool(val) -> bool:
    if isinstance(val, bool):
        return True
    if isinstance(val, np.ndarray):
        return val.dtype == np.bool_
    if isinstance(val, (list, tuple)):
        for item in val:
            if has_bool(item):
                return True
    return False


def verify(inp, out, ref_out) -> bool:
    if not isinstance(out, dict) or "T" not in out:
        return False
    raw_t = out["T"]
    if has_bool(raw_t):
        return False
    try:
        t_mat = np.asarray(raw_t, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    p = np.asarray(inp["p"], dtype=np.float64)
    q = np.asarray(inp["q"], dtype=np.float64)
    if t_mat.ndim != 2 or t_mat.shape != (p.shape[0], q.shape[0]):
        return False
    if not bool(np.all(np.isfinite(t_mat))):
        return False
    if float(np.min(t_mat)) < -1e-12:
        return False
    row_err = float(np.max(np.abs(np.sum(t_mat, axis=1) - p)))
    col_err = float(np.max(np.abs(np.sum(t_mat, axis=0) - q)))
    return row_err <= 1e-6 and col_err <= 1e-6


def score(inp, out) -> float:
    cx = np.asarray(inp["Cx"], dtype=np.float64)
    cy = np.asarray(inp["Cy"], dtype=np.float64)
    t_mat = np.asarray(out["T"], dtype=np.float64)
    r = np.sum(t_mat, axis=1)
    c = np.sum(t_mat, axis=0)
    cxx = float(np.sum((cx * cx) * (r[:, None] * r[None, :])))
    cyy = float(np.sum((cy * cy) * (c[:, None] * c[None, :])))
    cxy = float(np.sum((cx @ t_mat @ cy.T) * t_mat))
    return float(cxx + cyy - 2.0 * cxy)
