import numpy as np

FORMALIZER = "@Estrellajer"
HARNESS = "antigravity"
MODEL = "gemini-4-neon"


def _proj_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0.0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    w = np.maximum(v - theta, 0.0)
    s = float(np.sum(w))
    if s > 0.0:
        w /= s
    return w


def _est_spectral_norm(mat: np.ndarray, n_iter: int = 10) -> float:
    _, m = mat.shape
    v = np.ones(m, dtype=np.float64) / np.sqrt(float(m))
    for _ in range(n_iter):
        u = mat @ v
        nu = float(np.linalg.norm(u))
        if nu > 1e-12:
            u /= nu
        v = mat.T @ u
        nv = float(np.linalg.norm(v))
        if nv > 1e-12:
            v /= nv
    return float(np.linalg.norm(mat @ v)) or 1.0


def solve(inp):
    """ScheduledPGD (AutoSOTA #3011): asymmetric Euclidean perturbation with cosine annealing."""
    payoff = np.asarray(inp["A"], dtype=np.float64)
    n, m = payoff.shape
    ac = payoff - float(np.mean(payoff))
    spec = _est_spectral_norm(ac, 10)
    lr = 1.0 / spec

    iters = 2200
    mu0 = 1.5
    mu_min = 1e-4
    asym = 1.5

    x = np.full(n, 1.0 / float(n), dtype=np.float64)
    y = np.full(m, 1.0 / float(m), dtype=np.float64)
    for t in range(iters):
        cos_w = 0.5 * (1.0 + np.cos(np.pi * t / float(iters - 1)))
        mu_x = mu_min + (mu0 - mu_min) * cos_w
        mu_y = mu_min + (mu0 * asym - mu_min) * cos_w
        gx = ac @ y - mu_x * x
        x = _proj_simplex(x + lr * gx)
        gy = -(ac.T @ x) - mu_y * y
        y = _proj_simplex(y + lr * gy)

    return {"x": x.tolist(), "y": y.tolist()}
