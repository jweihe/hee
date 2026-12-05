import numpy as np

FORMALIZER = "@Estrellajer"
HARNESS = "antigravity"
MODEL = "gemini-4-neon"
MODE = "minimize"
TARGET = 0.0015
CASES = 6
TIME_LIMIT_S = 15.0

N_ACTIONS = 1024


def generate(seed: int):
    rng = np.random.RandomState(seed)
    q1, _ = np.linalg.qr(rng.randn(N_ACTIONS, N_ACTIONS))
    q2, _ = np.linalg.qr(rng.randn(N_ACTIONS, N_ACTIONS))
    sv = (np.arange(1, N_ACTIONS + 1, dtype=np.float64)) ** (-1.0)
    sv[:12] *= 16.0
    spec_core = (q1 * sv) @ q2.T * np.sqrt(N_ACTIONS)

    raw = rng.randn(N_ACTIONS, N_ACTIONS)
    skew = (raw - raw.T) / np.sqrt(2.0 * N_ACTIONS)

    r_idx = rng.permutation(N_ACTIONS).astype(np.float64) + 1.0
    c_idx = rng.permutation(N_ACTIONS).astype(np.float64) + 1.0
    r_scale = (r_idx / N_ACTIONS) ** (-0.42)
    c_scale = (c_idx / N_ACTIONS) ** (-0.42)

    b = N_ACTIONS // 4
    block = np.zeros((N_ACTIONS, N_ACTIONS), dtype=np.float64)
    for k in range(2):
        s0 = k * 2 * b
        sub = rng.randn(b, b) * 1.5
        block[s0:s0 + b, s0 + b:s0 + 2 * b] += sub
        block[s0 + b:s0 + 2 * b, s0:s0 + b] -= sub.T * 0.85

    kb = 96
    p0 = rng.permutation(N_ACTIONS)
    idx0, idx1, idx2 = p0[:kb], p0[kb:2 * kb], p0[2 * kb:3 * kb]
    sub_b = rng.randn(kb, kb) * 1.5 + 4.5
    block[np.ix_(idx0, idx1)] += sub_b
    block[np.ix_(idx1, idx0)] -= sub_b.T * 0.8
    block[np.ix_(idx1, idx2)] += sub_b
    block[np.ix_(idx2, idx1)] -= sub_b.T * 0.8
    block[np.ix_(idx2, idx0)] += sub_b
    block[np.ix_(idx0, idx2)] -= sub_b.T * 0.8

    mask = rng.rand(N_ACTIONS, N_ACTIONS) < 0.015
    heavy = np.zeros((N_ACTIONS, N_ACTIONS), dtype=np.float64)
    heavy[mask] = rng.standard_t(df=2.0, size=int(np.sum(mask))).clip(-15.0, 15.0) * 0.8

    payoff = (1.6 * spec_core + 2.2 * skew + 0.55 * block) * (r_scale[:, None] * c_scale[None, :]) + heavy
    v_shift = (1.0 if seed % 2 == 0 else -1.0) * rng.uniform(0.5, 1.5)
    payoff = payoff + v_shift
    return {"A": np.ascontiguousarray(payoff, dtype=np.float64)}


def _valid_simplex(vec) -> bool:
    if isinstance(vec, np.ndarray):
        if vec.ndim != 1 or vec.shape[0] != N_ACTIONS:
            return False
        if vec.dtype.kind not in ("i", "u", "f"):
            return False
        arr = np.asarray(vec, dtype=np.float64)
    elif isinstance(vec, (list, tuple)):
        if len(vec) != N_ACTIONS:
            return False
        for v in vec:
            if not isinstance(v, (int, float, np.integer, np.floating)) or isinstance(v, (bool, np.bool_)):
                return False
        arr = np.asarray(vec, dtype=np.float64)
    else:
        return False

    if not bool(np.all(np.isfinite(arr))):
        return False
    if float(np.min(arr)) < -1e-12:
        return False
    if abs(float(np.sum(arr)) - 1.0) > 1e-9:
        return False
    return True


def verify(inp, out, ref_out) -> bool:
    if not isinstance(out, dict):
        return False
    if "x" not in out or "y" not in out:
        return False
    return _valid_simplex(out["x"]) and _valid_simplex(out["y"])


def score(inp, out) -> float:
    payoff = np.asarray(inp["A"], dtype=np.float64)
    x = np.asarray(out["x"], dtype=np.float64)
    y = np.asarray(out["y"], dtype=np.float64)
    return float(np.max(payoff @ y) - np.min(x @ payoff))
