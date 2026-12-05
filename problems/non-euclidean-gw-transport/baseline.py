import numpy as np

FORMALIZER = "@Estrellajer"
HARNESS = "antigravity"
MODEL = "gemini-4-neon"

# AutoSOTA #2414 EntropicGW with progressive Sinkhorn budget:
# numItermax = 25, sink_progressive_start = 15, SINK_ARGS = {"numItermax": 40, "symmetrize": True}.
EPS = 5e-3
NUM_ITERMAX = 25
SINK_PROGRESSIVE_START = 15
SINK_NUM_ITERMAX = 40


def round_coupling(t_mat: np.ndarray, p: np.ndarray, q: np.ndarray) -> np.ndarray:
    t_mat = np.maximum(t_mat, 0.0)
    r = np.minimum(1.0, p / np.maximum(np.sum(t_mat, axis=1), 1e-30))
    t_mat = t_mat * r[:, None]
    c = np.minimum(1.0, q / np.maximum(np.sum(t_mat, axis=0), 1e-30))
    t_mat = t_mat * c[None, :]
    err_r = np.maximum(0.0, p - np.sum(t_mat, axis=1))
    err_c = np.maximum(0.0, q - np.sum(t_mat, axis=0))
    rem = float(np.sum(err_r))
    if rem > 0.0:
        t_mat = t_mat + np.outer(err_r, err_c) / rem
    return t_mat


def solve(inp):
    cx = np.asarray(inp["Cx"], dtype=np.float64)
    cy = np.asarray(inp["Cy"], dtype=np.float64)
    p = np.asarray(inp["p"], dtype=np.float64)
    q = np.asarray(inp["q"], dtype=np.float64)

    n = cx.shape[0]
    m = cy.shape[0]
    log_p = np.log(p)
    log_q = np.log(q)

    # Trivial product-marginal initialization P_0 = p q^T
    z_mat = -4.0 * np.outer(cx @ p, cy @ q)
    f = np.zeros(n, dtype=np.float64)
    g = np.zeros(m, dtype=np.float64)

    for it in range(NUM_ITERMAX):
        frac = min((it + 1) / float(NUM_ITERMAX), 1.0)
        n_sink = int(SINK_PROGRESSIVE_START + (SINK_NUM_ITERMAX - SINK_PROGRESSIVE_START) * frac)
        for _ in range(n_sink):
            a_mat = (g[None, :] - z_mat) / EPS + log_q[None, :]
            m1 = np.max(a_mat, axis=1)
            psi = -EPS * (m1 + np.log(np.sum(np.exp(a_mat - m1[:, None]), axis=1)))

            b_mat = (f[:, None] - z_mat) / EPS + log_p[:, None]
            m2 = np.max(b_mat, axis=0)
            phi = -EPS * (m2 + np.log(np.sum(np.exp(b_mat - m2[None, :]), axis=0)))

            f = 0.5 * (f + psi)
            g = 0.5 * (g + phi)

        t_mat = np.exp((f[:, None] + g[None, :] - z_mat) / EPS) * np.outer(p, q)
        z_mat = -4.0 * (cx @ t_mat @ cy)

    # Polish marginals at final cost matrix z_mat so verify() marginal error <= 1e-6 passes cleanly
    t_mat = np.maximum(t_mat, 0.0) + 1e-7 * np.outer(p, q)
    for k in range(400):
        t_mat *= (p / np.maximum(np.sum(t_mat, axis=1), 1e-30))[:, None]
        t_mat *= (q / np.maximum(np.sum(t_mat, axis=0), 1e-30))[None, :]
        if (k + 1) % 20 == 0:
            err = max(
                float(np.max(np.abs(np.sum(t_mat, axis=1) - p))),
                float(np.max(np.abs(np.sum(t_mat, axis=0) - q))),
            )
            if err <= 1e-10:
                break

    t_mat = round_coupling(t_mat, p, q)
    return {"T": t_mat}
