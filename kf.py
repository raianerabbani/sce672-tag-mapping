import math
import numpy as np

GATE_CHI2_1DOF = 3.84
ELLIPSE_SCALE_2DOF = math.sqrt(5.99)


def wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def init_filter(d_r: float, s_o: float, z_half_2: float, z_half_3: float,
                sigma_r: float, sigma_s: float, sigma_rel: float):
    """Initialise x = [D, s, y2, y3], P, and R (K6-K10)."""
    a0 = d_r - s_o
    x = np.array([d_r, s_o, a0 * math.tan(z_half_2), a0 * math.tan(z_half_3)], dtype=float)
    P = np.diag([sigma_r ** 2, sigma_s ** 2, 0.300 ** 2, 0.300 ** 2]).astype(float)
    return x, P, sigma_rel ** 2


def kf_step(x: np.ndarray, P: np.ndarray, R: float,
            z: float, tag: int, at_halfway: bool):
    """Predict and scalar relative-bearing update (K11-K24)."""
    if tag not in (2, 3):
        raise ValueError(f"tag must be 2 or 3, got {tag}")

    x_bar = x.copy()
    P_bar = P.copy()

    idx = 2 if tag == 2 else 3
    D_bar, s_bar, yi_bar = float(x_bar[0]), float(x_bar[1]), float(x_bar[idx])

    a = (D_bar - s_bar) if at_halfway else D_bar
    q = a * a + yi_bar * yi_bar
    h = math.atan2(yi_bar, a)
    e = wrap(z - h)

    H = np.zeros(4, dtype=float)
    H[0] = -yi_bar / q
    H[1] = (yi_bar / q) if at_halfway else 0.0
    H[idx] = a / q

    g = P_bar @ H
    S = float(H @ g + R)
    d2 = (e * e) / S

    if d2 > GATE_CHI2_1DOF:
        return x_bar, P_bar, {
            "a": a, "q": q, "h": h, "e": e, "H": H, "g": g,
            "S": S, "d2": d2, "K": np.zeros(4), "accepted": False,
        }

    K = g / S
    x_new = x_bar + K * e
    P_new = P_bar - np.outer(g, g) / S

    if np.any(np.diag(P_new) > np.diag(P_bar) + 1e-15):
        raise AssertionError("diagonal of P grew")
    if not np.allclose(P_new, P_new.T, atol=1e-15):
        raise AssertionError("P_new not symmetric")

    return x_new, P_new, {
        "a": a, "q": q, "h": h, "e": e, "H": H, "g": g,
        "S": S, "d2": d2, "K": K, "accepted": True,
    }


def summarize_state(x: np.ndarray, P: np.ndarray):
    """Pairwise distances and 1-sigma uncertainties from x and P (K25-K26)."""
    D, s, y2, y3 = [float(v) for v in x]
    p22, p33, p23 = float(P[2, 2]), float(P[3, 3]), float(P[2, 3])
    return {
        "D": D, "s": s, "y2": y2, "y3": y3,
        "sigma_D": math.sqrt(max(0.0, float(P[0, 0]))),
        "sigma_s": math.sqrt(max(0.0, float(P[1, 1]))),
        "d12": abs(y2), "sigma_12": math.sqrt(max(0.0, p22)),
        "d13": abs(y3), "sigma_13": math.sqrt(max(0.0, p33)),
        "d23": abs(y2 - y3), "sigma_23": math.sqrt(max(0.0, p22 + p33 - 2.0 * p23)),
    }


def run_trial(d_r: float, s_o: float, readings: list,
              sigma_r: float, sigma_s: float, sigma_rel: float):
    """Run K6-K28 on a sequence of (z, tag, at_halfway) readings."""
    z_half_2 = next(z for z, tag, half in readings if half and tag == 2)
    z_half_3 = next(z for z, tag, half in readings if half and tag == 3)
    x, P, R = init_filter(d_r, s_o, z_half_2, z_half_3, sigma_r, sigma_s, sigma_rel)

    accepted_d2, rejected, history = [], 0, []
    for z, tag, at_halfway in readings:
        x, P, info = kf_step(x, P, R, z, tag, at_halfway)
        if info["accepted"]:
            accepted_d2.append(info["d2"])
        else:
            rejected += 1
        history.append((x.copy(), np.sqrt(np.diag(P)), info["d2"], info["accepted"]))

    summary = summarize_state(x, P)
    summary["mean_d2"] = float(np.mean(accepted_d2)) if accepted_d2 else float("nan")
    summary["accepted_count"] = len(accepted_d2)
    summary["rejected_count"] = rejected
    summary["delta_D"] = summary["D"] - d_r
    summary["delta_s"] = summary["s"] - s_o
    return x, P, summary, history
