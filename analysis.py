import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch
import numpy as np
import yaml

from kf import ELLIPSE_SCALE_2DOF, init_filter, kf_step, run_trial, summarize_state


def covariance_ellipse_params(P_2x2: np.ndarray, scale: float = ELLIPSE_SCALE_2DOF):
    vals, vecs = np.linalg.eigh(P_2x2)
    vals = np.maximum(vals, 0.0)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    width = 2.0 * scale * math.sqrt(vals[0])
    height = 2.0 * scale * math.sqrt(vals[1])
    angle_deg = math.degrees(math.atan2(vecs[1, 0], vecs[0, 0]))
    return width, height, angle_deg


def rescale_bearing(z: float, alpha_log: float, alpha_cal: float) -> float:
    if math.isclose(alpha_log, alpha_cal, rel_tol=1e-9):
        return z
    return math.atan(math.tan(z) * (alpha_log / alpha_cal))


def plot_setup_sketch(out_path: Path):
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.set_xlim(-0.22, 2.35)
    ax.set_ylim(-0.68, 0.72)
    ax.set_aspect("equal")
    ax.axis("off")

    D = 1.79
    ax.plot([0.0, D], [0.0, 0.0], "--", color="#555555", lw=1.2, zorder=1)
    ax.plot([D, D], [-0.50, 0.58], "-", color="#8B5A2B", lw=3.8, solid_capstyle="butt", zorder=2)

    robot_box = FancyBboxPatch((-0.10, -0.10), 0.29, 0.20, boxstyle="round,pad=0.02",
                               facecolor="#DCE8F5", edgecolor="#1F4E79", lw=1.3, zorder=3)
    ax.add_patch(robot_box)
    ax.plot(0.0, 0.0, "o", color="#1F4E79", ms=5, zorder=4)
    ax.plot(0.19, 0.0, "s", color="#C0392B", ms=4.5, zorder=4)
    ax.text(-0.02, -0.18, "Start $(0,0)$\nCamera origin", ha="center", va="top", fontsize=8.5)
    ax.annotate("Front bumper\n($+\\Delta x = 0.1876$ m)", xy=(0.19, 0.03), xytext=(0.48, 0.30),
                arrowprops=dict(arrowstyle="->", color="#C0392B", lw=0.9),
                fontsize=8, color="#C0392B", ha="center")

    ax.plot(0.90, 0.0, "o", color="#7F8C8D", ms=6, zorder=4)
    ax.text(0.90, -0.12, "Halfway\n($s_o \\approx D_r/2$)", ha="center", va="top", fontsize=8.5, color="#444444")

    for tx, ty, lbl in [(D, 0.0, "Tag 1 $(D, 0)$"), (D, 0.45, "Tag 2 $(D, y_2)$"), (D, -0.35, "Tag 3 $(D, y_3)$")]:
        ax.plot(tx, ty, "o", color="#1F618D", ms=6, zorder=5)
        ax.text(tx + 0.06, ty, lbl, va="center", ha="left", fontsize=8.5)

    ax.annotate("", xy=(0.45, 0.0), xytext=(0.0, 0.0),
                arrowprops=dict(arrowstyle="->", color="#1F4E79", lw=1.3))
    ax.text(0.46, 0.04, "$+x$", fontsize=9, color="#1F4E79")
    ax.annotate("", xy=(0.0, 0.45), xytext=(0.0, 0.0),
                arrowprops=dict(arrowstyle="->", color="#1F4E79", lw=1.3))
    ax.text(0.04, 0.44, "$+y$ (left)", fontsize=9, color="#1F4E79")

    ax.annotate("", xy=(D, -0.45), xytext=(0.19, -0.45),
                arrowprops=dict(arrowstyle="<->", color="#C0392B", lw=0.9, ls="--"))
    ax.text(0.99, -0.42, "Manual ruler $r = 1.600$ m", ha="center", va="bottom", fontsize=8, color="#C0392B")

    ax.annotate("", xy=(D, -0.58), xytext=(0.0, -0.58),
                arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.0))
    ax.text(D / 2.0, -0.62, "$D_r = r + \\Delta x = 1.788$ m", ha="center", va="top", fontsize=8.5)

    fig.tight_layout(pad=0.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_tag_ellipses(D: float, y2: float, y3: float, P: np.ndarray,
                      out_path: Path, title: str, truth=None, all_trials=None):
    fig, ax = plt.subplots(figsize=(5.8, 3.6))

    if all_trials:
        for k, (x_t, P_t) in enumerate(all_trials):
            lbl_e = "Trial estimates (T1–T5)" if k == 0 else None
            ax.plot([x_t[0], x_t[0], x_t[0]], [0.0, x_t[2], x_t[3]],
                    "o", color="#1F4E79", ms=4.5, alpha=0.85, label=lbl_e)
            for idx in (2, 3):
                block = P_t[np.ix_([0, idx], [0, idx])]
                w, h, ang = covariance_ellipse_params(block)
                ell = Ellipse((x_t[0], x_t[idx]), width=w, height=h, angle=ang,
                              facecolor="#5DADE2", alpha=0.18, edgecolor="#1F4E79", lw=0.9)
                ax.add_patch(ell)
            r95 = ELLIPSE_SCALE_2DOF * math.sqrt(max(0.0, float(P_t[0, 0])))
            ax.plot([x_t[0] - r95, x_t[0] + r95], [0.0, 0.0], "-", color="#1F4E79", lw=1.2, alpha=0.6)
    else:
        ax.plot(D, 0.0, "o", color="#1F4E79", ms=6, label="Estimated tag")
        r95 = ELLIPSE_SCALE_2DOF * math.sqrt(max(0.0, float(P[0, 0])))
        ax.plot([D - r95, D + r95], [0.0, 0.0], "-", color="#1F4E79", lw=2.0)
        for idx, yi in [(2, y2), (3, y3)]:
            ax.plot(D, yi, "o", color="#1F4E79", ms=6)
            block = P[np.ix_([0, idx], [0, idx])]
            w, h, ang = covariance_ellipse_params(block)
            ell = Ellipse((D, yi), width=w, height=h, angle=ang,
                          facecolor="#5DADE2", alpha=0.28, edgecolor="#1F4E79", lw=1.2)
            ax.add_patch(ell)

    ax.text(D + 0.015, 0.015, "Tag 1", fontsize=8.5)
    ax.text(D + 0.015, y2 + 0.015, "Tag 2", fontsize=8.5)
    ax.text(D + 0.015, y3 - 0.045, "Tag 3", fontsize=8.5)

    if truth is not None:
        dt, y2t, y3t = truth
        ax.plot([dt, dt, dt], [0.0, y2t, y3t], "x", color="#C0392B", ms=7, mew=1.8, label="Tape reference")

    ax.axvline(D, color="#888888", ls=":", lw=0.9)
    ax.set_xlabel("$x$ (m)")
    ax.set_ylabel("$y$ (m)")
    ax.set_title(title, fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_worked_example(plots_dir: Path):
    readings = [
        (+0.244979, 2, False),
        (-0.185348, 3, False),
        (+0.484478, 2, True),
        (-0.375961, 3, True),
    ]
    x, P, R = init_filter(2.520, 1.260, +0.484478, -0.375961, 0.126, 0.0252, 0.0020)
    for _ in range(100):
        for z, tag, half in readings:
            x, P, _ = kf_step(x, P, R, z, tag, half)
    s = summarize_state(x, P)
    print("Worked example (100 passes):")
    print(f"  D={s['D']:.3f} (sigma={s['sigma_D']:.3f}), s={s['s']:.3f}, "
          f"d12={s['d12']:.3f}+/-{s['sigma_12']:.3f}, d13={s['d13']:.3f}+/-{s['sigma_13']:.3f}, "
          f"d23={s['d23']:.3f}+/-{s['sigma_23']:.3f}")
    plot_tag_ellipses(
        s["D"], s["y2"], s["y3"], P,
        plots_dir / "worked_example_ellipses.pdf",
        "Worked Example: Tag Positions with 95% Ellipses",
        truth=(2.400, +0.600, -0.450),
    )


def analyze_trials(cfg: dict, trials_dir: Path, plots_dir: Path):
    trial_files = sorted(trials_dir.glob("trial_*.json"))
    if not trial_files:
        print("No trial files found in results/trials/.")
        return

    alpha_cal = float(cfg["camera"]["alpha_px"])
    alpha_log = float(cfg["camera"].get("alpha_log_px", alpha_cal))
    n_settled = int(cfg["motion"].get("settled_frames", 15))
    sigma_rel = float(cfg["noise"]["sigma_rel_rad"])
    sigma_r = float(cfg["noise"]["sigma_r_m"])
    sigma_s = float(cfg["noise"]["sigma_s_m"])

    tape_path = trials_dir.parent / "tape_truth.json"
    tape = json.loads(tape_path.read_text()) if tape_path.exists() else None

    results_out = {"trials": [], "summary": {}}
    all_states = []

    for tf in trial_files:
        data = json.loads(tf.read_text())
        sz = data["start_z"][-n_settled:]
        hz = data["halfway_z"][-n_settled:]
        readings = []
        for (s2, s3), (h2, h3) in zip(sz, hz):
            readings.append((rescale_bearing(s2, alpha_log, alpha_cal), 2, False))
            readings.append((rescale_bearing(s3, alpha_log, alpha_cal), 3, False))
            readings.append((rescale_bearing(h2, alpha_log, alpha_cal), 2, True))
            readings.append((rescale_bearing(h3, alpha_log, alpha_cal), 3, True))

        x, P, summary, _ = run_trial(
            data["d_r_m"], data["s_o_m"], readings, sigma_r, sigma_s, sigma_rel
        )
        all_states.append((x, P))
        row = {
            "trial": data["trial"],
            "r_ruler_m": data.get("r_ruler_m"),
            "d_r_m": data["d_r_m"],
            "s_o_m": data["s_o_m"],
            **summary,
        }
        if tape is not None:
            row["e12"] = summary["d12"] - tape["d12"]
            row["e13"] = summary["d13"] - tape["d13"]
            row["e23"] = summary["d23"] - tape["d23"]
        results_out["trials"].append(row)
        print(
            f"T{data['trial']}: D_r={data['d_r_m']:.4f} D={summary['D']:.4f}({summary['delta_D']:+.4f}) "
            f"s_o={data['s_o_m']:.4f} s={summary['s']:.4f}({summary['delta_s']:+.4f}) "
            f"d12={summary['d12']:.3f}+/-{summary['sigma_12']:.3f} "
            f"d13={summary['d13']:.3f}+/-{summary['sigma_13']:.3f} "
            f"d23={summary['d23']:.3f}+/-{summary['sigma_23']:.3f} "
            f"d2={summary['mean_d2']:.2f} rej={summary['rejected_count']}"
        )

    mean_D = float(np.mean([x[0] for x, _ in all_states]))
    mean_y2 = float(np.mean([x[2] for x, _ in all_states]))
    mean_y3 = float(np.mean([x[3] for x, _ in all_states]))
    truth_pts = (results_out["trials"][0]["d_r_m"], tape["d12"], -tape["d13"]) if tape else None
    plot_tag_ellipses(
        mean_D, mean_y2, mean_y3, all_states[-1][1],
        plots_dir / "tag_map_ellipses.pdf",
        "Estimated Tag Positions Across Five Trials (95% Ellipses)",
        truth=truth_pts,
        all_trials=all_states,
    )

    if tape is not None:
        for pair in ("d12", "d13", "d23"):
            errs = [r[pair] - tape[pair] for r in results_out["trials"]]
            stats = {
                "tape_m": tape[pair],
                "mae_m": float(np.mean(np.abs(errs))),
                "signed_mean_m": float(np.mean(errs)),
                "min_err_m": float(min(errs)),
                "max_err_m": float(max(errs)),
            }
            results_out["summary"][pair] = stats
            print(
                f"{pair} (tape={tape[pair]:.3f} m): MAE={stats['mae_m']:.4f} m, "
                f"signed={stats['signed_mean_m']:+.4f} m, "
                f"range=[{stats['min_err_m']:+.4f}, {stats['max_err_m']:+.4f}] m"
            )

    (trials_dir.parent / "analysis.json").write_text(json.dumps(results_out, indent=2))


def main():
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)

    plots_dir = Path("results/plots")
    plots_dir.mkdir(parents=True, exist_ok=True)
    trials_dir = Path("results/trials")

    plot_setup_sketch(plots_dir / "setup_sketch.pdf")
    run_worked_example(plots_dir)
    analyze_trials(cfg, trials_dir, plots_dir)


if __name__ == "__main__":
    main()
