import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml

import analysis
from kf import run_trial, wrap
from robot import Phase5Robot
from run_trials import collect_burst_live, drive_halfway_live, render_hud


def save_config(cfg: dict):
    with open("config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def show_message(bot, lines):
    img = bot.frame()
    if img is not None:
        found = bot.detect_tags(img, return_corners=True)
        render_hud(img, found, lines)
        cv2.waitKey(1)


def prompt_float(msg: str, default=None):
    while True:
        raw = input(msg).strip()
        if raw == "" and default is not None:
            return float(default)
        try:
            return float(raw.rstrip("m").strip())
        except ValueError:
            print("  Enter a number in meters (e.g. 1.60).")


def main():
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)

    Path("results/trials").mkdir(parents=True, exist_ok=True)
    cal_path = Path("results/calibration.json")
    cal_log = json.loads(cal_path.read_text()) if cal_path.exists() else {}

    print("Connecting to RoboMaster EP Core...")
    bot = Phase5Robot(cfg)
    try:
        # 1. Bearing noise calibration (N1-N5)
        print("\n[1/4] Bearing calibration (park at halfway facing Tag 1)")
        show_message(bot, ["1/4 Bearing calibration: park at halfway", "Press ENTER in terminal..."])
        if input("  Press ENTER to collect 220 frames (or 'skip'): ").strip().lower() != "skip":
            sample_img = bot.frame()
            w_actual = float(sample_img.shape[1]) if sample_img is not None else float(cfg["camera"]["width_px"])
            alpha_eff = float(cfg["camera"]["alpha_px"]) * w_actual / float(cfg["camera"]["width_px"])
            frames = collect_burst_live(bot, 220, "BEARING CALIBRATION", 0.0, show=True, timeout_s=90.0)
            z2 = np.array([wrap(b2 - b1) for b1, b2, _ in frames])
            z3 = np.array([wrap(b3 - b1) for b1, _, b3 in frames])
            s2, s3 = float(np.std(z2, ddof=1)), float(np.std(z3, ddof=1))
            floor = math.sqrt(2.0) / alpha_eff
            sigma_rel = max(s2, s3, floor)
            cfg["noise"]["sigma_rel_rad"] = round(sigma_rel, 6)
            save_config(cfg)
            cal_log["bearing"] = {
                "frames": len(frames), "width_px": int(w_actual), "alpha_eff": alpha_eff,
                "std_z2": s2, "std_z3": s3, "floor": floor, "sigma_rel_rad": sigma_rel,
            }
            cal_path.write_text(json.dumps(cal_log, indent=2))
            print(f"  sigma_rel_rad = {sigma_rel:.6f}")

        # 2. Travel noise calibration (N7)
        print("\n[2/4] Travel calibration (3 straight drives)")
        while True:
            ans = input("  Test distance in meters (default 1.05, or 'skip'): ").strip().lower()
            if ans == "skip":
                test_d = None
                break
            if ans == "":
                test_d = 1.05
                break
            try:
                test_d = float(ans.rstrip("m").strip())
                break
            except ValueError:
                print("  Enter a number in meters or 'skip'.")

        if test_d is not None:
            runs = []
            for k in range(1, 4):
                show_message(bot, [f"2/4 Travel calibration {k}/3", "Place at start, press ENTER..."])
                input(f"  Run {k}/3: place at start and press ENTER to drive {test_d:.3f} m...")
                s_o = drive_halfway_live(bot, cfg, test_d, 2.0 * test_d, show=True)
                print(f"    s_o = {s_o:.4f} m")
                s_actual = prompt_float("    Measured actual travel (m): ")
                runs.append({"actual_m": s_actual, "odometry_m": s_o, "diff_m": s_actual - s_o})
            sigma_s = math.sqrt(float(np.mean([r["diff_m"] ** 2 for r in runs])))
            cfg["noise"]["sigma_s_m"] = round(sigma_s, 5)
            save_config(cfg)
            cal_log["travel"] = {"target_m": test_d, "runs": runs, "sigma_s_m": sigma_s}
            cal_path.write_text(json.dumps(cal_log, indent=2))
            print(f"  sigma_s_m = {sigma_s:.5f}")

        # 3. Five trials
        print("\n[3/4] Five experimental trials")
        burst_n = int(cfg["motion"]["burst_frames"])
        delta_x = float(cfg["range"]["delta_x_m"])
        noise = cfg["noise"]
        last_r = None

        for trial in range(1, 6):
            print(f"\nTrial {trial}/5")
            show_message(bot, [f"TRIAL {trial}/5: Place at start", "Enter ruler distance r..."])
            hint = f" [ENTER for {last_r:.4f}]" if last_r is not None else ""
            r_raw = prompt_float(f"  Ruler distance r (m){hint}: ", default=last_r)
            last_r = r_raw
            d_r = r_raw + delta_x

            start_frames = collect_burst_live(bot, burst_n, f"TRIAL {trial}/5 START", d_r, show=True)
            s_o = drive_halfway_live(bot, cfg, 0.5 * d_r, d_r, show=True)
            half_frames = collect_burst_live(bot, burst_n, f"TRIAL {trial}/5 HALFWAY", d_r, show=True)

            start_z = [[wrap(b2 - b1), wrap(b3 - b1)] for b1, b2, b3 in start_frames]
            half_z = [[wrap(b2 - b1), wrap(b3 - b1)] for b1, b2, b3 in half_frames]
            payload = {
                "trial": trial, "r_ruler_m": r_raw, "delta_x_m": delta_x,
                "d_r_m": d_r, "s_o_m": s_o, "start_z": start_z, "halfway_z": half_z,
            }
            Path(f"results/trials/trial_{trial}.json").write_text(json.dumps(payload, indent=2))

            readings = []
            for (s2, s3), (h2, h3) in zip(start_z, half_z):
                readings.extend([(s2, 2, False), (s3, 3, False), (h2, 2, True), (h3, 3, True)])
            _x, _P, s, _ = run_trial(
                d_r, s_o, readings,
                float(noise["sigma_r_m"]), float(noise["sigma_s_m"]), float(noise["sigma_rel_rad"])
            )
            print(f"  D={s['D']:.3f} m, s={s['s']:.3f} m, "
                  f"d12={s['d12']:.3f}, d13={s['d13']:.3f}, d23={s['d23']:.3f}, mean_d2={s['mean_d2']:.2f}")
            show_message(bot, [
                f"TRIAL {trial}/5 DONE | D={s['D']:.3f} m s={s['s']:.3f} m",
                f"d12={s['d12']:.3f} d13={s['d13']:.3f} d23={s['d23']:.3f} m",
            ])
            if trial < 5:
                input("  Reset robot to start and press ENTER...")

        # 4. Tape truth and offline analysis
        print("\n[4/4] Ground-truth pairwise distances")
        truth = {
            "d12": prompt_float("  d12 (Tag 1 to Tag 2, m): "),
            "d13": prompt_float("  d13 (Tag 1 to Tag 3, m): "),
            "d23": prompt_float("  d23 (Tag 2 to Tag 3, m): "),
        }
        Path("results/tape_truth.json").write_text(json.dumps(truth, indent=2))
        analysis.main()

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        cv2.destroyAllWindows()
        bot.close()


if __name__ == "__main__":
    main()
