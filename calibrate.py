import argparse
import math
import time
import numpy as np
import yaml

from kf import wrap
from robot import Phase5Robot


def main():
    parser = argparse.ArgumentParser(description="Phase 5 calibration (bearing & travel) and tag check")
    parser.add_argument("--mode", choices=["check", "bearing", "travel"], required=True)
    parser.add_argument("--frames", type=int, default=220, help="Frames for bearing mode (>=200)")
    parser.add_argument("--distance", type=float, default=0.900, help="Drive distance (m) for travel mode")
    args = parser.parse_args()

    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)

    bot = Phase5Robot(cfg)
    try:
        if args.mode == "check":
            print("Checking AprilTag detections (Ctrl+C to stop)...")
            while True:
                img = bot.frame()
                if img is None:
                    continue
                found = bot.detect_tags(img)
                tag_str = ", ".join(
                    f"ID {tid}: {math.degrees(b):+5.2f} deg ({px:.0f} px)"
                    for tid, (b, px) in sorted(found.items())
                ) or "none"
                print(f"[{img.shape[1]}x{img.shape[0]}] {tag_str}")
                time.sleep(0.3)

        elif args.mode == "bearing":
            sample_img = bot.frame()
            w_actual = float(sample_img.shape[1]) if sample_img is not None else float(cfg["camera"]["width_px"])
            alpha_eff = float(cfg["camera"]["alpha_px"]) * w_actual / float(cfg["camera"]["width_px"])
            frames = bot.collect_marker_burst(args.frames, timeout_s=60.0)
            if len(frames) < 200:
                print(f"Warning: only captured {len(frames)} frames with all 3 tags")
            z2 = np.array([wrap(b2 - b1) for b1, b2, _ in frames])
            z3 = np.array([wrap(b3 - b1) for b1, _, b3 in frames])
            s2, s3 = float(np.std(z2, ddof=1)), float(np.std(z3, ddof=1))
            floor = math.sqrt(2.0) / alpha_eff
            sigma_rel = max(s2, s3, floor)
            print(f"Frames: {len(frames)} ({int(w_actual)} px wide, alpha_eff={alpha_eff:.1f}), std(z2)={s2:.6f}, std(z3)={s3:.6f}, floor={floor:.6f}")
            print(f"Recommended sigma_rel_rad: {sigma_rel:.6f}")

        elif args.mode == "travel":
            s_o = bot.drive_straight(args.distance)
            print(f"Commanded={args.distance:.4f} m, odometry s_o={s_o:.4f} m")
            print("Measure actual ruler/tape travel s_tape; sigma_s = sqrt(mean((s_tape - s_o)^2)) over 3 runs.")
    except KeyboardInterrupt:
        pass
    finally:
        bot.close()


if __name__ == "__main__":
    main()
