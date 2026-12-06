import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from kf import run_trial, wrap
from robot import Phase5Robot, RPM_PER_MPS

WIN_NAME = "Three-Tag Mapping"


def render_hud(img, found, status_lines):
    disp = cv2.resize(img, (960, 540), interpolation=cv2.INTER_LINEAR)
    sx, sy = 960.0 / img.shape[1], 540.0 / img.shape[0]

    for tid, (beta, _px_w, pts) in sorted(found.items()):
        p = np.round(pts * np.array([sx, sy])).astype(int)
        cv2.polylines(disp, [p], True, (0, 255, 0), 2)
        cx, cy = int(p[:, 0].mean()), int(p[:, 1].min()) - 8
        cv2.putText(disp, f"T{tid}: {math.degrees(beta):+.1f} deg",
                    (max(5, cx - 45), max(20, cy)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    banner_h = 26 * len(status_lines) + 14
    overlay = disp.copy()
    cv2.rectangle(overlay, (0, 0), (960, banner_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.70, disp, 0.30, 0, disp)
    for k, line in enumerate(status_lines):
        cv2.putText(disp, line, (12, 24 + 26 * k),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)

    cv2.imshow(WIN_NAME, disp)
    cv2.waitKey(1)


def collect_burst_live(bot, n_frames, title, d_r, show=True, timeout_s=45.0):
    # flush buffered video frames before logging a stationary burst
    t_flush = time.time()
    while time.time() - t_flush < 0.6:
        bot.frame()
        time.sleep(0.02)

    frames, t0, last_img = [], time.time(), None
    while len(frames) < n_frames and (time.time() - t0) < timeout_s:
        img = bot.frame()
        if img is None or img is last_img:
            time.sleep(0.01)
            continue
        last_img = img
        found = bot.detect_tags(img, return_corners=True)
        if all(tid in found for tid in bot.tag_ids):
            b1, b2, b3 = (found[tid][0] for tid in bot.tag_ids)
            frames.append((b1, b2, b3))
        if show:
            render_hud(img, found, [
                f"{title} ({len(frames)}/{n_frames})",
                f"D_r = {d_r:.3f} m | tags: {sorted(found.keys())}",
            ])
    return frames


def drive_halfway_live(bot, cfg, target_m, d_r, show=True):
    mot = cfg["motion"]
    v_max, v_min, lead = float(mot["v_cruise_mps"]), float(mot["v_min_mps"]), float(mot["brake_lead_m"])

    bot.zero_odometry()
    slow_zone = max(0.25, 0.35 * target_m)
    last_draw = 0.0

    while True:
        x, _y, _th = bot.odometry()
        rem = target_m - x
        if rem <= lead:
            break
        if rem < slow_zone:
            frac = max(0.0, min(1.0, rem / slow_zone))
            v = v_min + 0.5 * (v_max - v_min) * (1.0 - math.cos(math.pi * frac))
        else:
            v = v_max
        w = int(round(v * RPM_PER_MPS))
        bot.ep.chassis.drive_wheels(w1=w, w2=w, w3=w, w4=w)

        if show and (time.time() - last_draw) > 0.08:
            img = bot.frame()
            if img is not None:
                found = bot.detect_tags(img, return_corners=True)
                render_hud(img, found, [
                    f"DRIVING: s_o = {x:.3f} / {target_m:.3f} m (v = {v:.2f} m/s)",
                    f"D_r = {d_r:.3f} m",
                ])
            last_draw = time.time()
        time.sleep(0.02)

    bot.stop()
    time.sleep(0.45)
    s_o, _y, _th = bot.odometry()
    return s_o


def main():
    parser = argparse.ArgumentParser(description="Collect one Phase 5 trial")
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--range", type=float, default=None, help="Ruler distance r (m) from front bumper to Tag 1")
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()

    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path("results/trials")
    out_dir.mkdir(parents=True, exist_ok=True)

    burst_n = int(cfg["motion"]["burst_frames"])
    delta_x = float(cfg["range"]["delta_x_m"])
    show = not args.no_display

    r_raw = float(args.range) if args.range is not None else float(input("Ruler distance r (m): "))
    d_r = r_raw + delta_x
    print(f"[Trial {args.trial}] r={r_raw:.4f} m, D_r={d_r:.4f} m")

    bot = Phase5Robot(cfg)
    try:
        start_frames = collect_burst_live(bot, burst_n, f"TRIAL {args.trial} START", d_r, show)
        s_o = drive_halfway_live(bot, cfg, 0.5 * d_r, d_r, show)
        half_frames = collect_burst_live(bot, burst_n, f"TRIAL {args.trial} HALFWAY", d_r, show)

        start_z = [[wrap(b2 - b1), wrap(b3 - b1)] for b1, b2, b3 in start_frames]
        half_z = [[wrap(b2 - b1), wrap(b3 - b1)] for b1, b2, b3 in half_frames]

        payload = {
            "trial": args.trial,
            "r_ruler_m": r_raw,
            "delta_x_m": delta_x,
            "d_r_m": d_r,
            "s_o_m": s_o,
            "start_z": start_z,
            "halfway_z": half_z,
        }
        out_path = out_dir / f"trial_{args.trial}.json"
        out_path.write_text(json.dumps(payload, indent=2))

        readings = []
        for (s2, s3), (h2, h3) in zip(start_z, half_z):
            readings.extend([(s2, 2, False), (s3, 3, False), (h2, 2, True), (h3, 3, True)])

        noise = cfg["noise"]
        _x, _P, s, _ = run_trial(
            d_r, s_o, readings,
            float(noise["sigma_r_m"]), float(noise["sigma_s_m"]), float(noise["sigma_rel_rad"])
        )
        print(f"Saved {out_path} | D={s['D']:.3f} m, s={s['s']:.3f} m, "
              f"d12={s['d12']:.3f}, d13={s['d13']:.3f}, d23={s['d23']:.3f}, mean_d2={s['mean_d2']:.2f}")

        if show:
            img = bot.frame()
            if img is not None:
                found = bot.detect_tags(img, return_corners=True)
                render_hud(img, found, [
                    f"TRIAL {args.trial} DONE | D={s['D']:.3f} m s={s['s']:.3f} m",
                    f"d12={s['d12']:.3f} d13={s['d13']:.3f} d23={s['d23']:.3f} m",
                    "Press any key to close...",
                ])
                cv2.waitKey(0)
    finally:
        if show:
            cv2.destroyAllWindows()
        bot.close()


if __name__ == "__main__":
    main()
