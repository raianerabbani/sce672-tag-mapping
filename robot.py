import math
import time

import cv2
import numpy as np
from robomaster import camera, conn, robot

RPM_PER_MPS = 1000.0 / 3.5  # drive_wheels: 1000 RPM = 3.5 m/s


class Phase5Robot:
    """RoboMaster EP Core wrapper for 720p AprilTag bearings and straight-line wheel odometry."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        cam = cfg["camera"]
        self.alpha = float(cam["alpha_px"])
        self.width = float(cam["width_px"])
        self.tag_ids = [int(t) for t in cfg["tags"]["ids"]]

        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        params.minMarkerPerimeterRate = 0.01
        params.adaptiveThreshWinSizeMin = 3
        params.adaptiveThreshWinSizeMax = 23
        params.adaptiveThreshWinSizeStep = 4
        dict_id = getattr(cv2.aruco, cfg["tags"]["dictionary"])
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(dict_id), params
        )

        self.ep = robot.Robot()
        self.ep.initialize(conn_type=conn.CONNECTION_WIFI_AP)

        self.pos, self.yaw = (0.0, 0.0), None
        self.ep.chassis.sub_attitude(freq=50, callback=self._on_attitude)
        while self.yaw is None:
            time.sleep(0.02)
        self.yaw_sub = self.yaw
        self.ep.chassis.sub_position(cs=0, freq=50, callback=self._on_position)

        self.ep.camera.start_video_stream(display=False, resolution=camera.STREAM_720P)
        time.sleep(1.0)
        self.zero_odometry()

    def _on_attitude(self, a):
        self.yaw = -math.radians(a[0])

    def _on_position(self, p):
        self.pos = (p[0], -p[1])

    def zero_odometry(self):
        self.pos0, self.yaw0 = self.pos, self.yaw

    def odometry(self):
        """Return (x, y, theta) since last zero_odometry()."""
        dx, dy = self.pos[0] - self.pos0[0], self.pos[1] - self.pos0[1]
        a = self.yaw0 - self.yaw_sub
        x = math.cos(a) * dx + math.sin(a) * dy
        y = -math.sin(a) * dx + math.cos(a) * dy
        th = (self.yaw - self.yaw0 + math.pi) % (2.0 * math.pi) - math.pi
        return x, y, th

    def frame(self):
        try:
            return self.ep.camera.read_cv2_image(strategy="newest", timeout=0.4)
        except Exception:
            return None

    def detect_tags(self, img, return_corners: bool = False):
        """Return dict {tag_id: (bearing_rad, width_px)} (or + corners if return_corners=True)."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        scale = 2.0 if img.shape[1] < 1000 else 1.0
        det_img = (
            cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            if scale != 1.0 else gray
        )
        corners, ids, _ = self.detector.detectMarkers(det_img)
        found = {}
        if ids is None:
            return found
        w_img = float(img.shape[1])
        alpha_eff = self.alpha * w_img / self.width
        for c, i in zip(corners, ids.flatten()):
            tid = int(i)
            if tid in self.tag_ids:
                pts = c.reshape(4, 2) / scale
                u = float(np.mean(pts[:, 0]))
                px_w = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
                beta = math.atan2(w_img / 2.0 - u, alpha_eff)
                found[tid] = (beta, px_w, pts) if return_corners else (beta, px_w)
        return found

    def collect_marker_burst(self, n_frames: int, timeout_s: float = 40.0):
        """Collect n_frames where all three tags appear; returns list of (b1, b2, b3) in rad."""
        frames = []
        t0 = time.time()
        last_img = None
        while len(frames) < n_frames and (time.time() - t0) < timeout_s:
            img = self.frame()
            if img is None or img is last_img:
                time.sleep(0.01)
                continue
            last_img = img
            found = self.detect_tags(img)
            if all(tid in found for tid in self.tag_ids):
                b1, b2, b3 = (found[tid][0] for tid in self.tag_ids)
                frames.append((b1, b2, b3))
        return frames

    def drive_straight(self, target_m: float):
        """Drive straight along +x by target_m using wheel odometry; return reported s_o."""
        mot = self.cfg["motion"]
        v_max = float(mot["v_cruise_mps"])
        v_min = float(mot["v_min_mps"])
        lead = float(mot["brake_lead_m"])

        self.zero_odometry()
        slow_zone = max(0.25, 0.35 * target_m)
        while True:
            x, _y, _th = self.odometry()
            rem = target_m - x
            if rem <= lead:
                break
            if rem < slow_zone:
                frac = max(0.0, min(1.0, rem / slow_zone))
                v = v_min + 0.5 * (v_max - v_min) * (1.0 - math.cos(math.pi * frac))
            else:
                v = v_max
            w = int(round(v * RPM_PER_MPS))
            self.ep.chassis.drive_wheels(w1=w, w2=w, w3=w, w4=w)
            time.sleep(0.02)

        self.stop()
        time.sleep(0.4)  # settle after coast
        s_o, _y, _th = self.odometry()
        return s_o

    def stop(self):
        for _ in range(3):
            self.ep.chassis.drive_wheels(w1=0, w2=0, w3=0, w4=0)
            time.sleep(0.01)

    def close(self):
        self.stop()
        self.ep.camera.stop_video_stream()
        self.ep.close()
