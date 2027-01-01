"""follow_me_trial: Spot follows a person it sees with its own body cameras (no tag, no arm).

    python3 scripts/follow_me_trial.py 192.168.80.3
    python3 scripts/follow_me_trial.py 192.168.80.3 --dry-run          # no power-on, commands logged
"""
import argparse
import json
import logging
import sys
import time
from datetime import datetime
from math import atan2, cos, degrees, hypot

import cv2
import numpy as np

LOG = logging.getLogger("follow")


CAMERAS = ("frontleft", "frontright", "left", "right", "back")
JPEG_QUALITY = 85
PERSON_CLASS_ID = 0
TRACKER_CFG = "bytetrack.yaml"

FOLLOW_DISTANCE = 1.5
DISTANCE_DEADBAND = 0.2
MIN_SAFE_DISTANCE = 0.8
OBSTACLE_AVOIDANCE_PADDING = 0.5
MAX_LINEAR_VEL = 0.8
MAX_ANGULAR_VEL = 1.0
KP_LINEAR = 0.6
KP_ANGULAR = 1.2
ANGULAR_DEADBAND = 0.08
BEARING_SMOOTHING_ALPHA = 0.35
MAX_ANGULAR_ACCEL = 2.5

MAX_LINEAR_ACCEL = 0.5
DISTANCE_SMOOTHING_ALPHA = 0.35
MIN_CMD_DURATION = 1.2
MAX_CMD_DURATION = 2.0
TARGET_LOST_FRAMES = 8
FULL_SCAN_INTERVAL_SEC = 1.0
IDLE_REFRESH_SEC = 2.0

DEPTH_PATCH = 5
DEDUP_RADIUS = 0.6
MAX_LOCK_JUMP = 1.0
LOCK_JUMP_BASE = 0.5
AMBIGUITY_MARGIN = 0.4
MAX_INCIDENCE_DEG = 55
REACQUIRE_GRACE_SEC = 2.0
MAX_WALK_SPEED = 1.0


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def decode_color(resp):
    from bosdyn.api import image_pb2
    shot = resp.shot
    buf = np.frombuffer(shot.image.data, dtype=np.uint8)
    if shot.image.format == image_pb2.Image.FORMAT_JPEG:
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    fmt = shot.image.pixel_format
    if fmt == image_pb2.Image.PIXEL_FORMAT_RGB_U8:
        return cv2.cvtColor(buf.reshape(shot.image.rows, shot.image.cols, 3), cv2.COLOR_RGB2BGR)
    if fmt == image_pb2.Image.PIXEL_FORMAT_RGBA_U8:
        return cv2.cvtColor(buf.reshape(shot.image.rows, shot.image.cols, 4), cv2.COLOR_RGBA2BGR)

    return cv2.cvtColor(buf.reshape(shot.image.rows, shot.image.cols), cv2.COLOR_GRAY2BGR)


def decode_depth(resp):
    shot = resp.shot
    return np.frombuffer(shot.image.data, dtype=np.uint16).reshape(shot.image.rows, shot.image.cols)


def upright_angle(resp):
    """CCW degrees that make vision-frame 'up' point up in the image (from the robot's calibration)."""
    from bosdyn.client.frame_helpers import VISION_FRAME_NAME, get_a_tform_b
    shot = resp.shot
    tform = get_a_tform_b(shot.transforms_snapshot, VISION_FRAME_NAME, shot.frame_name_image_sensor)
    if tform is None:
        raise RuntimeError(f"no transform vision -> {shot.frame_name_image_sensor}")
    R = tform.rotation.to_matrix()
    up = np.array([0.0, 0.0, 1.0])
    return degrees(atan2(float(np.dot(up, R[:, 1])), float(np.dot(up, R[:, 0])))) + 90.0


def rotation_matrix(h, w, angle_deg):
    """Affine that rotates an h x w image upright without cropping, and the new canvas size."""
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c), int(h * c + w * s)
    M[0, 2] += nw / 2.0 - cx
    M[1, 2] += nh / 2.0 - cy
    return M, nw, nh


def unrotate_point(M, x, y, raw_w, raw_h):
    Mi = cv2.invertAffineTransform(M)
    rx = clamp(Mi[0, 0] * x + Mi[0, 1] * y + Mi[0, 2], 0, raw_w - 1)
    ry = clamp(Mi[1, 0] * x + Mi[1, 1] * y + Mi[1, 2], 0, raw_h - 1)
    return int(round(rx)), int(round(ry))


def sample_depth_m(depth_raw, depth_scale, cx, cy):
    """Median of the nonzero depth readings in a DEPTH_PATCH window, metres (None if no data)."""
    half = DEPTH_PATCH // 2
    win = depth_raw[max(0, cy - half):cy + half + 1, max(0, cx - half):cx + half + 1]
    valid = win[win > 0]
    return float(np.median(valid)) / depth_scale if valid.size else None


def person_in_frames(resp, cx, cy, depth_m):
    """Raw pixel + depth -> (body_point, vision_point), or None if off-axis or no transform."""
    from bosdyn.client.frame_helpers import BODY_FRAME_NAME, VISION_FRAME_NAME, get_a_tform_b
    intr = resp.source.pinhole.intrinsics
    x = (cx - intr.principal_point.x) * depth_m / intr.focal_length.x
    y = (cy - intr.principal_point.y) * depth_m / intr.focal_length.y
    z = depth_m
    if degrees(atan2(hypot(x, y), z)) > MAX_INCIDENCE_DEG:
        return None
    shot = resp.shot
    body_t = get_a_tform_b(shot.transforms_snapshot, BODY_FRAME_NAME, shot.frame_name_image_sensor)
    vision_t = get_a_tform_b(shot.transforms_snapshot, VISION_FRAME_NAME, shot.frame_name_image_sensor)
    if body_t is None or vision_t is None:
        return None
    return body_t.transform_point(x, y, z), vision_t.transform_point(x, y, z)


def build_requests(names):
    from bosdyn.client.image import build_image_request
    reqs = []
    for n in names:

        reqs.append(build_image_request(f"{n}_fisheye_image", quality_percent=JPEG_QUALITY))
        reqs.append(build_image_request(f"{n}_depth_in_visual_frame"))
    return reqs


def load_model(path):
    from ultralytics import YOLO
    model = YOLO(path)
    model.fuse()
    return model


def track_people(model, frame, conf):
    """[(track_id, x1, y1, x2, y2, conf)] from this camera's persistent tracker."""
    boxes = model.track(frame, persist=True, tracker=TRACKER_CFG, classes=[PERSON_CLASS_ID],
                        conf=conf, verbose=False)[0].boxes
    if boxes is None or boxes.id is None:
        return []
    return [(int(i), int(a), int(b), int(c), int(d), float(s))
            for i, (a, b, c, d), s in zip(boxes.id.cpu().numpy().astype(int), boxes.xyxy.cpu().numpy(),
                                          boxes.conf.cpu().numpy())]


def dedupe_people(raw):
    """Greedy-cluster detections by body-frame proximity so one person seen by two cameras counts"""
    clusters = []
    for det in raw:
        for cl in clusters:
            if hypot(det["x"] - sum(m["x"] for m in cl) / len(cl),
                     det["y"] - sum(m["y"] for m in cl) / len(cl)) < DEDUP_RADIUS:
                cl.append(det)
                break
        else:
            clusters.append([det])
    people = []
    for cl in clusters:
        best = max(cl, key=lambda m: m["conf"])

        def avg(k, cl=cl):
            return sum(m[k] for m in cl) / len(cl)
        x, y = avg("x"), avg("y")
        people.append({"camera": best["camera"], "track_id": best["track_id"], "x": x, "y": y,
                       "vision": (avg("vx"), avg("vy"), avg("vz")),
                       "distance": hypot(x, y), "bearing": atan2(y, x), "members": cl})
    people.sort(key=lambda p: p["bearing"])
    return people


def vision_dist(person, pos):
    return hypot(person["vision"][0] - pos[0], person["vision"][1] - pos[1])


class Follower:
    """Lock bookkeeping + controller."""

    def __init__(self, robot, image_client, cmd, cameras, models, o, jsonl):
        self.robot, self.images, self.cmd = robot, image_client, cmd
        self.cameras, self.models, self.o, self.jsonl = cameras, models, o, jsonl
        self.full_requests = build_requests(cameras)
        self.single_requests = {n: build_requests([n]) for n in cameras}
        self.lock_pos = None
        self.lock_body = None
        self.locked_camera = None
        self.lost_count = 0
        self.people = []
        self.is_idle = True
        self.last_idle_refresh = 0.0
        self.last_full_scan = 0.0
        self.last_loop_dt = MIN_CMD_DURATION
        self.smoothed_bearing = None
        self.smoothed_distance = None
        self.last_vrot = 0.0
        self.last_vx = 0.0
        self.last_seen_pos = None
        self.last_seen_time = 0.0
        self.locked_tracks = set()
        self.force_full = False


    def _params(self):
        from bosdyn.client.robot_command import RobotCommandBuilder
        params = RobotCommandBuilder.mobility_params()
        params.obstacle_params.obstacle_avoidance_padding = OBSTACLE_AVOIDANCE_PADDING
        return params

    def send_velocity(self, vx, vrot, duration):
        if self.o.dry_run:
            LOG.debug("[dry-run] velocity vx=%+.2f vrot=%+.2f for %.2f s", vx, vrot, duration)
            return
        from bosdyn.client.robot_command import RobotCommandBuilder
        c = RobotCommandBuilder.synchro_velocity_command(vx, 0.0, vrot, params=self._params(), frame_name="body")
        self.cmd.robot_command(c, end_time_secs=time.time() + duration)

    def send_stand(self):
        if self.o.dry_run:
            LOG.debug("[dry-run] stand")
            return
        from bosdyn.client.robot_command import RobotCommandBuilder
        self.cmd.robot_command(RobotCommandBuilder.synchro_stand_command(params=self._params()))

    def stop(self):
        if self.o.dry_run:
            LOG.info("[dry-run] stop")
            return
        from bosdyn.client.robot_command import RobotCommandBuilder
        self.cmd.robot_command(RobotCommandBuilder.stop_command())

    def _clear_lock(self):
        self.lock_pos = self.lock_body = self.locked_camera = None
        self.smoothed_bearing = self.smoothed_distance = None
        self.last_vrot = 0.0
        self.locked_tracks = set()

    def _set_lock(self, p, new=False):
        self.lock_pos, self.lock_body, self.locked_camera = p["vision"], (p["x"], p["y"]), p["camera"]
        self.lost_count = 0
        tracks = {(m["camera"], m["track_id"]) for m in p["members"]}
        self.locked_tracks = tracks if new else self.locked_tracks | tracks

    def _same_track(self, p):
        return any((m["camera"], m["track_id"]) in self.locked_tracks for m in p["members"])

    def _match_lock(self, people, now):
        """The locked person among `people`, or (None, why)."""
        same = [q for q in people if self._same_track(q) and vision_dist(q, self.lock_pos) < MAX_LOCK_JUMP]
        if same:
            return min(same, key=lambda q: vision_dist(q, self.lock_pos)), None
        if not people:
            return None, "not_seen"
        ranked = sorted(people, key=lambda q: vision_dist(q, self.lock_pos))
        d0 = vision_dist(ranked[0], self.lock_pos)
        gate = min(MAX_LOCK_JUMP, LOCK_JUMP_BASE + MAX_WALK_SPEED * (now - self.last_seen_time))
        if d0 >= gate:
            return None, "not_seen" if d0 >= MAX_LOCK_JUMP else "jump"
        if len(ranked) > 1 and vision_dist(ranked[1], self.lock_pos) - d0 < AMBIGUITY_MARGIN:
            return None, "ambiguous"
        return ranked[0], None

    def _event(self, event, **fields):
        if self.jsonl:
            rec = {"ts": datetime.now().isoformat(timespec="milliseconds"), "event": event}
            rec.update(fields)
            self.jsonl.write(json.dumps(rec) + "\n")
            self.jsonl.flush()


    def tick(self):
        """Returns False when the operator asked to quit (q in a --show window)."""
        from bosdyn.client.frame_helpers import BODY_FRAME_NAME, VISION_FRAME_NAME, get_a_tform_b
        start = time.time()


        full = (self.lock_pos is None or self.force_full or start - self.last_full_scan > FULL_SCAN_INTERVAL_SEC
                or self.locked_camera not in self.cameras)
        self.force_full = False
        if full:
            active, reqs = self.cameras, self.full_requests
            self.last_full_scan = start
        else:
            active, reqs = [self.locked_camera], self.single_requests[self.locked_camera]

        responses = self.images.get_image(reqs)
        color = {r.source.name[:-len("_fisheye_image")]: r for r in responses
                 if r.source.name.endswith("_fisheye_image")}
        depth = {r.source.name[:-len("_depth_in_visual_frame")]: r for r in responses
                 if r.source.name.endswith("_depth_in_visual_frame")}

        raw, skipped, frames, snapshot = [], 0, {}, None
        for name in active:
            cresp, dresp = color[name], depth[name]
            raw_frame = decode_color(cresp)
            snapshot = cresp.shot.transforms_snapshot
            raw_h, raw_w = raw_frame.shape[:2]
            M, nw, nh = rotation_matrix(raw_h, raw_w, upright_angle(cresp))
            upright = cv2.warpAffine(raw_frame, M, (nw, nh), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            frames[name] = upright
            depth_raw, depth_scale = decode_depth(dresp), dresp.source.depth_scale
            for tid, x1, y1, x2, y2, conf in track_people(self.models[name], upright, self.o.confidence):
                cx, cy = unrotate_point(M, (x1 + x2) // 2, (y1 + y2) // 2, raw_w, raw_h)
                d = sample_depth_m(depth_raw, depth_scale, cx, cy)
                pt = person_in_frames(cresp, cx, cy, d) if d is not None else None
                if pt is None:
                    skipped += 1
                    continue
                (bx, by, _), (vx, vy, vz) = pt
                raw.append({"camera": name, "track_id": tid, "bbox": (x1, y1, x2, y2), "conf": conf,
                            "x": bx, "y": by, "vx": vx, "vy": vy, "vz": vz})

        body_tform_vision = get_a_tform_b(snapshot, BODY_FRAME_NAME, VISION_FRAME_NAME) if snapshot else None
        frame_people = dedupe_people(raw)
        if full:
            self.people = frame_people


        target, miss = None, None
        if self.lock_pos is not None:
            target, miss = self._match_lock(frame_people, start)
            if target is not None:
                self._set_lock(target)
        if target is None and self.lock_pos is not None:

            self.force_full = not full
            self.lost_count += 1
            if self.lost_count > TARGET_LOST_FRAMES:
                LOG.info("lock lost (last seen via %s)", self.locked_camera)
                self._event("lock_lost", last_lock_pos=self.lock_pos, last_camera=self.locked_camera)
                self._clear_lock()
        if target is None and self.lock_pos is None and frame_people:


            candidates = frame_people
            if self.last_seen_pos is not None and start - self.last_seen_time < REACQUIRE_GRACE_SEC:
                radius = MAX_LOCK_JUMP + MAX_WALK_SPEED * (start - self.last_seen_time)
                candidates = [p for p in frame_people if vision_dist(p, self.last_seen_pos) < radius] or frame_people
            target = min(candidates, key=lambda p: p["distance"])
            self._set_lock(target, new=True)
            self.smoothed_bearing = self.smoothed_distance = None
            self.last_vrot = 0.0
            LOG.info("locked track %d via %s at %.2f m", target["track_id"], target["camera"], target["distance"])
            self._event("lock_acquired", track_id=target["track_id"], camera=target["camera"],
                        distance=target["distance"])
        if target is not None:
            self.last_seen_pos, self.last_seen_time = target["vision"], start


        cmd = None
        if self.lock_pos is not None:
            if target is not None:
                distance, bearing = target["distance"], target["bearing"]
            else:

                lock_body = self.lock_body
                if body_tform_vision is not None:
                    px, py, _ = body_tform_vision.transform_point(*self.lock_pos)
                    lock_body = (px, py)
                if lock_body is None:
                    lock_body = (self.o.follow_distance, 0.0)
                self.lock_body = lock_body
                distance, bearing = hypot(*lock_body), atan2(lock_body[1], lock_body[0])

            if self.smoothed_bearing is None:
                self.smoothed_bearing = bearing
            else:
                self.smoothed_bearing += BEARING_SMOOTHING_ALPHA * (bearing - self.smoothed_bearing)
            if self.smoothed_distance is None:
                self.smoothed_distance = distance
            else:
                self.smoothed_distance += DISTANCE_SMOOTHING_ALPHA * (distance - self.smoothed_distance)

            err = self.smoothed_distance - self.o.follow_distance
            vx_target = 0.0 if abs(err) < DISTANCE_DEADBAND else clamp(KP_LINEAR * err, -self.o.max_speed, self.o.max_speed)
            if vx_target > 0.0:
                vx_target *= max(0.0, cos(self.smoothed_bearing))

            dvx = MAX_LINEAR_ACCEL * clamp(self.last_loop_dt, 0.01, 0.3)
            if vx_target * self.last_vx < 0.0:
                vx = 0.0
            elif abs(vx_target) <= abs(self.last_vx):
                vx = vx_target
            else:
                vx = clamp(vx_target, self.last_vx - dvx, self.last_vx + dvx)
            if min(distance, self.smoothed_distance) < MIN_SAFE_DISTANCE:
                vx = min(vx, 0.0)
            self.last_vx = vx
            vrot_target = 0.0 if abs(self.smoothed_bearing) < ANGULAR_DEADBAND else clamp(
                KP_ANGULAR * self.smoothed_bearing, -MAX_ANGULAR_VEL, MAX_ANGULAR_VEL)
            dv = MAX_ANGULAR_ACCEL * max(self.last_loop_dt, 0.01)
            vrot = clamp(vrot_target, self.last_vrot - dv, self.last_vrot + dv)
            self.last_vrot = vrot

            self.send_velocity(vx, vrot, clamp(self.last_loop_dt * 2.0, MIN_CMD_DURATION, MAX_CMD_DURATION))
            self.is_idle = False
            cmd = {"vx": round(vx, 3), "vrot": round(vrot, 3), "dist_smoothed": round(self.smoothed_distance, 3)}
            LOG.debug("people %d  dist %.2f (smoothed %.2f)  bearing %+.2f (smoothed %+.2f)  cmd vx %+.2f vrot %+.2f%s",
                      len(self.people), distance, self.smoothed_distance, bearing, self.smoothed_bearing, vx, vrot,
                      "" if target else f"  [miss {self.lost_count}/{TARGET_LOST_FRAMES}]")
        else:
            now = time.time()
            if not self.is_idle or now - self.last_idle_refresh > IDLE_REFRESH_SEC:
                if not self.is_idle:
                    LOG.info("nobody locked: standing still, searching")
                self.send_stand()
                self.is_idle, self.last_idle_refresh = True, now
                self.last_vx = 0.0

        self._event("tick", people=len(self.people), lock_pos=self.lock_pos, lost_count=self.lost_count,
                    full=full, miss=miss, cmd=cmd, loop_dt=round(self.last_loop_dt, 3),
                    target=({"track_id": target["track_id"], "camera": target["camera"],
                             "distance": round(target["distance"], 3), "bearing": round(target["bearing"], 3)}
                            if target else None),
                    raw_skipped=skipped,
                    detections=[{"camera": d["camera"], "track_id": d["track_id"], "conf": round(d["conf"], 3),
                                 "distance": round(hypot(d["x"], d["y"]), 3)} for d in raw])

        if self.o.show:
            members = target["members"] if target else []
            for d in raw:
                x1, y1, x2, y2 = d["bbox"]
                col = (0, 255, 0) if any(m is d for m in members) else (128, 128, 128)
                f = frames[d["camera"]]
                cv2.rectangle(f, (x1, y1), (x2, y2), col, 2)
                cv2.putText(f, f'id{d["track_id"]} {hypot(d["x"], d["y"]):.1f}m', (x1, max(0, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
            for name, f in frames.items():
                cv2.imshow(name, f)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                return False

        self.last_loop_dt = time.time() - start
        return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("hostname", help="robot IP, usually 192.168.80.3")
    p.add_argument("--follow-distance", type=float, default=FOLLOW_DISTANCE,
                   help=f"metres to keep from the person (default {FOLLOW_DISTANCE}, min {MIN_SAFE_DISTANCE})")
    p.add_argument("--max-speed", type=float, default=MAX_LINEAR_VEL,
                   help=f"forward/back speed limit, m/s (default {MAX_LINEAR_VEL})")
    p.add_argument("--confidence", type=float, default=0.5, help="YOLO person threshold (default 0.5)")
    p.add_argument("--model", default="yolo11n.pt", help="YOLO weights (downloaded to the cwd if missing)")
    p.add_argument("--hz", type=float, default=10.0, help="loop rate cap (default 10)")
    p.add_argument("--show", action="store_true", help="camera preview windows; q quits")
    p.add_argument("--log", default=None, help="write a JSON-lines tick/lock log to this file")
    p.add_argument("--dry-run", action="store_true", help="no power-on/stand; perception runs, commands are logged")
    p.add_argument("-v", "--verbose", action="store_true", help="log every tick's distance/bearing/command")
    o = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if o.verbose else logging.INFO,
                        format="%(asctime)s %(name)-8s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("bosdyn", "urllib3", "ultralytics"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if o.follow_distance < MIN_SAFE_DISTANCE + DISTANCE_DEADBAND:
        p.error(f"--follow-distance must be >= {MIN_SAFE_DISTANCE + DISTANCE_DEADBAND:.1f} m")
    o.max_speed = clamp(o.max_speed, 0.0, MAX_LINEAR_VEL)

    try:
        import ultralytics  # noqa: F401
        import lap  # noqa: F401
    except ImportError as e:
        sys.exit(f"{e}. Install the detector: pip install 'ultralytics>=8.3' 'lap>=0.5.12'")

    import bosdyn.client.util
    from bosdyn.client import create_standard_sdk
    from bosdyn.client.image import ImageClient
    from bosdyn.client.lease import LeaseClient, LeaseKeepAlive
    from bosdyn.client.robot_command import RobotCommandBuilder, RobotCommandClient, blocking_sit, blocking_stand

    LOG.info("loading %s (one tracker per camera)", o.model)
    models = {n: load_model(o.model) for n in CAMERAS}

    sdk = create_standard_sdk("FollowMeTrial")
    robot = sdk.create_robot(o.hostname)
    bosdyn.client.util.authenticate(robot)
    robot.start_time_sync(); robot.time_sync.wait_for_sync()
    assert not robot.is_estopped(), "Robot is estopped. Run estop_nogui.py first."

    cmd = robot.ensure_client(RobotCommandClient.default_service_name)
    lease = robot.ensure_client(LeaseClient.default_service_name)
    images = robot.ensure_client(ImageClient.default_service_name)

    available = {s.name for s in images.list_image_sources()}
    cameras = [n for n in CAMERAS if f"{n}_fisheye_image" in available and f"{n}_depth_in_visual_frame" in available]
    if not cameras:
        sys.exit("none of the body cameras (with depth) exist on this robot")
    LOG.info("cameras: %s; follow %.1f m, max %.1f m/s%s", ", ".join(cameras), o.follow_distance, o.max_speed,
             "  [DRY RUN]" if o.dry_run else "")

    jsonl = open(o.log, "a") if o.log else None
    follower = Follower(robot, images, cmd, cameras, models, o, jsonl)
    follower._event("session_start", follow_distance=o.follow_distance, max_speed=o.max_speed,
                    confidence=o.confidence, dry_run=o.dry_run)

    with LeaseKeepAlive(lease, must_acquire=True, return_at_exit=True):
        try:
            if not o.dry_run:
                LOG.info("powering on"); robot.power_on(timeout_sec=20)
                LOG.info("standing up"); blocking_stand(cmd, timeout_sec=10)
            follower.send_stand()
            time.sleep(1.0)
            LOG.info("following whoever is nearest. Ctrl-C to stop.")
            period = 1.0 / o.hz
            while True:
                t0 = time.time()
                if not follower.tick():
                    break
                time.sleep(max(0.0, period - (time.time() - t0)))
        except KeyboardInterrupt:
            print()
        except Exception:  # noqa: BLE001
            LOG.exception("follow loop failed")
        finally:

            steps = [follower.stop]
            if not o.dry_run:
                steps += [lambda: cmd.robot_command(RobotCommandBuilder.synchro_stand_command()),
                          lambda: blocking_sit(cmd, timeout_sec=10),
                          lambda: robot.power_off(cut_immediately=False, timeout_sec=20)]
            for step in steps:
                try:
                    step(); time.sleep(0.5)
                except Exception as e:  # noqa: BLE001
                    LOG.warning("shutdown step refused: %s", e)
            follower._event("session_end")
            if jsonl:
                jsonl.close()
            if o.show:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
