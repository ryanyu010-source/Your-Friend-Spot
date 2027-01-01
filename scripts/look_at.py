"""look_at: Spot locks onto the first person it sees, looks at their face, follows them at 2 m, and
reacts to their gestures. Needs estop running; Ctrl-C = stand, sit, power off.

    python3 scripts/look_at.py 192.168.80.3 --show
    python3 scripts/look_at.py 192.168.80.3 --dry-run --show          # no power-on, commands logged
    python3 scripts/look_at.py 192.168.80.3 --log look.jsonl
"""
import argparse
import json
import logging
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from math import atan2, cos, hypot, pi, sin

import cv2
import numpy as np

from follow_me_trial import (CAMERAS, PERSON_CLASS_ID, TRACKER_CFG, build_requests, clamp, decode_color,
                             decode_depth, dedupe_people, load_model, person_in_frames, rotation_matrix,
                             sample_depth_m, unrotate_point, upright_angle)

from body_moves import BodyMoves

LOG = logging.getLogger("look")


FRONT_CAMERAS = ("frontleft", "frontright")
FULL_SCAN_INTERVAL_SEC = 1.0
LOCKED_LOST_SCAN_SEC = 0.5
SIDE_CAMERA_BEARING = 0.35
BACK_CAMERA_BEARING = 1.9
KP_CONF = 0.5
HEAD_KPTS = (0, 1, 2, 3, 4)
SHOULDER_KPTS = (5, 6)
HIP_KPTS = (11, 12)
AIM_FRACTION = 1.0 / 3.0
CLIPPED_AIM_FRACTION = 0.05
CHEST_TO_HEAD_M = 0.35
CLIP_EDGE_PX = 6
DEPTH_JUMP_M = 0.5


MATCH_RADIUS = 0.8
NEW_PERSON_HITS = 3
SOLID_HITS = 2
SOLID_CONF = 0.6
SOLID_KPTS = 6
REACQUIRE_AFTER_SEC = 0.75
REACQUIRE_RADIUS_M = 1.5
LOCK_SWITCH_SEC = 3.0
TARGET_STALE_SEC = 2.0
FORGET_SEC = 5.0
LOCK_RELEASE_SEC = 10.0
IDLE_AFTER_SEC = 3.0


BODY_YAW_MAX = 0.45
FEET_TURN_FRACTION = 2.0 / 3.0
FEET_TURN_AT = BODY_YAW_MAX * FEET_TURN_FRACTION
BODY_PITCH_UP_LIMIT = 0.50
BODY_PITCH_DOWN_LIMIT = 0.30
TURN_DONE_RAD = 0.10
TURN_CMD_SEC = 1.5
TURN_RESEND_SEC = 0.2
MAX_BODY_RATE = 1.0
AIM_SMOOTHING_ALPHA = 0.7
NOSE_OFFSET_M = 0.55
MIN_PITCH_RANGE_M = 0.3


HEAD_STAND_M = 1.45
HEAD_LOW_M = 0.85
FOLD_STAND_M = 0.55
FOLD_FULL_M = 0.15
BEND_PITCH = 0.0
BEND_BODY_DROP_M = 0.20
MAX_HEIGHT_RATE = 0.20
BEND_FOLLOW_RATE = 3.0
BEND_RECOVER_RATE = 1.5
UNTRUSTED_AFTER_SEC = 0.4

STALLED_AFTER_SEC = 1.5
NOMINAL_BODY_HEIGHT_M = 0.52


BREATH_AMPLITUDE_M = 0.015
BREATH_PERIOD_SEC = 4.0
BREATH_FADE_SEC = 1.0
HEIGHT_LIMIT_M = 0.22
TRAJ_HORIZON_SEC = 1.0
TRAJ_STEP_SEC = 0.1


TILT_ROLL = 0.15
TILT_AFTER_SEC = 1.5
TILT_HOLD_SEC = 2.5
TILT_REST_SEC = 3.0
TILT_RATE = 0.4
STILL_RADIUS_M = 0.15


FOLLOW_DISTANCE_M = 2.0
FOLLOW_START_EXTRA_M = 0.3
FOLLOW_ARRIVE_EXTRA_M = 0.1
FOLLOW_LOST_SEC = 1.0
FOLLOW_MAX_SPEED = 0.6
FOLLOW_MAX_SIDE_SPEED = 0.3
FOLLOW_MAX_TURN = 1.0
FOLLOW_CMD_SEC = 1.0
FOLLOW_RESEND_SEC = 0.2


SHOULDER_ELBOW_WRIST = {"left": (5, 7, 9), "right": (6, 8, 10)}
WAVE_WINDOW_SEC = 2.5
WAVE_MIN_SAMPLES = 5
WAVE_ABOVE_SW = 0.1
WAVE_RAISED_SHARE = 0.8
WAVE_MIN_SWING = 0.5
WAVE_SIDEWAYS_RATIO = 1.2
WAVE_COOLDOWN_SEC = 8.0
WAVE_MIN_STEP = 0.25
WAVE_MIN_REVERSALS = 2
WAVE_ROUTINE = "wave_back"

WAVE_EASE_RATE = 0.5
WAVE_EASE_HEIGHT_RATE = 0.10
WAVE_EASE_DONE = 0.01
WAVE_EASE_MAX_SEC = 3.0


POINT_STRAIGHT_DEG = 150.0
POINT_MIN_REACH = 0.8
POINT_MAX_DOWN = 0.707
POINT_HOLD_SEC = 0.75
POINT_MIN_SAMPLES = 3
POINT_STILL_M = 0.15
POINT_WRIST_DEPTH_JUMP_M = 0.9
POINT_REACH_M = 3.0
POINT_FLOOR_DOWN = 0.15
POINT_FLOOR_RANGE = (0.5, 6.0)
POINT_LOOK_SEC = 3.0
POINT_NOT_AT_SPOT = 0.7
POINT_REACH_LEVEL = -0.35


GOTO_HOLD_SEC = 2.0
POINT_REAIM_RAD = 0.35
GOTO_MAX_M = 4.0
GOTO_STOP_SHORT_M = 0.3
GOTO_MIN_TRAVEL_M = 0.2
GOTO_CLEAR_OF_PERSON_M = 1.0
GOTO_TIMEOUT_SEC = 12.0
FETCH_SNIFF_SEC = 3.0
FETCH_SNIFF_PITCH = 0.25
FETCH_SNIFF_YAW = 0.2
FETCH_SNIFF_PERIOD = 1.5
FETCH_RETURN_M = 1.5
FETCH_RETURN_TIMEOUT_SEC = 12.0


MIRROR_HEAD_GAIN = 0.8
MIRROR_LEAN_GAIN = 0.8
MIRROR_MIN_RAD = 0.12
MIRROR_MAX_ROLL = 0.25
MIRROR_HOLD_SEC = 1.0

STAND_HIP_M = 0.70
KNEEL_KNEE_M = 0.25
KNEEL_HIP_M = 0.35
FLOOR_SIT_HIP_M = 0.30
CHAIR_THIGH_M = 0.20
STAND_HEAD_M = 1.40
LOW_HEAD_M = 1.25
POSTURE_HOLD_SEC = 1.5
POSTURE_AGREE = 0.75
SEATED = ("sitting", "sitting_floor")
SIT_MIRROR = True

SIT_POSE_PITCH = 0.35
SIT_POSE_DROP_M = 0.15
SIT_POSE_EASE_SEC = 2.0
SIT_POSE_RATE = 0.4
SIT_POSE_HEIGHT_RATE = 0.10
POSTURE_MIN_DIST_M = 1.0

POSTURE_MIN_SAMPLES = 3


SPIN_WINDOW_SEC = 4.0
SPIN_FACE_OFFSET = 0.08
SPIN_STILL_M = 0.6
SPIN_TURN_RAD = 2 * pi - 0.1
SPIN_LEAD_RAD = 1.0
SPIN_TIMEOUT_SEC = 10.0
SPIN_DRY_RUN_SEC = 3.0


CROSS_WRIST_ELBOW_SW = 0.7
CROSS_ABOVE_HIP_SW = 0.3
CROSS_PAST_SW = 0.3

CROSS_HOLD_SEC = 1.0
CROSS_MIN_SAMPLES = 3


FEET_STILL_M = 0.4
STANDING_LEGS = 1.3


WIDE_SPREAD = 1.3
WIDE_HOLD_SEC = 1.0
WIDE_MIN_SAMPLES = 3

STOMP_WINDOW_SEC = 4.0
STOMP_LIFT = 0.20
STOMP_DOWN = 0.08
STOMP_COUNT = 2
STOMP_OTHER_MAX = 0.12
STOMP_MIN_SAMPLES = 6


BOW_WINDOW_SEC = 3.5
BOW_DOWN = 0.70
BOW_UP = 0.90
BOW_MAX_DOWN_SEC = 2.0
BOW_MIN_SAMPLES = 4
BOW_STILL_M = 0.6
BOW_STRAIGHT_LEGS = 0.8


POINT_SIT_RADIUS_M = 0.8
POINT_SIT_HOLD_SEC = 4.0
POINT_SIT_STAND_SEC = 2.5


COME_CLOSE_M = 0.8
COME_CLOSE_CONFIRM_N = 2
RETREAT_STEP_M = 0.4
RETREAT_TIMEOUT_SEC = 6.0
RETREAT_SPEED = 0.5
RETREAT_TURN = 1.0
RETREAT_ARRIVED_M = 0.1
RETREAT_MAX = 2
COME_CLOSE_REARM_M = 1.5
RETREAT_COOLDOWN_SEC = 2.0
RETREAT_EASE_RATE = 1.5
RETREAT_EASE_HEIGHT_RATE = 0.3
WALK_ARRIVED_M = 0.1
REACTIONS = {"wave": "wave_back", "fetch_return": "fetch_done",

             "retreat": "head_shake", "crossed": "sulk",
             "stomp": "perk", "wide": "play_bow", "bow": "bow_back"}
OWN_MOVES = {"head_shake", "sulk", "perk", "play_bow", "bow_back"}


def cameras_for_bearing(bearing):
    """Extra cameras worth reading for a person at `bearing` (rad, body frame, + = left): the side"""
    cams = set()
    if bearing > SIDE_CAMERA_BEARING:
        cams.add("left")
    if bearing < -SIDE_CAMERA_BEARING:
        cams.add("right")
    if abs(bearing) > BACK_CAMERA_BEARING:
        cams.add("back")
    return cams


def choose_cameras(cameras, focus, now, last_full_scan):
    """(cameras to read, full scan?)."""
    locked, in_view, extra = focus
    if locked and not in_view:
        full = True
    elif not locked:
        full = now - last_full_scan > FULL_SCAN_INTERVAL_SEC
    else:
        full = False
    if full:
        return list(cameras), True
    return [n for n in cameras if n in FRONT_CAMERAS or n in extra], False


def wrap(a):
    return (a + pi) % (2 * pi) - pi


def toward(current, target, max_step):
    return current + clamp(target - current, -max_step, max_step)


def pick_device(arg):
    if arg != "auto":
        return arg
    try:
        import torch
        return "mps" if torch.backends.mps.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


def top_clipped(M, x1, y1, x2, raw_w, raw_h):
    """True when the middle of the box's top edge sits on the image border: the person continues"""
    if y1 <= CLIP_EDGE_PX:
        return True
    Mi = cv2.invertAffineTransform(M)
    x = (x1 + x2) / 2.0
    rx, ry = Mi[0, 0] * x + Mi[0, 1] * y1 + Mi[0, 2], Mi[1, 0] * x + Mi[1, 1] * y1 + Mi[1, 2]
    e = CLIP_EDGE_PX
    return bool(rx < e or ry < e or rx > raw_w - 1 - e or ry > raw_h - 1 - e)


def choose_aim(kxy, kconf, box, clipped):
    """Image points (upright pixels) for one person: where to look, and the head/hips/torso points"""
    x1, y1, x2, y2 = box

    def mean(idx):
        pts = [kxy[i] for i in idx if kconf[i] >= KP_CONF]
        return (float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts]))) if pts else None

    head = None if clipped else mean(HEAD_KPTS)
    shoulders, hips = mean(SHOULDER_KPTS), mean(HIP_KPTS)
    torso = shoulders or ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    visible = [kxy[i] for i in range(len(kconf)) if kconf[i] >= KP_CONF]
    if head is not None:
        aim, kind = head, "head"
    elif visible:
        top = min(visible, key=lambda p: p[1])
        aim, kind = (float(top[0]), float(top[1])), "top"
    else:
        frac = CLIPPED_AIM_FRACTION if clipped else AIM_FRACTION
        aim, kind = ((x1 + x2) / 2.0, y1 + frac * (y2 - y1)), ("top" if clipped else "chest")
    return {"aim": aim, "kind": kind, "head": head, "hips": hips, "torso": torso}


def arm_features(kxy, kconf, box):
    """{side: (raised, rel_x, rel_y, forearm_up)} for each arm with a visible shoulder and wrist, in"""
    x1, _, x2, _ = box
    ok = [kconf[i] >= KP_CONF for i in range(len(kconf))]
    if not (ok[5] or ok[6]):
        return {}
    shoulders = [kxy[i] for i in (5, 6) if ok[i]]
    mid_x = float(np.mean([p[0] for p in shoulders]))
    width = abs(float(kxy[5][0] - kxy[6][0])) if ok[5] and ok[6] else 0.0
    width = max(width, 0.3 * (x2 - x1), 1.0)
    out = {}
    for side, (sh, el, wr) in SHOULDER_ELBOW_WRIST.items():
        if ok[sh] and ok[wr]:
            rel_y = float((kxy[sh][1] - kxy[wr][1]) / width)
            out[side] = (bool(rel_y >= WAVE_ABOVE_SW), float((kxy[wr][0] - mid_x) / width), rel_y,
                         bool(ok[el] and kxy[wr][1] < kxy[el][1]))
    return out


def reversals(xs, min_step=WAVE_MIN_STEP):
    """How many times a sequence changes direction, ignoring moves smaller than min_step."""
    dirs = [b > a for a, b in zip(xs, xs[1:]) if abs(b - a) >= min_step]
    return sum(1 for p, q in zip(dirs, dirs[1:]) if p != q)


def detect_wave(history, now):
    """The side ('left'/'right') of an arm that waved, else None."""
    for side in ("left", "right"):
        seen = [arms[side] for t, arms in history if now - t <= WAVE_WINDOW_SEC and side in arms]
        if len(seen) < WAVE_MIN_SAMPLES:
            continue
        up = [bool(a[2] >= WAVE_ABOVE_SW and len(a) > 3 and a[3]) for a in seen]

        if not up[-1] or sum(up) < WAVE_RAISED_SHARE * len(seen):
            continue
        raised = [a for a, u in zip(seen, up) if u]
        xs, ys = [a[1] for a in raised], [a[2] for a in raised]
        sideways, updown = max(xs) - min(xs), max(ys) - min(ys)
        if (sideways >= WAVE_MIN_SWING and sideways >= WAVE_SIDEWAYS_RATIO * updown
                and reversals(xs) >= WAVE_MIN_REVERSALS):
            return side
    return None


def pointing_arms(kxy, kconf, box):
    """{side: (shoulder_px, wrist_px)} for each arm held out like a point: shoulder, elbow and wrist"""
    x1, _, x2, _ = box
    ok = [kconf[i] >= KP_CONF for i in range(len(kconf))]
    width = abs(float(kxy[5][0] - kxy[6][0])) if ok[5] and ok[6] else 0.0
    width = max(width, 0.3 * (x2 - x1), 1.0)
    out = {}
    for side, (sh, el, wr) in SHOULDER_ELBOW_WRIST.items():
        if not (ok[sh] and ok[el] and ok[wr]):
            continue
        S, E, W = (np.asarray(kxy[i], dtype=float) for i in (sh, el, wr))
        u, v, arm = S - E, W - E, W - S
        nu, nv, reach = np.linalg.norm(u), np.linalg.norm(v), np.linalg.norm(arm)
        if min(nu, nv, reach) < 1e-6:
            continue
        elbow_deg = np.degrees(np.arccos(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0)))
        if elbow_deg >= POINT_STRAIGHT_DEG and reach >= POINT_MIN_REACH * width and arm[1] / reach <= POINT_MAX_DOWN:
            out[side] = ((float(S[0]), float(S[1])), (float(W[0]), float(W[1])))
    return out


def detect_point(history, now):
    """(side, shoulder_xyz, unit_direction) of an arm held pointing for POINT_HOLD_SEC, else None."""
    for side in ("left", "right"):
        arms = [a[side] for t, a in history if now - t <= POINT_HOLD_SEC and side in a]
        if len(arms) < POINT_MIN_SAMPLES:
            continue
        wrists = np.array([w for _, w in arms])
        if np.max(wrists.max(axis=0) - wrists.min(axis=0)) > POINT_STILL_M:
            continue
        sh = np.mean([s for s, _ in arms], axis=0)
        d = wrists.mean(axis=0) - sh
        n = np.linalg.norm(d)
        if n < 0.2:
            continue
        return side, tuple(float(v) for v in sh), tuple(float(v) for v in d / n)
    return None


def toward_robot(shoulder, wrist, robot_xy):
    """How much nearer Spot the wrist is than the shoulder, flat on the ground (m)."""
    ux, uy = robot_xy[0] - shoulder[0], robot_xy[1] - shoulder[1]
    n = hypot(ux, uy)
    if n < 1e-6:
        return 0.0
    return ((wrist[0] - shoulder[0]) * ux + (wrist[1] - shoulder[1]) * uy) / n


def face_orientation(kxy, kconf, box):
    """{'face': bool, 'off': float|None}: whether nose or eyes are visible, and how far their middle is"""
    x1, _, x2, _ = box
    ok = [kconf[i] >= KP_CONF for i in range(len(kconf))]
    face = [kxy[i][0] for i in (0, 1, 2) if ok[i]]
    if not face:
        return {"face": False, "off": None}
    sh = [kxy[i][0] for i in (5, 6) if ok[i]]
    mid = float(np.mean(sh)) if sh else (x1 + x2) / 2.0
    return {"face": True, "off": float((np.mean(face) - mid) / max(x2 - x1, 1.0))}


def detect_spin(history, now):
    """+1 (they turned to their left: counter-clockwise from above) or -1 for a full turn in place,"""
    h = [e for e in history if now - e[0] <= SPIN_WINDOW_SEC]
    if not h:
        return None
    x0, y0 = h[0][3]
    if any(hypot(x - x0, y - y0) > SPIN_STILL_M for _, _, _, (x, y) in h):
        return None
    before, back = None, False
    for _, face, off, _ in h:
        if not face:
            back = back or before is not None
            continue
        if back:
            if (abs(off) >= SPIN_FACE_OFFSET and abs(before) >= SPIN_FACE_OFFSET
                    and (off > 0) != (before > 0)):
                return 1 if before > 0 else -1
            back = False
        before = off
    return None


def arms_crossed(kxy, kconf, box):
    """Arms folded across the chest, facing the camera: each wrist near the opposite elbow and over"""
    x1, _, x2, _ = box
    ok = [kconf[i] >= KP_CONF for i in range(len(kconf))]
    if not all(ok[i] for i in (5, 6, 7, 8, 9, 10)) or kxy[5][0] <= kxy[6][0]:
        return False
    w = max(abs(float(kxy[5][0] - kxy[6][0])), 0.3 * (x2 - x1), 1.0)
    mid = (kxy[5][0] + kxy[6][0]) / 2.0
    near = (hypot(kxy[9][0] - kxy[8][0], kxy[9][1] - kxy[8][1]) <= CROSS_WRIST_ELBOW_SW * w and
            hypot(kxy[10][0] - kxy[7][0], kxy[10][1] - kxy[7][1]) <= CROSS_WRIST_ELBOW_SW * w)
    over = kxy[9][0] < mid + 0.1 * w and kxy[10][0] > mid - 0.1 * w
    past = kxy[10][0] - kxy[9][0] >= CROSS_PAST_SW * w
    sh_y = (kxy[5][1] + kxy[6][1]) / 2.0
    below_sh = kxy[9][1] > sh_y and kxy[10][1] > sh_y
    if ok[11] and ok[12]:
        hip_y = (kxy[11][1] + kxy[12][1]) / 2.0
        chest = max(kxy[9][1], kxy[10][1]) < hip_y - CROSS_ABOVE_HIP_SW * w
    else:
        chest = True
    return bool(near and over and past and below_sh and chest)


def feet_features(kxy, kconf, box):
    """{'left': y, 'right': y, 'spread': s} from the ankles, in torso lengths (shoulders' to hips'"""
    _, y1, _, y2 = box
    ok = [kconf[i] >= KP_CONF for i in range(len(kconf))]
    sh = [kxy[i][1] for i in (5, 6) if ok[i]]
    hips = [kxy[i] for i in (11, 12) if ok[i]]
    if not sh or not hips:
        return {}
    hip_y = float(np.mean([h[1] for h in hips]))
    torso = hip_y - float(np.mean(sh))
    if torso < 0.15 * (y2 - y1):
        return {}
    if not ok[15] and not ok[16]:
        return {}
    out = {side: (float((kxy[i][1] - hip_y) / torso) if ok[i] else None) for side, i in (("left", 15), ("right", 16))}
    out["spread"] = float(abs(kxy[15][0] - kxy[16][0]) / torso) if ok[15] and ok[16] else None
    return out


def _standing(f):
    """The lower visible ankle far enough below the hips for straight legs (STANDING_LEGS)."""
    ys = [f.get(k) for k in ("left", "right") if f.get(k) is not None]
    return bool(ys) and max(ys) >= STANDING_LEGS


def _still(history, now, window, radius):
    pos = [p for t, _, p in history if now - t <= window]
    return bool(pos) and all(hypot(x - pos[0][0], y - pos[0][1]) <= radius for x, y in pos)


def detect_wide(history, now):
    """Feet planted well apart (WIDE_SPREAD) in every result of the last WIDE_HOLD_SEC, standing still."""
    recent = [f for t, f, _ in history if now - t <= WIDE_HOLD_SEC]
    spreads = [f.get("spread") for f in recent]
    return (len(spreads) >= WIDE_MIN_SAMPLES and all(v is not None and v >= WIDE_SPREAD for v in spreads)
            and all(_standing(f) for f in recent) and _still(history, now, WIDE_HOLD_SEC, FEET_STILL_M))


def _lifts(ys):
    """How many times an ankle went up STOMP_LIFT from its planted place (its lowest point, the"""
    base, n, down = max(ys), 0, True
    for y in ys:
        lift = base - y
        if down and lift >= STOMP_LIFT:
            n, down = n + 1, False
        elif lift <= STOMP_DOWN:
            down = True
    return n


def detect_stomp(history, now):
    """The side ('left'/'right') of a foot stomped STOMP_COUNT times within STOMP_WINDOW_SEC while the"""
    h = [e for e in history if now - e[0] <= STOMP_WINDOW_SEC]
    if not _still(h, now, STOMP_WINDOW_SEC, FEET_STILL_M):
        return None
    if not all(_standing(f) for _, f, _ in h if f):
        return None
    for side, other in (("left", "right"), ("right", "left")):
        ys = [f[side] for _, f, _ in h if f.get(side) is not None]
        if len(ys) < STOMP_MIN_SAMPLES or _lifts(ys) < STOMP_COUNT:
            continue
        os_ = [f[other] for _, f, _ in h if f.get(other) is not None]
        if os_ and max(os_) - min(os_) > STOMP_OTHER_MAX:
            continue
        return side
    return None


def bow_features(kxy, kconf, box):
    """{'torso': torso height / shoulder width, 'legs': thigh height / shoulder width or None} while"""
    ok = [kconf[i] >= KP_CONF for i in range(len(kconf))]
    if not all(ok[i] for i in (5, 6, 11, 12)) or kxy[5][0] <= kxy[6][0]:
        return {}
    width = float(kxy[5][0] - kxy[6][0])
    if width < 0.15 * max(box[2] - box[0], 1.0):
        return {}
    hip_y = (kxy[11][1] + kxy[12][1]) / 2.0
    torso = hip_y - (kxy[5][1] + kxy[6][1]) / 2.0
    knees = [kxy[i][1] for i in (13, 14) if ok[i]]
    legs = float(max(float(np.mean(knees)) - hip_y, 0.0) / width) if knees else None
    return {"torso": float(max(torso, 0.0) / width), "legs": legs}


def detect_bow(history, now):
    """True for a bow within BOW_WINDOW_SEC: upright, the torso down to BOW_DOWN of its upright"""
    h = [e for e in history if now - e[0] <= BOW_WINDOW_SEC]
    if len(h) < BOW_MIN_SAMPLES:
        return False
    x0, y0 = h[0][2]
    if any(hypot(x - x0, y - y0) > BOW_STILL_M for _, _, (x, y), _ in h):
        return False
    upright = max(r for _, r, _, _ in h)
    stage, down_at, last_down = "start", None, None
    for t, r, _, legs in h:
        if legs is not None and legs < BOW_STRAIGHT_LEGS:
            stage = "start"
            continue
        if stage == "start" and r >= BOW_UP * upright:
            stage = "up"
        elif stage == "up" and r <= BOW_DOWN * upright:
            stage, down_at, last_down = "down", t, t
        elif stage == "down" and r < BOW_UP * upright:
            last_down = t
        elif stage == "down":
            if last_down - down_at <= BOW_MAX_DOWN_SEC:
                return True
            stage = "up"
    return False


def held_flag(history, now, hold=CROSS_HOLD_SEC, min_n=CROSS_MIN_SAMPLES):
    """True when every result of the last `hold` s (at least min_n) is True. history: [(t, bool)]."""
    recent = [v for t, v in history if now - t <= hold]
    return len(recent) >= min_n and all(recent)


def mirror_angles(kxy, kconf):
    """(head_tilt, lean) in radians from the image, or None each when not measurable."""
    ok = [kconf[i] >= KP_CONF for i in range(len(kconf))]
    head = None
    for l, r in ((1, 2), (3, 4)):
        if ok[l] and ok[r] and kxy[l][0] > kxy[r][0]:
            head = float(np.arctan2(kxy[l][1] - kxy[r][1], kxy[l][0] - kxy[r][0]))
            break
    lean = None
    if all(ok[i] for i in (5, 6, 11, 12)) and kxy[5][0] > kxy[6][0]:
        sx, sy = (kxy[5][0] + kxy[6][0]) / 2.0, (kxy[5][1] + kxy[6][1]) / 2.0
        hx, hy = (kxy[11][0] + kxy[12][0]) / 2.0, (kxy[11][1] + kxy[12][1]) / 2.0
        if hy - sy > 1.0:
            lean = float(np.arctan2(sx - hx, hy - sy))
    return head, lean


def mirror_roll(head, lean):
    """Spot's roll to mirror a head tilt / lean (negative = its left side down, which faces their"""
    a = MIRROR_HEAD_GAIN * (head or 0.0) + MIRROR_LEAN_GAIN * (lean or 0.0)
    if abs((head or 0.0)) < MIRROR_MIN_RAD and abs((lean or 0.0)) < MIRROR_MIN_RAD:
        return 0.0
    return clamp(a, -MIRROR_MAX_ROLL, MIRROR_MAX_ROLL)


def classify_posture(hip_h, knee_h, head_h=None):
    """'standing' / 'kneeling' / 'sitting' (chair) / 'sitting_floor' / 'crouching', or None, from"""
    if head_h is not None and head_h >= STAND_HEAD_M:
        return "standing"
    if hip_h is None:
        return None
    if hip_h >= STAND_HIP_M:
        return None if head_h is not None and head_h < LOW_HEAD_M else "standing"
    if knee_h is None:
        return "sitting_floor" if hip_h < FLOOR_SIT_HIP_M else None
    if knee_h is not None and knee_h < KNEEL_KNEE_M and hip_h >= KNEEL_HIP_M:
        return "kneeling"
    if hip_h < FLOOR_SIT_HIP_M:
        return "sitting_floor"
    if knee_h is not None and abs(hip_h - knee_h) <= CHAIR_THIGH_M:
        return "sitting"
    return "crouching"


def posture_group(p):
    """'sitting' for either seated posture (chair or floor), else the posture itself."""
    return "sitting" if p in SEATED else p


def held_posture(history, now):
    """The posture ('sitting' covers chair and floor) held over the last POSTURE_HOLD_SEC: at least"""
    known = [posture_group(p) for t, p in history if now - t <= POSTURE_HOLD_SEC and p is not None]
    if len(known) < POSTURE_MIN_SAMPLES:
        return None
    top = known[-1]
    return top if known.count(top) >= POSTURE_AGREE * len(known) else None


def point_target(shoulder, direction, ground_z):
    """Where to look for a point: the floor where the arm's line lands when pointing down (within"""
    sx, sy, sz = shoulder
    dx, dy, dz = direction
    if dz <= -POINT_FLOOR_DOWN:
        s = clamp((ground_z - sz) / dz, *POINT_FLOOR_RANGE)
    else:
        s = POINT_REACH_M
    return sx + dx * s, sy + dy * s, sz + dz * s


def detect_people(model, frame, conf, device, imgsz):
    """[(track_id, x1, y1, x2, y2, conf, kxy (17x2), kconf (17))] from this camera's tracker."""
    r = model.track(frame, persist=True, tracker=TRACKER_CFG, classes=[PERSON_CLASS_ID], conf=conf,
                    verbose=False, device=device, imgsz=imgsz)[0]
    boxes = r.boxes
    if boxes is None or boxes.id is None:
        return []
    ids = boxes.id.int().cpu().numpy()
    xyxy, confs = boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()
    kp = getattr(r, "keypoints", None)
    if kp is not None and kp.xy is not None and len(kp.xy) == len(ids):
        kxy = kp.xy.cpu().numpy()
        kc = kp.conf.cpu().numpy() if kp.conf is not None else np.ones(kxy.shape[:2])
    else:
        kxy, kc = np.zeros((len(ids), 17, 2)), np.zeros((len(ids), 17))
    return [(int(i), int(b[0]), int(b[1]), int(b[2]), int(b[3]), float(s), kxy[n], kc[n])
            for n, (i, b, s) in enumerate(zip(ids, xyxy, confs))]


def walk_speed_limit(forward=None, side=None, turn=None):
    """Velocity limits for walking: forward up to FOLLOW_MAX_SPEED, no faster backward/sideways"""
    from bosdyn.api.geometry_pb2 import SE2Velocity, SE2VelocityLimit, Vec2
    fx = FOLLOW_MAX_SPEED if forward is None else forward
    sy = FOLLOW_MAX_SIDE_SPEED if side is None else side
    tw = FOLLOW_MAX_TURN if turn is None else turn
    return SE2VelocityLimit(max_vel=SE2Velocity(linear=Vec2(x=fx, y=sy), angular=tw),
                            min_vel=SE2Velocity(linear=Vec2(x=-sy, y=-sy), angular=-tw))


def body_params(t0, yaw, pitch, roll, height_at, vel_limit=None):
    """MobilityParams whose body pose is a TRAJ_HORIZON_SEC trajectory starting at local time t0:"""
    from bosdyn import geometry
    from bosdyn.api import geometry_pb2, trajectory_pb2
    from bosdyn.api.spot import robot_command_pb2 as spot_command_pb2
    from bosdyn.util import seconds_to_duration, seconds_to_timestamp
    rot = geometry.EulerZXY(roll=roll, pitch=pitch, yaw=yaw).to_quaternion()
    points = []
    for k in range(int(round(TRAJ_HORIZON_SEC / TRAJ_STEP_SEC)) + 1):
        dt = k * TRAJ_STEP_SEC
        pose = geometry_pb2.SE3Pose(position=geometry_pb2.Vec3(z=height_at(t0 + dt)), rotation=rot)
        points.append(trajectory_pb2.SE3TrajectoryPoint(pose=pose, time_since_reference=seconds_to_duration(dt)))
    traj = trajectory_pb2.SE3Trajectory(points=points, reference_time=seconds_to_timestamp(t0))
    params = spot_command_pb2.MobilityParams(
        body_control=spot_command_pb2.BodyControlParams(base_offset_rt_footprint=traj),
        locomotion_hint=spot_command_pb2.HINT_AUTO)
    if vel_limit is not None:
        params.vel_limit.CopyFrom(vel_limit)
    return params


def follow_goal(rx, ry, px, py, distance):
    """(x, y, heading) for the body centre so the nose is `distance` from (px, py), on the line from"""
    dx, dy = px - rx, py - ry
    d = hypot(dx, dy)
    if d < 1e-6:
        return rx, ry, 0.0
    ux, uy = dx / d, dy / d
    back = distance + NOSE_OFFSET_M
    return px - ux * back, py - uy * back, atan2(dy, dx)


class Perception(threading.Thread):
    """Reads cameras and runs YOLO-pose in the background."""

    def __init__(self, images, cameras, models, o, device):
        super().__init__(daemon=True, name="perception")
        self.images, self.cameras, self.models, self.o, self.device = images, cameras, models, o, device
        self.focus = (False, False, frozenset())
        self.requests = {}
        self.last_full_scan = 0.0
        self.error = None
        self._lock = threading.Lock()
        self._result, self._seq = None, 0
        self._halt = threading.Event()

    def stop(self):
        self._halt.set()

    def shutdown(self, timeout=3.0):
        """Stop and wait for the thread. Safe if it was never started (e.g. power-on failed)."""
        self.stop()
        if self.ident is not None:
            self.join(timeout=timeout)

    def latest(self, seen_seq):
        """(seq, result) if there is a result newer than seen_seq, else (seen_seq, None)."""
        with self._lock:
            return (self._seq, self._result) if self._seq != seen_seq else (seen_seq, None)

    def run(self):
        while not self._halt.is_set():
            try:
                res = self.perceive(time.time())
            except Exception as e:  # noqa: BLE001 - reported to the main thread, which stops
                self.error = e
                LOG.exception("perception failed")
                return
            with self._lock:
                self._result, self._seq = res, self._seq + 1

    def perceive(self, now):
        active, full = choose_cameras(self.cameras, self.focus, now, self.last_full_scan)
        if full:
            self.last_full_scan = now
        key = tuple(active)
        if key not in self.requests:
            self.requests[key] = build_requests(active)
        responses = self.images.get_image(self.requests[key])
        color = {r.source.name[:-len("_fisheye_image")]: r for r in responses
                 if r.source.name.endswith("_fisheye_image")}
        depth = {r.source.name[:-len("_depth_in_visual_frame")]: r for r in responses
                 if r.source.name.endswith("_depth_in_visual_frame")}

        raw, frames, snapshot = [], {}, None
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

            def depth_at(pt, M=M, raw_w=raw_w, raw_h=raw_h, depth_raw=depth_raw, depth_scale=depth_scale):
                ax, ay = unrotate_point(M, int(pt[0]), int(pt[1]), raw_w, raw_h)
                return sample_depth_m(depth_raw, depth_scale, ax, ay)

            def to_3d(pt, torso_d, max_jump=DEPTH_JUMP_M, M=M, raw_w=raw_w, raw_h=raw_h, cresp=cresp,
                      depth_at=depth_at):
                """(body_point, vision_point) of an image point; its own depth unless that is"""
                d = depth_at(pt)
                if torso_d is not None and (d is None or abs(d - torso_d) > max_jump):
                    d = torso_d
                if d is None:
                    return None
                ax, ay = unrotate_point(M, int(pt[0]), int(pt[1]), raw_w, raw_h)
                return person_in_frames(cresp, ax, ay, d)

            for tid, x1, y1, x2, y2, conf, kxy, kc in detect_people(self.models[name], upright, self.o.confidence,
                                                                    self.device, self.o.imgsz):
                box = (x1, y1, x2, y2)
                clipped = top_clipped(M, x1, y1, x2, raw_w, raw_h)
                a = choose_aim(kxy, kc, box, clipped)
                torso_d = depth_at(a["torso"]) or depth_at(((x1 + x2) / 2.0, (y1 + y2) / 2.0))
                pt = to_3d(a["aim"], torso_d)
                if pt is None:
                    continue
                (bx, by, _), (vx, vy, vz) = pt
                hip = to_3d(a["hips"], torso_d) if a["hips"] else None
                point, point_px = {}, {}
                for side, (S, W) in pointing_arms(kxy, kc, box).items():
                    s3, w3 = to_3d(S, torso_d), to_3d(W, torso_d, POINT_WRIST_DEPTH_JUMP_M)
                    if s3 and w3:
                        point[side], point_px[side] = (tuple(s3[1]), tuple(w3[1])), (S, W)
                knees = [kxy[i] for i in (13, 14) if kc[i] >= KP_CONF]
                knee = to_3d((float(np.mean([k[0] for k in knees])), float(np.mean([k[1] for k in knees]))),
                             torso_d, POINT_WRIST_DEPTH_JUMP_M) if knees else None
                head_tilt, lean = mirror_angles(kxy, kc)
                head_vz = vz if a["kind"] == "head" else (vz + CHEST_TO_HEAD_M if a["kind"] == "chest" else None)
                raw.append({"camera": name, "track_id": tid, "bbox": box, "conf": conf, "clipped": clipped,
                            "aim_px": (int(a["aim"][0]), int(a["aim"][1])), "kind": a["kind"],
                            "x": bx, "y": by, "vx": vx, "vy": vy, "vz": vz,
                            "head_vz": head_vz, "hip_vz": hip[1][2] if hip else None,
                            "head_conf": float(max(kc[i] for i in HEAD_KPTS)),
                            "arms": arm_features(kxy, kc, box), "point": point, "point_px": point_px,
                            "knee_vz": knee[1][2] if knee else None,
                            "mirror": {"head": head_tilt, "lean": lean},
                            "orient": face_orientation(kxy, kc, box), "crossed": arms_crossed(kxy, kc, box),
                            "feet": feet_features(kxy, kc, box), "bow": bow_features(kxy, kc, box),
                            "kpts": [(int(p[0]), int(p[1])) for p, c in zip(kxy, kc) if c >= KP_CONF]})
        return {"t": now, "clusters": dedupe_people(raw), "raw": raw, "frames": frames,
                "snapshot": snapshot, "full": full}


class Looker:
    """People bookkeeping + look controller."""

    def __init__(self, cmd, o, jsonl, perception=None, choreo=None):
        self.cmd, self.o, self.jsonl, self.perception = cmd, o, jsonl, perception
        self.choreo = choreo
        self.pose_model = "pose" in getattr(o, "model", "yolo11n-pose.pt")
        self.wave_history = []
        self.wave_ready_at = 0.0
        self.point_history = []
        self.point_ray = None
        self.point_until = 0.0
        self.robot_xy = None
        self.reacting = None
        self.reaction = None
        self.ease_started = 0.0
        self.approach_goal = None
        self.point_dir = None
        self.point_since = 0.0
        self.goto_request = None
        self.sniff_started = 0.0
        self.mirror_target = 0.0
        self.mirror_t = None
        self.posture_history = []
        self.moves = BodyMoves(cmd, dry_run=getattr(o, "dry_run", True))
        self.player = None
        self.spin_history = []
        self.cross_history = []
        self.feet_history = []
        self.bow_history = []
        self.spin = None
        self.sit_started = 0.0
        self.close_streak = 0
        self.retreats_left = RETREAT_MAX
        self.retreat_goal = None
        self.retreat_ready_at = 0.0
        self.posture = None
        self.posture_in = None
        self.seated = False
        self.sit_ease = False
        self.sit_ease_until = 0.0
        self.crossed_armed = True
        self.wide_armed = True
        self.approach_started = 0.0
        self.people = {}
        self.next_pid = 1
        self.target_pid = None
        self.last_target_t = 0.0
        self.seen_seq = 0
        self.latest_t = None
        self.snapshot = None
        self.aim = None
        self.last_head_z = None
        self.feet_yaw = None
        self.turn_goal = None
        self.last_turn_sent = 0.0
        self.walking = False
        self.last_walk_sent = 0.0
        self.body_yaw = self.body_pitch = self.body_roll = 0.0
        self.body_height = 0.0
        self.bend = 0.0
        self.breath_gain = 0.0
        self.breath = 0.0
        self.still_anchor = None
        self.still_since = None
        self.tilt_started = None
        self.tilt_side = -1.0
        self.tilt_rest_until = 0.0
        self.last_control_t = None
        self.mode = "idle"


    def update_breath(self, now, dt):
        """Fade in/out (out while the feet turn; mode from the previous tick)."""
        on = not self.o.no_breathe and self.mode not in ("turn", "walk", "approach", "sniff", "sit")
        self.breath_gain = toward(self.breath_gain, 1.0 if on else 0.0, dt / BREATH_FADE_SEC)
        self.breath = self.breath_at(now)

    def breath_at(self, t):
        return BREATH_AMPLITUDE_M * self.breath_gain * sin(2 * pi * t / BREATH_PERIOD_SEC)

    def height_at(self, t):
        """Body height to command at time t: bend lowering plus breathing, within safe limits."""
        return clamp(self.body_height + self.breath_at(t), -HEIGHT_LIMIT_M, HEIGHT_LIMIT_M)


    def send_pose(self, now):
        if self.o.dry_run:
            LOG.debug("[dry-run] pose yaw %+.2f pitch %+.2f roll %+.2f height %+.3f", self.body_yaw,
                      self.body_pitch, self.body_roll, self.height_at(now))
            return
        from bosdyn.client.robot_command import RobotCommandBuilder
        params = body_params(now, self.body_yaw, self.body_pitch, self.body_roll, self.height_at)
        self.cmd.robot_command(RobotCommandBuilder.synchro_stand_command(params=params))

    def send_turn(self, now, x, y, heading):
        if now - self.last_turn_sent < TURN_RESEND_SEC:
            return
        self.last_turn_sent = now
        if self.o.dry_run:
            LOG.debug("[dry-run] turn to %+.0f deg, pitch %+.2f", heading * 180 / pi, self.body_pitch)
            return
        from bosdyn.client.frame_helpers import VISION_FRAME_NAME
        from bosdyn.client.robot_command import RobotCommandBuilder
        params = body_params(now, self.body_yaw, self.body_pitch, self.body_roll, self.height_at)
        c = RobotCommandBuilder.synchro_se2_trajectory_point_command(
            goal_x=x, goal_y=y, goal_heading=heading, frame_name=VISION_FRAME_NAME, params=params)
        self.cmd.robot_command(c, end_time_secs=now + TURN_CMD_SEC)

    def send_walk(self, now, x, y, heading, limit=None):
        if now - self.last_walk_sent < FOLLOW_RESEND_SEC:
            return
        self.last_walk_sent = now
        if self.o.dry_run:
            LOG.debug("[dry-run] walk to x %.2f y %.2f heading %+.0f deg", x, y, heading * 180 / pi)
            return
        from bosdyn.client.frame_helpers import VISION_FRAME_NAME
        from bosdyn.client.robot_command import RobotCommandBuilder

        params = body_params(now, self.body_yaw, self.body_pitch, self.body_roll, self.height_at,
                             vel_limit=limit or walk_speed_limit())
        c = RobotCommandBuilder.synchro_se2_trajectory_point_command(
            goal_x=x, goal_y=y, goal_heading=heading, frame_name=VISION_FRAME_NAME, params=params)
        self.cmd.robot_command(c, end_time_secs=now + FOLLOW_CMD_SEC)

    def _event(self, event, **fields):
        if self.jsonl:
            rec = {"ts": datetime.now().isoformat(timespec="milliseconds"), "event": event}
            rec.update(fields)
            self.jsonl.write(json.dumps(rec) + "\n")
            self.jsonl.flush()


    def update_people(self, clusters, now):
        used = set()
        for c in clusters:
            members = c["members"]
            keys = {(m["camera"], m["track_id"]) for m in members}
            pid = next((p for p, q in self.people.items() if p not in used and q["tracks"] & keys), None)
            if pid is None:
                near = [(hypot(q["pos"][0] - c["vision"][0], q["pos"][1] - c["vision"][1]), p)
                        for p, q in self.people.items() if p not in used]
                near = [n for n in near if n[0] < MATCH_RADIUS]
                pid = min(near)[1] if near else None
            if pid is None:
                pid, self.next_pid = self.next_pid, self.next_pid + 1
                self.people[pid] = {"first": now, "hits": 0, "tracks": set()}

            heads = [m for m in members if m.get("kind") == "head"]
            pos = tuple(sum(m[k] for m in heads) / len(heads) for k in ("vx", "vy", "vz")) if heads else c["vision"]
            hz = [m["head_vz"] for m in members if m.get("head_vz") is not None]
            hips = [m["hip_vz"] for m in members if m.get("hip_vz") is not None]
            knees = [m["knee_vz"] for m in members if m.get("knee_vz") is not None]
            q = self.people[pid]
            gesture = {}
            for key in ("arms", "point", "mirror", "orient", "feet", "bow"):
                having = [m for m in members if m.get(key)]
                gesture[key] = max(having, key=lambda m: m.get("conf", 0.0))[key] if having else {}
            q.update(pos=pos, last=now, camera=c["camera"], **gesture,
                     head_vz=sum(hz) / len(hz) if hz else None, hip_vz=sum(hips) / len(hips) if hips else None,
                     knee_vz=sum(knees) / len(knees) if knees else None)
            q["crossed"] = any(m.get("crossed") for m in members)
            q["hits"] += 1
            q["solid"] = q.get("solid", 0) + (1 if any(self._solid(m) for m in members) else 0)
            q["tracks"] |= keys
            used.add(pid)

        for pid in [p for p, q in self.people.items()
                    if now - q["last"] > (LOCK_RELEASE_SEC if p == self.target_pid else FORGET_SEC)]:
            del self.people[pid]

    def _solid(self, m):
        """A detection good enough to confirm a person: a confident box with a body's worth of"""
        if m.get("conf", 0.0) < SOLID_CONF:
            return False
        return not self.pose_model or len(m.get("kpts", ())) >= SOLID_KPTS

    def _confirmed(self, q, now):
        return (q["hits"] >= NEW_PERSON_HITS and q.get("solid", 0) >= SOLID_HITS
                and now - q["last"] <= TARGET_STALE_SEC)

    def pick_target(self, now):
        """Lock onto the first confirmed person and ignore everyone else while they're in view."""
        if self.target_pid is not None:
            q = self.people.get(self.target_pid)
            if q is not None:
                gone = now - q["last"]
                if gone <= TARGET_STALE_SEC:
                    self.last_target_t = now
                if gone < REACQUIRE_AFTER_SEC:
                    return
                near = [(hypot(o["pos"][0] - q["pos"][0], o["pos"][1] - q["pos"][1]), p)
                        for p, o in self.people.items()
                        if p != self.target_pid and o["last"] == now and o.get("solid", 0) >= 1]
                near = [n for n in near if n[0] <= REACQUIRE_RADIUS_M]
                if near:
                    self._merge_into_target(min(near)[1], gone)
                    return
                others = [p for p, o in self.people.items() if p != self.target_pid and self._confirmed(o, now)]
                if not others or gone < LOCK_SWITCH_SEC:
                    return
                why = f"unseen {gone:.1f} s, someone else in view"
            else:
                why = f"unseen {LOCK_RELEASE_SEC:.0f} s"
            LOG.info("lock released: person %d %s", self.target_pid, why)
            self._event("release", pid=self.target_pid, why=why)
            self.target_pid = None
        live = [(q["first"], p) for p, q in self.people.items() if self._confirmed(q, now)]
        if not live:
            return
        self.target_pid = min(live)[1]
        self._clear_gestures()
        self.aim, self.last_head_z, self.bend = None, None, 0.0
        self.still_anchor = self.still_since = self.tilt_started = None
        self.last_target_t = now
        LOG.info("locked onto person %d (%d in view; anyone else is ignored)", self.target_pid, len(live))
        self._event("lock", pid=self.target_pid, people=len(live))

    def _clear_gestures(self):
        for h in (self.wave_history, self.point_history, self.spin_history, self.cross_history,
                  self.feet_history, self.bow_history, self.posture_history):
            h.clear()
        self.close_streak, self.point_dir, self.goto_request = 0, None, None
        self.crossed_armed = self.wide_armed = True
        self._set_seated(False, "someone else locked")

    def _set_seated(self, on, why):
        if on == self.seated:
            return
        self.seated, self.sit_ease = on, True
        LOG.info("person %s %s: Spot %s", self.target_pid, why, "sits with them" if on else "stands back up")
        self._event("sit" if on else "sit_end", pid=self.target_pid, why=why)

    def _merge_into_target(self, pid, gone):
        """Person `pid` is the locked person back (new tracker id / camera): fold them in."""
        q, o = self.people[self.target_pid], self.people.pop(pid)
        tracks = q["tracks"] | o["tracks"]
        q.update({k: v for k, v in o.items() if k not in ("first", "hits", "solid", "tracks")})
        q["tracks"] = tracks
        self.last_target_t = o["last"]
        self.still_anchor = self.still_since = self.tilt_started = None
        LOG.info("found person %d again after %.1f s", self.target_pid, gone)
        self._event("reacquire", pid=self.target_pid, merged=pid, gone=round(gone, 2))

    def ingest(self, res):
        """Take one perception result: people, lock, smoothed aim, stillness, robot pose."""
        t = self.latest_t = res["t"]
        self.snapshot = res["snapshot"] if res["snapshot"] is not None else self.snapshot
        self.update_people(res["clusters"], t)
        self.pick_target(t)
        target = self.people.get(self.target_pid)
        if target is not None and target["last"] == t:
            p = target["pos"]
            self.aim = p if self.aim is None else tuple(a + AIM_SMOOTHING_ALPHA * (b - a) for a, b in zip(self.aim, p))
            if self.still_anchor is None or hypot(*(a - b for a, b in zip(self.aim, self.still_anchor))) > STILL_RADIUS_M:
                self.still_anchor, self.still_since, self.tilt_rest_until = self.aim, t, 0.0
            pointing = target.get("point", {})

            self.wave_history.append((t, dict(target.get("arms", {}))))
            self.point_history.append((t, pointing))
            pose = self.read_pose(self.snapshot) if self.snapshot is not None else None
            self.robot_xy = pose[:2] if pose else self.robot_xy
            if pose is not None:
                g = pose[4]
                hip, knee, head = target.get("hip_vz"), target.get("knee_vz"), target.get("head_vz")
                px, py = target["pos"][:2]
                dist = hypot(px - pose[0], py - pose[1]) - NOSE_OFFSET_M
                hts = [None if v is None else v - g for v in (hip, knee, head)]
                raw = None if dist < POSTURE_MIN_DIST_M else classify_posture(*hts)
                self.posture_history.append((t, raw))
                self.posture_in = [None if v is None else round(v, 2) for v in hts] + [round(dist, 2), raw]
            orient = target.get("orient") or {}
            if "face" in orient:
                self.spin_history.append((t, orient["face"], orient.get("off"), tuple(target["pos"][:2])))
            self.cross_history.append((t, bool(target.get("crossed"))))
            if not target.get("crossed"):
                self.crossed_armed = True
            bow = target.get("bow") or {}
            if bow.get("torso") is not None:
                self.bow_history.append((t, bow["torso"], tuple(target["pos"][:2]), bow.get("legs")))
            f = target.get("feet") or {}
            self.feet_history.append((t, f, tuple(target["pos"][:2])))
            if f.get("spread") is not None and f["spread"] < WIDE_SPREAD:
                self.wide_armed = True
            if self.robot_xy is not None:
                d = hypot(target["pos"][0] - self.robot_xy[0], target["pos"][1] - self.robot_xy[1]) - NOSE_OFFSET_M
                self.close_streak = self.close_streak + 1 if d < COME_CLOSE_M else 0
                if d > COME_CLOSE_REARM_M:
                    self.retreats_left = RETREAT_MAX
            m = target.get("mirror", {})
            if m and (m.get("head") is not None or m.get("lean") is not None):
                self.mirror_target, self.mirror_t = mirror_roll(m.get("head"), m.get("lean")), t
        self.posture_history = [h for h in self.posture_history if t - h[0] <= POSTURE_HOLD_SEC]
        held_now = held_posture(self.posture_history, t)
        if held_now == "sitting" and not self.o.no_mirror and SIT_MIRROR and self.target_pid is not None:
            self._set_seated(True, "sat down")
        elif held_now == "standing":
            self._set_seated(False, "stood up")
        if held_now and held_now != self.posture:
            LOG.info("person %d is %s", self.target_pid, held_now)
            self._event("posture", pid=self.target_pid, posture=held_now)
            self.posture = held_now
        self.wave_history = [h for h in self.wave_history if t - h[0] <= WAVE_WINDOW_SEC]
        self.spin_history = [h for h in self.spin_history if t - h[0] <= SPIN_WINDOW_SEC]
        self.cross_history = [h for h in self.cross_history if t - h[0] <= CROSS_HOLD_SEC]
        self.feet_history = [h for h in self.feet_history if t - h[0] <= max(STOMP_WINDOW_SEC, WIDE_HOLD_SEC)]
        self.bow_history = [h for h in self.bow_history if t - h[0] <= BOW_WINDOW_SEC]
        self.point_history = [h for h in self.point_history if t - h[0] <= POINT_HOLD_SEC]
        found = None if self.o.no_point or target is None else detect_point(self.point_history, t)
        if found and self.robot_xy is not None:
            robot_xy = self.robot_xy
            sh, d = found[1], found[2]
            to_robot = toward_robot(sh, (sh[0] + d[0], sh[1] + d[1], sh[2]), robot_xy)
            if to_robot > POINT_NOT_AT_SPOT and d[2] > POINT_REACH_LEVEL:
                found = None
        if found:
            side, shoulder, direction = found
            if self.point_ray is None:
                LOG.info("person %d is pointing (%s arm): looking along it", self.target_pid, side)
                self._event("point", pid=self.target_pid, side=side,
                            direction=[round(v, 2) for v in direction])
            self.point_ray, self.point_until = (shoulder, direction), t + POINT_LOOK_SEC
            prev = self.point_dir
            if prev is None or float(np.dot(prev, direction)) < np.cos(POINT_REAIM_RAD):
                self.point_since = t
            self.point_dir = direction
            floor = direction[2] <= -POINT_FLOOR_DOWN
            if (floor and not (self.o.no_fetch and self.o.no_point_sit) and self.goto_request is None
                    and self.reacting is None
                    and t - self.point_since >= GOTO_HOLD_SEC):
                self.goto_request = (shoulder, direction)
        else:
            self.point_dir = None
        if self.perception is not None:
            self.perception.focus = self.camera_focus(target, t)

        LOG.debug("people %d target %s mode %s yaw %+.2f pitch %+.2f roll %+.2f height %+.3f bend %.2f",
                  len(self.people), self.target_pid, self.mode, self.body_yaw, self.body_pitch, self.body_roll,
                  self.body_height, self.bend)
        self._event("tick", full=res["full"], people=len(self.people), target=self.target_pid, mode=self.mode,
                    body_yaw=round(self.body_yaw, 3), body_pitch=round(self.body_pitch, 3),
                    body_roll=round(self.body_roll, 3), body_height=round(self.body_height, 3),
                    bend=round(self.bend, 2), breath=round(self.breath, 4), seated=self.seated,
                    arms=self._arm_log(target, t),
                    posture_in=self.posture_in if target is not None and target.get("last") == t else None,
                    feet=target.get("feet") or None if target is not None and target.get("last") == t else None,
                    bow=(target.get("bow") or {}).get("torso") if target is not None and target.get("last") == t else None,
                    aim=[round(v, 3) for v in self.aim] if self.aim else None,
                    detections=[{"camera": d["camera"], "track_id": d["track_id"], "kind": d["kind"],
                                 "conf": round(d["conf"], 3), "head_conf": round(d.get("head_conf", 0.0), 2),
                                 "clipped": bool(d.get("clipped", False))} for d in res["raw"]])

    def _arm_log(self, target, t):
        """Per-arm measurements of the locked person in this result, for tuning the wave:"""
        if target is None or target.get("last") != t:
            return None
        out = {}
        for side, a in target.get("arms", {}).items():
            out.setdefault(side, {})["wave"] = [a[0], round(a[1], 2), round(a[2], 2), a[3]] if len(a) > 3 else None
        return out or None

    def camera_focus(self, target, t):
        """What the perception thread should read next (see choose_cameras): their camera, plus the"""
        if target is None:
            return (False, False, frozenset())
        in_view = t - target["last"] < LOCKED_LOST_SCAN_SEC
        extra = {target["camera"]}
        pose = self.read_pose(self.snapshot) if self.snapshot is not None else None
        if pose is not None:
            rx, ry, _, yaw, _ = pose
            px, py = (self.aim or target["pos"])[:2]
            extra |= cameras_for_bearing(wrap(atan2(py - ry, px - rx) - yaw))
        return (True, in_view, frozenset(extra))


    def read_pose(self, snapshot):
        """(x, y, z, yaw) of the body and the ground height, all in the vision frame, or None."""
        from bosdyn.client.frame_helpers import (BODY_FRAME_NAME, GROUND_PLANE_FRAME_NAME, VISION_FRAME_NAME,
                                                 get_a_tform_b)
        vt = get_a_tform_b(snapshot, VISION_FRAME_NAME, BODY_FRAME_NAME)
        if vt is None:
            return None
        gpe = get_a_tform_b(snapshot, VISION_FRAME_NAME, GROUND_PLANE_FRAME_NAME)
        ground = gpe.z if gpe is not None else vt.z - NOMINAL_BODY_HEIGHT_M - self.body_height
        return vt.x, vt.y, vt.z, vt.rot.to_yaw(), ground

    def control(self, now):
        pose = self.read_pose(self.snapshot) if self.snapshot is not None else None
        if pose is None:
            return
        rx, ry, rz, yaw, ground = pose
        dt = clamp(now - self.last_control_t, 0.005, 0.2) if self.last_control_t else 0.05
        self.last_control_t = now
        step, hstep = MAX_BODY_RATE * dt, MAX_HEIGHT_RATE * dt
        if self._react(now, dt, rx, ry, ground, yaw):
            return
        if self.feet_yaw is None:
            self.feet_yaw = yaw - self.body_yaw
        self.update_breath(now, dt)

        target = self.people.get(self.target_pid)
        if target is None:
            self._set_seated(False, "out of sight")
        if self.sit_ease:
            self.sit_ease, self.sit_ease_until = False, now + SIT_POSE_EASE_SEC
        if now < self.sit_ease_until:
            step, hstep = min(step, SIT_POSE_RATE * dt), min(hstep, SIT_POSE_HEIGHT_RATE * dt)
        if target is None:
            if self.walking:
                self._stop_walking(yaw, "lock released")
            self.turn_goal = self.tilt_started = None
            self.mode = "idle" if now - self.last_target_t > IDLE_AFTER_SEC else "hold"
            if self.mode == "idle":
                self.body_yaw, self.body_pitch = toward(self.body_yaw, 0.0, step), toward(self.body_pitch, 0.0, step)
                self.body_height = toward(self.body_height, 0.0, hstep)
            self.body_roll = toward(self.body_roll, 0.0, TILT_RATE * dt)
            self.send_pose(now)
            return

        ax, ay, az = self.aim if self.aim is not None else target["pos"]
        pointed = self._pointed_at(now, ground)
        lx, ly, lz = pointed if pointed is not None else (ax, ay, az)
        heading = atan2(ly - ry, lx - rx)
        rng = max(hypot(lx - rx, ly - ry) - NOSE_OFFSET_M, MIN_PITCH_RANGE_M)


        seen = (self.latest_t - target["last"] < UNTRUSTED_AFTER_SEC
                and now - target["last"] < STALLED_AFTER_SEC)
        head_z = target.get("head_vz")
        if seen and head_z is not None:
            self.last_head_z = head_z
            crouch = clamp((HEAD_STAND_M - (head_z - ground)) / (HEAD_STAND_M - HEAD_LOW_M), 0.0, 1.0)
            hip_z = target.get("hip_vz")
            fold = 0.0 if hip_z is None else clamp(
                (FOLD_STAND_M - (head_z - hip_z)) / (FOLD_STAND_M - FOLD_FULL_M), 0.0, 1.0)
            self.bend = toward(self.bend, max(crouch, fold), BEND_FOLLOW_RATE * dt)
            look_z = az
        else:
            self.bend = toward(self.bend, 0.0, BEND_RECOVER_RATE * dt)
            look_z = max(az, self.last_head_z) if self.last_head_z is not None else az
        if pointed is not None:
            look_z = lz
        look = clamp(-atan2(look_z - rz, rng), -BODY_PITCH_UP_LIMIT, BODY_PITCH_DOWN_LIMIT)
        pitch = clamp(look + BEND_PITCH * self.bend, -BODY_PITCH_UP_LIMIT, BODY_PITCH_DOWN_LIMIT)
        drop = BEND_BODY_DROP_M * self.bend
        if self.seated:
            drop = max(drop, SIT_POSE_DROP_M)
            if pointed is None:
                pitch = clamp(min(pitch, -SIT_POSE_PITCH), -BODY_PITCH_UP_LIMIT, BODY_PITCH_DOWN_LIMIT)
        self.body_height = toward(self.body_height, -drop, hstep)


        dist = hypot(ax - rx, ay - ry) - NOSE_OFFSET_M
        follow_d = self.o.follow_distance
        trackable = (self.latest_t - target["last"] < FOLLOW_LOST_SEC and now - target["last"] < STALLED_AFTER_SEC)
        if self.walking and (not trackable or pointed is not None or dist <= follow_d + FOLLOW_ARRIVE_EXTRA_M):
            why = "they're pointing" if pointed is not None else f"{dist:.1f} m away" if trackable else "lost sight of them"
            self._stop_walking(atan2(ay - ry, ax - rx), why)
        elif (not self.walking and not self.o.no_follow and trackable and pointed is None
              and dist > follow_d + FOLLOW_START_EXTRA_M):
            self.walking, self.turn_goal, self.last_walk_sent = True, None, 0.0
            LOG.info("following person %d: %.1f m away, walking to %.1f m", self.target_pid, dist, follow_d)
            self._event("walk", pid=self.target_pid, distance=round(dist, 2))
        if self.walking:
            self.mode, self.tilt_started = "walk", None
            self.body_yaw = toward(self.body_yaw, 0.0, step)
            self.body_pitch = toward(self.body_pitch, pitch, step)
            self.body_roll = toward(self.body_roll, 0.0, TILT_RATE * dt)
            self.send_walk(now, *follow_goal(rx, ry, ax, ay, follow_d))
            return

        if self.turn_goal is not None:
            self.turn_goal = heading
            feet_now = yaw - self.body_yaw
            if self.o.dry_run or abs(wrap(feet_now - heading)) < TURN_DONE_RAD:
                self.feet_yaw = heading
                self.turn_goal = None
                LOG.info("facing %s person %d", "where they point," if pointed is not None else "", self.target_pid)
            else:
                self._turning(now, rx, ry, heading, pitch, step, dt)
                return

        rel = wrap(heading - self.feet_yaw)
        twisted = abs(self.body_yaw) >= FEET_TURN_AT - 1e-6 and self.body_yaw * rel > 0
        if abs(rel) > FEET_TURN_AT and twisted:
            self.turn_goal = heading
            LOG.info("turning feet %+.0f deg toward %s person %d (body twisted %+.0f deg first)",
                     rel * 180 / pi, "where they point," if pointed is not None else "", self.target_pid,
                     self.body_yaw * 180 / pi)
            self.last_turn_sent = 0.0
            self._turning(now, rx, ry, heading, pitch, step, dt)
            return
        self.mode = "point" if pointed is not None else "track"
        twist = clamp(rel, -BODY_YAW_MAX, BODY_YAW_MAX)
        self.body_yaw, self.body_pitch = toward(self.body_yaw, twist, step), toward(self.body_pitch, pitch, step)
        mirrored = (not self.o.no_mirror and self.mirror_t is not None and self.latest_t - self.mirror_t <= MIRROR_HOLD_SEC
                    and self.mirror_target != 0.0)
        tilt = 0.0 if pointed is not None else self.mirror_target if mirrored else self._tilt_goal(now, seen)
        self.body_roll = toward(self.body_roll, tilt, TILT_RATE * dt)
        self.send_pose(now)

    def _react(self, now, dt, rx, ry, ground=0.0, yaw=0.0):
        """True while answering a gesture (control does nothing else then)."""
        if self.reacting == "spin":
            return self._spinning(now, dt, rx, ry, yaw)
        if self.reacting == "sitdown":
            return self._sitting(now)
        if self.reacting == "backstep":
            gx, gy, gh = self.retreat_goal
            if hypot(gx - rx, gy - ry) <= RETREAT_ARRIVED_M or now - self.approach_started > RETREAT_TIMEOUT_SEC:
                LOG.info("retreat: stepped back%s", "" if hypot(gx - rx, gy - ry) <= RETREAT_ARRIVED_M else
                         " (timed out)")
                self._end_reaction(now, feet_yaw=gh)
                return False
            self.send_step_back(now, gx, gy, gh)
            return True
        if self.reacting == "sniff":
            e = now - self.sniff_started
            if e < FETCH_SNIFF_SEC:
                self.body_pitch = toward(self.body_pitch, FETCH_SNIFF_PITCH, WAVE_EASE_RATE * dt)
                self.body_yaw = toward(self.body_yaw, FETCH_SNIFF_YAW * sin(2 * pi * e / FETCH_SNIFF_PERIOD),
                                       MAX_BODY_RATE * dt)
                self.body_roll = toward(self.body_roll, 0.0, TILT_RATE * dt)
                self.send_pose(now)
                return True
            return self._start_fetch_return(now, rx, ry, dt)
        if self.reacting == "approach":
            gx, gy, gh = self.approach_goal
            arrived = hypot(gx - rx, gy - ry) <= WALK_ARRIVED_M
            timeout = {"fetch": GOTO_TIMEOUT_SEC, "fetch_return": FETCH_RETURN_TIMEOUT_SEC}[self.reaction]
            if arrived or now - self.approach_started > timeout:
                late = "" if arrived else " (timed out)"
                if self.reaction == "fetch":
                    LOG.info("fetch: got to the spot%s, sniffing", late)
                    self.reacting, self.sniff_started, self.mode, self.feet_yaw = "sniff", now, "sniff", gh
                    return True
                LOG.info("fetch: back%s", late)
                return self._fetch_done(now, dt, rx, ry, gh)
            self._unwind(dt)
            self.body_pitch = toward(self.body_pitch, 0.0, MAX_BODY_RATE * dt)
            self.send_walk(now, gx, gy, gh)
            return True
        if self.reacting == "ease":
            quick = self.reaction in ("retreat", "stomp")
            r = (RETREAT_EASE_RATE if quick else WAVE_EASE_RATE) * dt
            h = (RETREAT_EASE_HEIGHT_RATE if quick else WAVE_EASE_HEIGHT_RATE) * dt
            self.body_yaw, self.body_pitch = toward(self.body_yaw, 0.0, r), toward(self.body_pitch, 0.0, r)
            self.body_roll, self.body_height = toward(self.body_roll, 0.0, r), toward(self.body_height, 0.0, h)
            self.breath_gain = toward(self.breath_gain, 0.0, dt / BREATH_FADE_SEC)
            level = max(abs(self.body_yaw), abs(self.body_pitch), abs(self.body_roll), abs(self.body_height),
                        self.breath_gain) <= WAVE_EASE_DONE
            if level or now - self.ease_started > WAVE_EASE_MAX_SEC:
                self.body_yaw = self.body_pitch = self.body_roll = self.body_height = self.breath_gain = 0.0
                self.reacting = "play"
                routine = REACTIONS[self.reaction]
                self.player = self.moves if routine in OWN_MOVES or self.choreo is None else self.choreo
                self.player.start(routine)
                return True
            self.send_pose(now)
            return True
        if self.reacting == "play":
            self.player.update(now)
            if self.player.fallen:
                raise RuntimeError(f"robot fell during the {self.reaction} animation")
            if not self.player.done:
                return True
            LOG.info("%s reaction done%s", self.reaction, " (the robot refused it)" if self.player.failed else "")
            if self.reaction == "retreat" and self.retreat_goal is not None:
                self.body_yaw = self.body_pitch = self.body_roll = self.body_height = 0.0
                return self._start_backstep(now)

            self.body_yaw = self.body_pitch = self.body_roll = self.body_height = 0.0
            self.breath_gain = 0.0
            self._end_reaction(now, feet_yaw=None)
            return False
        if (not self.o.no_retreat and self.target_pid is not None and self.close_streak >= COME_CLOSE_CONFIRM_N
                and now >= self.retreat_ready_at
                and self.point_ray is None and self.mode not in ("turn", "walk")):
            return self._start_retreat(now, dt, rx, ry, yaw)
        if self.goto_request is not None and self.target_pid is not None and self.mode not in ("turn", "walk"):
            return self._start_goto(now, rx, ry, ground, yaw)
        if (now < self.wave_ready_at or self.mode in ("turn", "walk") or self.target_pid is None
                or self.point_ray is not None or self.latest_t is None):
            return False
        spin = None if self.o.no_spin else detect_spin(self.spin_history, self.latest_t)
        if spin is not None:
            return self._start_spin(now, spin, yaw)
        if not self.o.no_crossed and self.crossed_armed and held_flag(self.cross_history, self.latest_t):
            self.cross_history.clear()
            self.crossed_armed = False
            self._event("gesture", pid=self.target_pid, gesture="crossed")
            LOG.info("person %d crossed their arms: sulking", self.target_pid)
            self.reacting, self.reaction, self.ease_started, self.mode, self.tilt_started = "ease", "crossed", now, "react", None
            return self._react(now, dt, rx, ry)
        if not self.o.no_bow and detect_bow(self.bow_history, self.latest_t):
            self.bow_history.clear()
            self._event("gesture", pid=self.target_pid, gesture="bow")
            LOG.info("person %d bowed: bowing back", self.target_pid)
            self.reacting, self.reaction, self.ease_started, self.mode, self.tilt_started = "ease", "bow", now, "react", None
            return self._react(now, dt, rx, ry)
        foot = None if self.o.no_stomp else detect_stomp(self.feet_history, self.latest_t)
        wide = not self.o.no_wide and self.wide_armed and detect_wide(self.feet_history, self.latest_t)
        if foot or wide:
            name = "stomp" if foot else "wide"
            if wide and not foot:
                self.wide_armed = False
            self.feet_history.clear()
            self._event("gesture", pid=self.target_pid, gesture=name, side=foot)
            LOG.info("person %d %s: %s", self.target_pid,
                     f"stomped ({foot} foot)" if foot else "stands with feet wide apart",
                     "perking up" if foot else "play bow")
            self.reacting, self.reaction, self.ease_started, self.mode, self.tilt_started = "ease", name, now, "react", None
            return self._react(now, dt, rx, ry)
        side = None if self.o.no_wave else detect_wave(self.wave_history, self.latest_t)
        if side is None:
            return False
        name = "wave"
        self._event("wave", pid=self.target_pid, side=side, gesture=name)
        anim = REACTIONS[name]
        if self.choreo is None:
            LOG.info("person %d: %s (%s); no reaction player, so no reaction", self.target_pid, name, side)
            self.wave_ready_at = now + WAVE_COOLDOWN_SEC
            return False
        LOG.info("person %d: %s (%s): easing to a stand, then the %s routine", self.target_pid, name, side, anim)
        self.reacting, self.reaction, self.ease_started, self.mode, self.tilt_started = "ease", name, now, "react", None
        return self._react(now, dt, rx, ry)

    def _start_fetch_return(self, now, rx, ry, dt):
        """Fetch, after sniffing: walk back to FETCH_RETURN_M in front of them, facing them."""
        target = self.people.get(self.target_pid)
        if target is None:
            LOG.info("fetch: lost them while away; staying here")
            self._end_reaction(now, feet_yaw=None)
            return False
        px, py = (self.aim or target["pos"])[:2]
        d = hypot(px - rx, py - ry)
        travel = d - NOSE_OFFSET_M - FETCH_RETURN_M
        if travel < WALK_ARRIVED_M:
            return self._fetch_done(now, dt, rx, ry, atan2(py - ry, px - rx))
        ux, uy = (px - rx) / d, (py - ry) / d
        self.approach_goal = (rx + ux * travel, ry + uy * travel, atan2(uy, ux))
        LOG.info("fetch: coming back (%.1f m)", travel)
        self.reacting, self.reaction, self.approach_started = "approach", "fetch_return", now
        self.mode, self.last_walk_sent = "approach", 0.0
        self.send_walk(now, *self.approach_goal)
        return True

    def _fetch_done(self, now, dt, rx, ry, heading):
        self.feet_yaw = heading
        if self.choreo is None:
            self._end_reaction(now, feet_yaw=heading)
            return False
        self.reacting, self.reaction, self.ease_started, self.mode = "ease", "fetch_return", now, "react"
        return self._react(now, dt, rx, ry)

    def _start_goto(self, now, rx, ry, ground, yaw=0.0):
        """A floor spot they've been pointing at: right in front of Spot -> sit there (point-sit);"""
        shoulder, direction = self.goto_request
        self.goto_request = None
        sx, sy, _ = point_target(shoulder, direction, ground)
        nx, ny = rx + NOSE_OFFSET_M * cos(yaw), ry + NOSE_OFFSET_M * sin(yaw)
        if not self.o.no_point_sit and hypot(sx - nx, sy - ny) <= POINT_SIT_RADIUS_M:
            return self._start_sit(now, hypot(sx - nx, sy - ny))
        if self.o.no_fetch:
            self.point_since = self.latest_t or now
            return False
        target = self.people.get(self.target_pid)
        px, py = (self.aim or target["pos"])[:2]
        dist = hypot(sx - rx, sy - ry)
        travel = dist - NOSE_OFFSET_M - GOTO_STOP_SHORT_M
        why = ("farther than %.0f m" % GOTO_MAX_M if dist > GOTO_MAX_M else
               "too close to them" if hypot(sx - px, sy - py) < GOTO_CLEAR_OF_PERSON_M else
               "already there" if travel < GOTO_MIN_TRAVEL_M else None)
        self._event("goto", pid=self.target_pid, spot=[round(sx, 2), round(sy, 2)], distance=round(dist, 2),
                    refused=why)
        if why:
            LOG.info("person %d pointed at a spot %.1f m away: not going (%s)", self.target_pid, dist, why)
            self.point_since = self.latest_t or now
            return False
        ux, uy = (sx - rx) / dist, (sy - ry) / dist
        self.approach_goal = (rx + ux * travel, ry + uy * travel, atan2(uy, ux))
        LOG.info("person %d pointed at a spot %.1f m away: fetch!", self.target_pid, dist)
        self.point_ray, self.point_dir = None, None
        self.reacting, self.reaction, self.approach_started = "approach", "fetch", now
        self.mode, self.tilt_started, self.last_walk_sent, self.turn_goal = "approach", None, 0.0, None
        self.send_walk(now, *self.approach_goal)
        return True

    def _start_sit(self, now, off):
        """Point at the floor in front of Spot: sit (a real sit), stand back up, carry on."""
        LOG.info("person %d pointed at the floor in front of Spot (%.1f m from its nose): sit", self.target_pid, off)
        self._event("gesture", pid=self.target_pid, gesture="point_sit")
        self.point_ray, self.point_dir = None, None
        self.reacting, self.reaction, self.sit_started, self.mode, self.tilt_started = "sitdown", "point_sit", now, "sit", None
        self.walking, self.turn_goal = False, None
        self.body_yaw = self.body_pitch = self.body_roll = self.body_height = self.breath_gain = 0.0
        self._send_plain("sit")
        return True

    def _sitting(self, now):
        e = now - self.sit_started
        if e < POINT_SIT_HOLD_SEC:
            return True
        if self.reaction == "point_sit":
            LOG.info("standing back up")
            self.reaction = "point_stand"
            self._send_plain("stand")
            return True
        if e < POINT_SIT_HOLD_SEC + POINT_SIT_STAND_SEC:
            return True
        self._end_reaction(now, feet_yaw=None)
        return False

    def _send_plain(self, what):
        """A plain sit or stand command (no body offsets)."""
        if self.o.dry_run:
            LOG.debug("[dry-run] %s", what)
            return
        from bosdyn.client.robot_command import RobotCommandBuilder
        c = RobotCommandBuilder.synchro_sit_command() if what == "sit" else RobotCommandBuilder.synchro_stand_command()
        self.cmd.robot_command(c)

    def _start_spin(self, now, direction, yaw):
        """They turned a full circle: Spot turns a full circle the same way round."""
        LOG.info("person %d spun around (%s): spinning too", self.target_pid,
                 "counter-clockwise" if direction > 0 else "clockwise")
        self._event("gesture", pid=self.target_pid, gesture="spin", direction=direction)
        self.spin_history.clear()
        self.spin = {"dir": direction, "turned": 0.0, "last_yaw": yaw, "started": now}
        self.reacting, self.reaction, self.mode, self.tilt_started = "spin", "spin", "turn", None
        self.walking, self.turn_goal, self.last_turn_sent = False, None, 0.0
        return True

    def _spinning(self, now, dt, rx, ry, yaw):
        sp = self.spin
        sp["turned"] += sp["dir"] * wrap(yaw - sp["last_yaw"])
        sp["last_yaw"] = yaw
        done = sp["turned"] >= SPIN_TURN_RAD or (self.o.dry_run and now - sp["started"] >= SPIN_DRY_RUN_SEC)
        if done or now - sp["started"] > SPIN_TIMEOUT_SEC:
            LOG.info("spin done%s (%.0f deg)", "" if done else " (timed out)", sp["turned"] * 180 / pi)
            self.spin = None
            self._end_reaction(now, feet_yaw=None)
            return False
        left = SPIN_TURN_RAD + 0.1 - sp["turned"]
        self._unwind(dt)
        self.body_pitch = toward(self.body_pitch, 0.0, MAX_BODY_RATE * dt)
        self.send_turn(now, rx, ry, yaw + sp["dir"] * min(SPIN_LEAD_RAD, left))
        return True

    def _start_retreat(self, now, dt, rx, ry, yaw):
        """They came too close: makefriends' retreat."""
        self.close_streak = 0
        step = self.retreats_left > 0
        self.retreats_left -= 1 if step else 0
        self.retreat_goal = ((rx - RETREAT_STEP_M * cos(yaw), ry - RETREAT_STEP_M * sin(yaw), yaw) if step else None)
        LOG.info("person %d too close (< %.1f m): head shake%s", self.target_pid, COME_CLOSE_M,
                 " + step back" if step else " only (step-back cap reached)")
        self._event("gesture", pid=self.target_pid, gesture="come_close", step=step)
        self.walking, self.turn_goal, self.point_ray = False, None, None
        self.reacting, self.reaction, self.ease_started, self.mode, self.tilt_started = "ease", "retreat", now, "react", None
        return self._react(now, dt, rx, ry)

    def _start_backstep(self, now):
        gx, gy, gh = self.retreat_goal
        LOG.info("retreat: stepping back %.2f m", RETREAT_STEP_M)
        self.reacting, self.mode, self.approach_started, self.last_walk_sent = "backstep", "approach", now, 0.0
        self.send_step_back(now, gx, gy, gh)
        return True

    def send_step_back(self, now, x, y, heading):
        """motion.py step_back: straight back, heading kept, vision obstacle avoidance off (Spot won't"""
        if now - self.last_walk_sent < FOLLOW_RESEND_SEC:
            return
        self.last_walk_sent = now
        if self.o.dry_run:
            LOG.debug("[dry-run] step back to x %.2f y %.2f", x, y)
            return
        from bosdyn.api.spot import robot_command_pb2 as spot_command_pb2
        from bosdyn.client.frame_helpers import VISION_FRAME_NAME
        from bosdyn.client.robot_command import RobotCommandBuilder
        params = body_params(now, 0.0, 0.0, 0.0, lambda t: 0.0,
                             vel_limit=walk_speed_limit(RETREAT_SPEED, RETREAT_SPEED, RETREAT_TURN))
        params.obstacle_params.CopyFrom(spot_command_pb2.ObstacleParams(
            disable_vision_body_obstacle_avoidance=True, disable_vision_foot_obstacle_avoidance=True,
            disable_vision_foot_constraint_avoidance=True, obstacle_avoidance_padding=.001))
        c = RobotCommandBuilder.synchro_se2_trajectory_point_command(
            goal_x=x, goal_y=y, goal_heading=heading, frame_name=VISION_FRAME_NAME, params=params)
        self.cmd.robot_command(c, end_time_secs=now + FOLLOW_CMD_SEC)

    def _end_reaction(self, now, feet_yaw):
        if self.reaction == "retreat":
            self.retreat_ready_at, self.close_streak = now + RETREAT_COOLDOWN_SEC, 0
        self.reacting, self.reaction = None, None
        self.wave_ready_at = now + WAVE_COOLDOWN_SEC
        self.wave_history.clear()
        self.feet_yaw, self.turn_goal = feet_yaw, None

    def _pointed_at(self, now, ground):
        """The look target while they point (and POINT_LOOK_SEC after), else None."""
        if self.point_ray is None:
            return None
        if (self.latest_t or now) > self.point_until:
            LOG.info("done looking where person %d pointed; back to them", self.target_pid)
            self.point_ray = None
            return None
        return point_target(*self.point_ray, ground)

    def _stop_walking(self, feet_heading, why):
        """End a follow walk; the next stand command (this tick) replaces the walk command."""
        self.walking = False
        self.feet_yaw = feet_heading
        LOG.info("stopped following: %s", why)
        self._event("walk_stop", why=why)

    def _unwind(self, dt):
        """Ease the body twist and tilt back to level at the usual rates (no snap)."""
        self.body_yaw = toward(self.body_yaw, 0.0, MAX_BODY_RATE * dt)
        self.body_roll = toward(self.body_roll, 0.0, TILT_RATE * dt)

    def _turning(self, now, rx, ry, heading, pitch, step, dt):
        self.mode, self.tilt_started = "turn", None
        self.body_yaw = toward(self.body_yaw, 0.0, step)
        self.body_pitch = toward(self.body_pitch, pitch, step)
        self.body_roll = toward(self.body_roll, 0.0, TILT_RATE * dt)
        self.send_turn(now, rx, ry, heading)

    def _tilt_goal(self, now, seen):
        """Curious head tilt: they've held still TILT_AFTER_SEC -> tilt to one side for TILT_HOLD_SEC,"""
        still = (not self.o.no_tilt and seen and self.still_since is not None
                 and now - self.still_since >= TILT_AFTER_SEC and now >= self.tilt_rest_until)
        if not still:
            self.tilt_started = None
            return 0.0
        if self.tilt_started is None:
            self.tilt_started, self.tilt_side = now, -self.tilt_side
            LOG.info("curious tilt (%s)", "left" if self.tilt_side > 0 else "right")
            self._event("tilt", side=self.tilt_side)
        if now - self.tilt_started <= TILT_HOLD_SEC:
            return TILT_ROLL * self.tilt_side
        self.tilt_started, self.tilt_rest_until = None, now + TILT_REST_SEC
        return 0.0


    def step(self, now):
        """Main-thread tick: take any new perception result, then control."""
        if self.perception is not None:
            seq, res = self.perception.latest(self.seen_seq)
            if res is not None:
                self.seen_seq = seq
                self.ingest(res)
                if self.o.show:
                    self.draw(res)
        self.control(now)
        if self.o.show and cv2.waitKey(1) & 0xFF == ord("q"):
            return False
        return True

    def draw(self, res):
        tracks = self.people[self.target_pid]["tracks"] if self.target_pid in self.people else set()
        for d in res["raw"]:
            col = (128, 128, 128)
            mine = (d["camera"], d["track_id"]) in tracks
            if mine:
                col = (0, 255, 0) if d["kind"] == "head" else (0, 165, 255)
            f = res["frames"][d["camera"]]
            x1, y1, x2, y2 = d["bbox"]
            cv2.rectangle(f, (x1, y1), (x2, y2), col, 2)
            if mine:
                for p in d["kpts"]:
                    cv2.circle(f, p, 3, (255, 255, 0), -1)
            cv2.circle(f, d["aim_px"], 6, col, -1)
            if mine:
                for S, W in d.get("point_px", {}).values():
                    S, W = np.array(S), np.array(W)
                    tip = W + (W - S) * 1.5
                    cv2.arrowedLine(f, tuple(int(v) for v in S), tuple(int(v) for v in tip), (0, 255, 255), 3)
        for name, f in res["frames"].items():
            cv2.imshow(name, f)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("hostname", help="robot IP, usually 192.168.80.3")
    p.add_argument("--confidence", type=float, default=0.5, help="YOLO person threshold (default 0.5)")
    p.add_argument("--model", default="yolo11n-pose.pt",
                   help="YOLO weights, a -pose model for keypoints (downloaded to the cwd if missing)")
    p.add_argument("--device", default="auto", help="YOLO device: auto (Mac GPU 'mps' if available), mps, cpu")
    p.add_argument("--imgsz", type=int, default=640, help="YOLO input size; 480 or 416 is faster, shorter range")
    p.add_argument("--hz", type=float, default=20.0, help="control loop rate (default 20)")
    p.add_argument("--show", action="store_true", help="camera preview windows with the aim points; q quits")
    p.add_argument("--log", default=None, help="write a JSON-lines log (one line per perception result)")
    p.add_argument("--dry-run", action="store_true", help="no power-on/stand; perception runs, commands are logged")
    p.add_argument("--no-breathe", action="store_true", help="no breathing bob")
    p.add_argument("--no-tilt", action="store_true", help="no curious head tilt")
    p.add_argument("--no-follow", action="store_true", help="never walk; only turn in place")
    p.add_argument("--no-wave", action="store_true", help="don't react to waves")
    p.add_argument("--no-point", action="store_true", help="don't look where people point")
    p.add_argument("--no-fetch", "--no-goto", dest="no_fetch", action="store_true",
                   help="never walk to where people point (no fetch game)")
    p.add_argument("--no-mirror", action="store_true", help="don't mirror head tilt / lean, don't sit with them")
    p.add_argument("--no-spin", action="store_true", help="don't spin when they turn a full circle")
    p.add_argument("--no-crossed", action="store_true", help="don't sulk when they cross their arms")
    p.add_argument("--no-point-sit", action="store_true",
                   help="don't sit when they point at the floor in front of Spot")
    p.add_argument("--no-retreat", action="store_true",
                   help="don't shake the head and step back when they come within 0.8 m")
    p.add_argument("--no-stomp", action="store_true", help="don't perk up when they stomp a foot")
    p.add_argument("--no-wide", action="store_true", help="don't play-bow when they stand with feet wide apart")
    p.add_argument("--no-bow", action="store_true", help="don't bow back when they bow")
    p.add_argument("--choreographer", action="store_true",
                   help="react with Boston Dynamics' animations through the Choreographer service (needs the "
                        "license, and the animations uploaded by the Choreographer app since the robot's last "
                        "power-on) instead of this project's body moves (body_moves.py)")
    p.add_argument("--follow-distance", type=float, default=FOLLOW_DISTANCE_M,
                   help=f"walk to keep this far from the person, nose to face (default {FOLLOW_DISTANCE_M})")
    p.add_argument("-v", "--verbose", action="store_true", help="log every perception result's target and pose")
    o = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if o.verbose else logging.INFO,
                        format="%(asctime)s %(name)-8s %(message)s", datefmt="%H:%M:%S")

    for noisy in ("bosdyn", "urllib3", "ultralytics", "LookAt"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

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

    device = pick_device(o.device)
    LOG.info("loading %s on %s, imgsz %d (one tracker per camera)", o.model, device, o.imgsz)
    models = {n: load_model(o.model) for n in CAMERAS}

    sdk = create_standard_sdk("LookAt")
    choreo_ok = False
    reactions_on = not (o.no_wave and o.no_fetch)
    if reactions_on and o.choreographer:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        try:
            from bosdyn.choreography.client.choreography import ChoreographyClient
            sdk.register_service_client(ChoreographyClient)
            choreo_ok = True
        except ImportError:
            LOG.warning("choreography client not installed: using the body moves instead "
                        "(pip install bosdyn-choreography-client==5.2.0)")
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
    LOG.info("cameras: %s%s", ", ".join(cameras), "  [DRY RUN]" if o.dry_run else "")

    jsonl = open(o.log, "a") if o.log else None
    perception = Perception(images, cameras, models, o, device)
    choreo = None
    if choreo_ok:
        from types import SimpleNamespace
        from fiducial_social.choreo import Choreo
        choreo = Choreo(robot, SimpleNamespace(dry_run=o.dry_run))
        if not choreo.license_ok:
            LOG.warning("no choreography license on this robot: using the body moves instead")
            choreo = None
        else:
            for routine in sorted(set(REACTIONS.values())):
                missing = choreo.missing_moves(routine)
                if missing:
                    LOG.warning("routine %s uses %s, which this robot doesn't list: it will be refused",
                                routine, ", ".join(missing))
    if reactions_on and choreo is None:
        choreo = BodyMoves(cmd, dry_run=o.dry_run)
        LOG.info("reactions: body moves (body_moves.py)%s", "" if o.choreographer else
                 "; --choreographer for the BD animations")
    looker = Looker(cmd, o, jsonl, perception, choreo)
    looker._event("session_start", confidence=o.confidence, dry_run=o.dry_run, model=o.model, device=device,
                  imgsz=o.imgsz, hz=o.hz)

    with LeaseKeepAlive(lease, must_acquire=True, return_at_exit=True):
        try:
            if not o.dry_run:
                LOG.info("powering on"); robot.power_on(timeout_sec=20)
                LOG.info("standing up"); blocking_stand(cmd, timeout_sec=10)
            time.sleep(1.0)
            perception.start()
            LOG.info("looking for people (%s). Ctrl-C to stop.",
                     "turns in place only" if o.no_follow else f"follows beyond {o.follow_distance:.1f} m")
            period = 1.0 / o.hz
            while True:
                t0 = time.time()
                if perception.error is not None:
                    raise RuntimeError(f"perception thread stopped: {perception.error}")
                if not looker.step(t0):
                    break
                time.sleep(max(0.0, period - (time.time() - t0)))
        except KeyboardInterrupt:
            print()
        except Exception:  # noqa: BLE001
            LOG.exception("look loop failed")
        finally:
            perception.shutdown()
            steps = []
            if not o.dry_run:
                steps += [lambda: cmd.robot_command(RobotCommandBuilder.synchro_stand_command()),
                          lambda: blocking_sit(cmd, timeout_sec=10),
                          lambda: robot.power_off(cut_immediately=False, timeout_sec=20)]
            for step in steps:
                try:
                    step(); time.sleep(0.5)
                except Exception as e:  # noqa: BLE001
                    LOG.warning("shutdown step refused: %s", e)
            looker._event("session_end")
            if jsonl:
                jsonl.close()
            if o.show:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
