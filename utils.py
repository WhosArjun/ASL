import math
import numpy as np


def get_finger_states(landmarks):
    tips  = [4, 8, 12, 16, 20]
    bases = [2, 5,  9, 13, 17]
    states = []

    thumb_tip  = landmarks[4]
    thumb_base = landmarks[2]
    wrist      = landmarks[0]
    hand_side  = landmarks[5].x - wrist.x
    if hand_side > 0:
        states.append(1 if thumb_tip.x > thumb_base.x else 0)
    else:
        states.append(1 if thumb_tip.x < thumb_base.x else 0)

    for i in range(1, 5):
        tip_y  = landmarks[tips[i]].y
        base_y = landmarks[bases[i]].y
        states.append(1 if tip_y < base_y - 0.02 else 0)

    return states


def angle_between(a, b, c):
    ab = np.array([a.x - b.x, a.y - b.y])
    cb = np.array([c.x - b.x, c.y - b.y])
    cos_angle = np.dot(ab, cb) / (np.linalg.norm(ab) * np.linalg.norm(cb) + 1e-6)
    return math.degrees(math.acos(np.clip(cos_angle, -1, 1)))