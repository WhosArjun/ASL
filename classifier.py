import math
from utils import get_finger_states, angle_between


def classify_asl(landmarks):
    lm = landmarks
    fs = get_finger_states(lm)
    thumb, index, middle, ring, pinky = fs

    hand_h = abs(lm[0].y - lm[9].y) + 1e-6

    def dist(a, b):
        return math.hypot(lm[a].x - lm[b].x, lm[a].y - lm[b].y) / hand_h

    index_angle  = angle_between(lm[5],  lm[6],  lm[8])
    middle_angle = angle_between(lm[9],  lm[10], lm[12])
    ring_angle   = angle_between(lm[13], lm[14], lm[16])
    pinky_angle  = angle_between(lm[17], lm[18], lm[20])

    all_curled = index_angle < 90 and middle_angle < 90 and ring_angle < 90 and pinky_angle < 90

    if fs == [0, 0, 0, 0, 0]:
        return 'A'
    if fs == [0, 1, 1, 1, 1]:
        return 'B'
    if (60 < index_angle < 140 and 60 < middle_angle < 140 and
            60 < ring_angle < 140 and 60 < pinky_angle < 140 and thumb == 0):
        return 'C'
    if index == 1 and middle == 0 and ring == 0 and pinky == 0 and thumb == 1:
        if dist(4, 12) < 0.35:
            return 'D'
    if all_curled and thumb == 0 and dist(4, 8) < 0.3:
        return 'E'
    if middle == 1 and ring == 1 and pinky == 1 and dist(4, 8) < 0.3 and index == 0:
        return 'F'
    if index == 1 and middle == 0 and ring == 0 and pinky == 0:
        dx = abs(lm[8].x - lm[5].x)
        dy = abs(lm[8].y - lm[5].y)
        if dx > dy * 1.2:
            return 'G'
    if index == 1 and middle == 1 and ring == 0 and pinky == 0:
        dx = abs(lm[8].x - lm[5].x)
        dy = abs(lm[8].y - lm[5].y)
        if dx > dy:
            return 'H'
    if fs == [0, 0, 0, 0, 1]:
        return 'I'
    if index == 1 and middle == 1 and ring == 0 and pinky == 0 and thumb == 1:
        if dist(4, 12) < 0.4:
            return 'K'
    if fs == [1, 1, 0, 0, 0]:
        return 'L'
    if (index_angle < 80 and middle_angle < 80 and ring_angle < 80 and
            pinky == 0 and thumb == 0):
        if dist(4, 8) < 0.5 and dist(4, 12) < 0.5:
            return 'M'
    if (index_angle < 80 and middle_angle < 80 and ring == 0 and
            pinky == 0 and thumb == 0):
        return 'N'
    if dist(4, 8) < 0.3 and all_curled:
        return 'O'
    if index == 1 and middle == 1 and ring == 0 and pinky == 0 and thumb == 0:
        if dist(8, 12) < 0.25:
            return 'R'
    if all_curled and thumb == 1 and dist(4, 8) < 0.4:
        return 'S'
    if index_angle < 80 and middle_angle < 80 and ring == 0 and pinky == 0 and thumb == 1:
        if dist(4, 6) < 0.35:
            return 'T'
    if index == 1 and middle == 1 and ring == 0 and pinky == 0 and thumb == 0:
        if dist(8, 12) < 0.25:
            return 'U'
    if index == 1 and middle == 1 and ring == 0 and pinky == 0 and thumb == 0:
        return 'V'
    if fs == [0, 1, 1, 1, 0]:
        return 'W'
    if (80 < index_angle < 130 and middle == 0 and ring == 0 and
            pinky == 0 and thumb == 0):
        return 'X'
    if fs == [1, 0, 0, 0, 1]:
        return 'Y'
    if index == 1 and middle == 0 and ring == 0 and pinky == 0 and thumb == 0:
        return 'Z'

    return None