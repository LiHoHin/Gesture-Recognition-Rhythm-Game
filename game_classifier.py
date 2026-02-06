"""
Simple Rock-Paper-Scissors classifier using MediaPipe hand landmarks.
Functions:
 - classify(hand_landmarks, image_w, image_h) -> 'rock'|'paper'|'scissors'|'unknown'

This uses landmark tips and pip joints to detect which fingers are up.
"""
from typing import Optional

FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_PIPS = [2, 6, 10, 14, 18]

def _landmark_to_xy(lm, w, h):
    return int(lm.x * w), int(lm.y * h)

def classify(hand_landmarks, image_w: int, image_h: int) -> Optional[str]:
    """Classify a single hand as 'rock', 'paper', 'scissors', or None for unknown.

    hand_landmarks: a mediapipe.framework.formats.landmark_pb2.NormalizedLandmarkList
    image_w/image_h: used to convert normalized coords when needed (thumb uses x-direction).
    """
    if not hand_landmarks:
        return None

    lm = hand_landmarks.landmark

    # Determine finger up/down by comparing tip y to pip y (for index->pinky).
    fingers_up = []
    for tip_idx, pip_idx in zip(FINGER_TIPS, FINGER_PIPS):
        tip = lm[tip_idx]
        pip = lm[pip_idx]
        # For fingers (except thumb) lower y means finger is up (image origin top-left)
        fingers_up.append(tip.y < pip.y)

    # Thumb: use x coordinate relative to the IP joint (index 0 is wrist side)
    # For right vs left hand this can flip; use simple heuristic comparing tip.x and pip.x
    thumb_tip = lm[4]
    thumb_ip = lm[2]
    thumb_up = thumb_tip.x > thumb_ip.x if (thumb_tip.x - thumb_ip.x) > 0.02 else False
    # Replace thumb detection
    fingers_up[0] = thumb_up

    # fingers_up order: [thumb, index, middle, ring, pinky]
    thumb_b, idx_b, mid_b, ring_b, pink_b = fingers_up

    # Detect paper: all fingers up
    if all(fingers_up):
        return 'paper'

    # Detect rock: no fingers up (all False)
    if not any(fingers_up):
        return 'rock'

    # Detect scissors: index and middle up, others down
    if idx_b and mid_b and not ring_b and not pink_b:
        return 'scissors'

    # Fallback: unknown
    return None

if __name__ == '__main__':
    print('rps_classifier: module with classify(hand_landmarks, w, h)')
