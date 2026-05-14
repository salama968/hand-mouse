import os
import time
import urllib.request
from collections import deque
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
import ctypes
import pyautogui
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ---- Config ----
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
TARGET_FPS = 30

VIRTUAL_BOX_SIZE = 300  # pixels
SMOOTHING_K = 6.0

CLICK_DISTANCE_NORM = 0.04  # normalized distance threshold
CLICK_COOLDOWN_MS = 350

SCROLL_DISTANCE_NORM = 0.06
SCROLL_PINKY_DISTANCE_NORM = 0.05
SCROLL_MIN_DELTA_PX = 2
SCROLL_STEP = 40
SCROLL_GAIN = 1.8

DRAG_DISTANCE_NORM = 0.04
DRAG_HOLD_MS = 200

PRECISION_LOW_SPEED = 25.0
PRECISION_SLOW_SCALE = 0.5
PRECISION_FAST_SCALE = 1.3

SWIPE_THRESHOLD_PX = 120
SWIPE_MAX_MS = 800
SWIPE_COOLDOWN_MS = 800

SHOW_DEBUG = True

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
    "float16/1/hand_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")


@dataclass
class ScreenSize:
    width: int
    height: int


user32 = ctypes.windll.user32
SCREEN = ScreenSize(user32.GetSystemMetrics(0), user32.GetSystemMetrics(1))


def set_cursor(x: int, y: int) -> None:
    user32.SetCursorPos(int(x), int(y))


def left_click() -> None:
    user32.mouse_event(0x0002, 0, 0, 0, 0)
    user32.mouse_event(0x0004, 0, 0, 0, 0)


def clamp(value: float, min_v: float, max_v: float) -> float:
    return max(min_v, min(max_v, value))


def normalized_distance(a, b) -> float:
    return float(np.linalg.norm(np.array(a) - np.array(b)))


def is_index_up(landmarks) -> bool:
    return landmarks[8].y < landmarks[6].y


def is_middle_up(landmarks) -> bool:
    return landmarks[12].y < landmarks[10].y


def is_ring_up(landmarks) -> bool:
    return landmarks[16].y < landmarks[14].y


def is_pinky_up(landmarks) -> bool:
    return landmarks[20].y < landmarks[18].y


def is_thumb_up(landmarks, handedness: str | None) -> bool:
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    if handedness == "Left":
        return thumb_tip.x > thumb_ip.x
    return thumb_tip.x < thumb_ip.x


def ensure_model() -> None:
    if not os.path.exists(MODEL_PATH):
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def draw_landmarks(frame, landmarks) -> None:
    h, w = frame.shape[:2]
    for lm in landmarks:
        cx = int(lm.x * w)
        cy = int(lm.y * h)
        cv2.circle(frame, (cx, cy), 3, (0, 255, 0), -1)


def main() -> None:
    ensure_model()

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

    last_click_time = 0.0
    last_swipe_time = 0.0
    drag_active = False
    drag_start_ms: float | None = None
    prev_scroll_y: float | None = None
    scroll_accum = 0.0
    prev_target: np.ndarray | None = None
    swipe_x_history: deque[tuple[float, float]] = deque()
    prev_cursor = np.array([SCREEN.width / 2, SCREEN.height / 2], dtype=np.float32)

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
        running_mode=vision.RunningMode.VIDEO,
    )

    landmarker = vision.HandLandmarker.create_from_options(options)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            results = landmarker.detect_for_video(mp_image, int(time.time() * 1000))

            if results.hand_landmarks:
                landmarks = results.hand_landmarks[0]
                handedness = None
                if results.handedness:
                    handedness = results.handedness[0][0].category_name

                # Virtual box centered in frame
                h, w = frame.shape[:2]
                box_left = (w - VIRTUAL_BOX_SIZE) // 2
                box_top = (h - VIRTUAL_BOX_SIZE) // 2
                box_right = box_left + VIRTUAL_BOX_SIZE
                box_bottom = box_top + VIRTUAL_BOX_SIZE

                index_tip = landmarks[8]
                ix = clamp(index_tip.x * w, box_left, box_right)
                iy = clamp(index_tip.y * h, box_top, box_bottom)

                # Map box space to screen space
                norm_x = (ix - box_left) / VIRTUAL_BOX_SIZE
                norm_y = (iy - box_top) / VIRTUAL_BOX_SIZE
                target = np.array([
                    norm_x * SCREEN.width,
                    norm_y * SCREEN.height,
                ], dtype=np.float32)

                index_up = is_index_up(landmarks)
                middle_up = is_middle_up(landmarks)
                ring_up = is_ring_up(landmarks)
                pinky_up = is_pinky_up(landmarks)
                thumb_up = is_thumb_up(landmarks, handedness)

                pinch_dist = normalized_distance(
                    (landmarks[4].x, landmarks[4].y),
                    (landmarks[8].x, landmarks[8].y),
                )
                two_finger_dist = normalized_distance(
                    (landmarks[8].x, landmarks[8].y),
                    (landmarks[12].x, landmarks[12].y),
                )

                now_ms = time.time() * 1000.0

                # Drag and drop (pinch hold)
                if pinch_dist < DRAG_DISTANCE_NORM:
                    if drag_start_ms is None:
                        drag_start_ms = now_ms
                    elif not drag_active and now_ms - drag_start_ms > DRAG_HOLD_MS:
                        pyautogui.mouseDown()
                        drag_active = True
                else:
                    drag_start_ms = None
                    if drag_active:
                        pyautogui.mouseUp()
                        drag_active = False

                open_palm = index_up and middle_up and ring_up and pinky_up

                # Alt+Tab swipe (open palm horizontal swipe)
                open_palm_swipe = open_palm and pinky_pinch_dist > SCROLL_PINKY_DISTANCE_NORM
                if open_palm_swipe:
                    wrist_x = landmarks[0].x * w
                    swipe_x_history.append((now_ms, wrist_x))
                    while swipe_x_history and now_ms - swipe_x_history[0][0] > SWIPE_MAX_MS:
                        swipe_x_history.popleft()

                    if len(swipe_x_history) >= 2:
                        delta_x = swipe_x_history[-1][1] - swipe_x_history[0][1]
                        if abs(delta_x) > SWIPE_THRESHOLD_PX and now_ms - last_swipe_time > SWIPE_COOLDOWN_MS:
                            if delta_x > 0:
                                pyautogui.hotkey("alt", "tab")
                            else:
                                pyautogui.hotkey("alt", "shift", "tab")
                            last_swipe_time = now_ms
                            swipe_x_history.clear()
                else:
                    swipe_x_history.clear()

                # Precision mode (middle, ring, pinky folded)
                precision_mode = not middle_up and not ring_up and not pinky_up
                if prev_target is None:
                    speed = 0.0
                else:
                    speed = float(np.linalg.norm(target - prev_target))
                prev_target = target

                if precision_mode:
                    if speed < PRECISION_LOW_SPEED:
                        target = prev_cursor + (target - prev_cursor) * PRECISION_SLOW_SCALE
                    else:
                        target = prev_cursor + (target - prev_cursor) * PRECISION_FAST_SCALE

                pinky_pinch_dist = normalized_distance(
                    (landmarks[4].x, landmarks[4].y),
                    (landmarks[20].x, landmarks[20].y),
                )

                # Scroll (thumb + pinky pinch, not open palm)
                scroll_mode = pinky_pinch_dist < SCROLL_PINKY_DISTANCE_NORM and not open_palm
                if scroll_mode:
                    current_y = landmarks[12].y * h
                    if prev_scroll_y is not None:
                        dy = (current_y - prev_scroll_y) * SCROLL_GAIN
                        scroll_accum += dy
                        if abs(scroll_accum) >= SCROLL_MIN_DELTA_PX:
                            steps = int(scroll_accum / SCROLL_MIN_DELTA_PX)
                            pyautogui.scroll(-steps * SCROLL_STEP)
                            scroll_accum -= steps * SCROLL_MIN_DELTA_PX
                    prev_scroll_y = current_y
                else:
                    prev_scroll_y = None
                    scroll_accum = 0.0

                # Exponential smoothing + movement (skip cursor move while scrolling)
                if not scroll_mode or drag_active:
                    prev_cursor = prev_cursor + (target - prev_cursor) / SMOOTHING_K
                    set_cursor(prev_cursor[0], prev_cursor[1])

                # Click (index + middle close, ring and pinky down)
                click_mode = index_up and middle_up and not ring_up and not pinky_up
                if click_mode and two_finger_dist < CLICK_DISTANCE_NORM and not drag_active and not scroll_mode:
                    if now_ms - last_click_time > CLICK_COOLDOWN_MS:
                        left_click()
                        last_click_time = now_ms

                if SHOW_DEBUG:
                    cv2.rectangle(frame, (box_left, box_top), (box_right, box_bottom), (0, 255, 0), 2)
                    draw_landmarks(frame, landmarks)
                    cv2.putText(
                        frame,
                        f"2f={two_finger_dist:.3f} pinch={pinch_dist:.3f}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                    )

            if SHOW_DEBUG:
                cv2.imshow("Hand Mouse", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        landmarker.close()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
