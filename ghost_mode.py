"""Realtime Ghost / Invisibility Mode using OpenCV and MediaPipe.

Install:
    python -m pip install opencv-python mediapipe numpy

Run this program while the camera sees an empty scene if possible.  The first
camera frame is used as the background. Press B, then step out of frame; a
new clean background is captured automatically after a three-second countdown.

Controls:
    Pinch thumb + index finger : toggle Ghost Mode
    B                          : begin a 3-second background capture countdown
    G                          : toggle Ghost Mode (keyboard fallback)
    M                          : switch clean-background / segmented-matte mode
    Q / Esc                    : quit
"""

from __future__ import annotations

import argparse
import time
from typing import Iterable, Optional, Sequence

import cv2
import mediapipe as mp
import numpy as np

PINCH_ON_RATIO = 0.36
PINCH_OFF_RATIO = 0.48  
TOGGLE_COOLDOWN_SECONDS = 0.45
SEGMENTATION_THRESHOLD = 0.30
MASK_TEMPORAL_WEIGHT = 0.45
MASK_FEATHER_SIGMA = 6.0
BACKGROUND_DIFF_THRESHOLD = 18
BACKGROUND_CAPTURE_DELAY_SECONDS = 3.0

CYAN = (255, 255, 0)  # BGR
WHITE = (255, 255, 255)
PANEL = (18, 12, 10)


def landmark_distance(
    landmarks: Sequence, first_index: int, second_index: int
) -> float:
    """Return a 2D normalized landmark distance."""
    first, second = landmarks[first_index], landmarks[second_index]
    return float(np.hypot(first.x - second.x, first.y - second.y))


def pinch_ratio(landmarks: Sequence) -> float:
    """Return thumb-index distance normalized by a robust hand-size estimate.

    The palm width (index MCP to pinky MCP) is the primary scale. Wrist-to-
    middle-MCP distance is kept as a fallback, which makes the calculation
    reliable when one landmark is slightly occluded or a hand is rotated.
    """
    thumb_to_index = landmark_distance(landmarks, 4, 8)
    palm_width = landmark_distance(landmarks, 5, 17)
    palm_length = landmark_distance(landmarks, 0, 9)
    hand_scale = max(palm_width, palm_length, 1e-6)
    return thumb_to_index / hand_scale


def build_person_alpha(
    raw_mask: np.ndarray,
    previous_mask: Optional[np.ndarray],
    frame: np.ndarray,
    background: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a stable, feathered foreground alpha matte.

    MediaPipe's mask is lower resolution than a webcam image, so applying a
    hard threshold produces a stair-stepped outline. We use it as a broad,
    stable person region, then compare the current frame to the clean saved
    background to recover missing hair and clothing edges. Finally, the mask
    is padded and feathered so no dark contour survives the replacement.
    """
    current_mask = cv2.GaussianBlur(
        raw_mask.astype(np.float32), (0, 0), sigmaX=1.2, sigmaY=1.2
    )
    if previous_mask is None or previous_mask.shape != current_mask.shape:
        stable_mask = current_mask
    else:
        stable_mask = cv2.addWeighted(
            previous_mask,
            MASK_TEMPORAL_WEIGHT,
            current_mask,
            1.0 - MASK_TEMPORAL_WEIGHT,
            0.0,
        )

    binary_mask = (stable_mask > SEGMENTATION_THRESHOLD).astype(np.uint8) * 255
    cleanup_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    search_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    grow_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, cleanup_kernel)

   
    background_difference = cv2.absdiff(frame, background)
    difference_gray = cv2.cvtColor(background_difference, cv2.COLOR_BGR2GRAY)
    difference_gray = cv2.GaussianBlur(difference_gray, (0, 0), sigmaX=1.0)
    changed_pixels = (difference_gray > BACKGROUND_DIFF_THRESHOLD).astype(np.uint8) * 255
    nearby_person = cv2.dilate(binary_mask, search_kernel, iterations=1)
    edge_detail = cv2.bitwise_and(changed_pixels, nearby_person)
    binary_mask = cv2.bitwise_or(binary_mask, edge_detail)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, cleanup_kernel)
    binary_mask = cv2.dilate(binary_mask, grow_kernel, iterations=1)


    alpha = cv2.GaussianBlur(
        binary_mask.astype(np.float32) / 255.0,
        (0, 0),
        sigmaX=MASK_FEATHER_SIGMA,
        sigmaY=MASK_FEATHER_SIGMA,
    )
    return np.clip(alpha, 0.0, 1.0), stable_mask


def draw_neon_hands(
    image: np.ndarray, hand_landmarks: Iterable, connections: Iterable
) -> None:
    """Draw a custom cyan neon skeleton directly onto ``image``."""
    height, width = image.shape[:2]
    glow = np.zeros_like(image)

    for hand in hand_landmarks:
        points = [
            (int(landmark.x * width), int(landmark.y * height))
            for landmark in hand.landmark
        ]

        for start, end in connections:
            cv2.line(glow, points[start], points[end], CYAN, 8, cv2.LINE_AA)
            cv2.line(image, points[start], points[end], CYAN, 2, cv2.LINE_AA)

        for point in points:
            cv2.circle(glow, point, 7, CYAN, -1, cv2.LINE_AA)
            cv2.circle(image, point, 3, WHITE, -1, cv2.LINE_AA)
            cv2.circle(image, point, 4, CYAN, 1, cv2.LINE_AA)

    neon_halo = cv2.GaussianBlur(glow, (0, 0), sigmaX=6, sigmaY=6)
    cv2.addWeighted(image, 1.0, neon_halo, 0.75, 0, dst=image)


def draw_hud(
    image: np.ndarray,
    ghost_enabled: bool,
    fps: float,
    pinch_value: Optional[float],
    capture_seconds_left: Optional[float],
    clean_background_mode: bool,
) -> None:
    """Render the compact status panels without obscuring the camera view."""
    height, width = image.shape[:2]
    panel = image.copy()
    cv2.rectangle(panel, (12, 12), (min(width - 12, 395), 84), PANEL, -1)
    cv2.rectangle(panel, (12, height - 48), (width - 12, height - 12), PANEL, -1)
    cv2.addWeighted(panel, 0.62, image, 0.38, 0, dst=image)

    status = "ON — CLEAN BG" if ghost_enabled and clean_background_mode else "ON" if ghost_enabled else "OFF"
    status_color = CYAN if ghost_enabled else (80, 170, 255)
    cv2.putText(
        image,
        f"GHOST MODE: {status}",
        (25, 43),
        cv2.FONT_HERSHEY_DUPLEX,
        0.72,
        status_color,
        1,
        cv2.LINE_AA,
    )
    pinch_text = "--" if pinch_value is None else f"{pinch_value:.2f}"
    cv2.putText(
        image,
        f"FPS: {fps:5.1f}   PINCH: {pinch_text}",
        (25, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        WHITE,
        1,
        cv2.LINE_AA,
    )
    controls_text = (
        f"Step out: background capture in {capture_seconds_left:.1f}s"
        if capture_seconds_left is not None
        else "Pinch: toggle ghost | B: capture background | M: matte mode | Q: quit"
    )
    cv2.putText(
        image,
        controls_text,
        (25, height - 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        WHITE,
        1,
        cv2.LINE_AA,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Realtime MediaPipe Ghost Mode")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--width", type=int, default=960, help="requested camera width")
    parser.add_argument("--height", type=int, default=540, help="requested camera height")
    args = parser.parse_args()

    camera = cv2.VideoCapture(args.camera)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # use the newest frame when supported

    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    mp_hands = mp.solutions.hands
    mp_segmentation = mp.solutions.selfie_segmentation
    background: Optional[np.ndarray] = None
    ghost_enabled = False
    was_pinching = False
    last_toggle_time = -TOGGLE_COOLDOWN_SECONDS
    previous_time = time.perf_counter()
    smoothed_fps = 0.0
    previous_segmentation_mask: Optional[np.ndarray] = None
    background_capture_deadline: Optional[float] = None

    clean_background_mode = True

    cv2.namedWindow("Ghost / Invisibility Mode", cv2.WINDOW_NORMAL)

    
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=0,
        min_detection_confidence=0.55,
        min_tracking_confidence=0.55,
    ) as hands, mp_segmentation.SelfieSegmentation(model_selection=1) as segmenter:
        while True:
            grabbed, frame = camera.read()
            if not grabbed:
                break

           
            frame = cv2.flip(frame, 1)
            if background is None:
                background = frame.copy()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            hand_result = hands.process(rgb)
            segmentation_result = segmenter.process(rgb)

            detected_hands = hand_result.multi_hand_landmarks or []
            ratios = [pinch_ratio(hand.landmark) for hand in detected_hands]
            closest_ratio = min(ratios) if ratios else None

            if closest_ratio is None:
                pinching_now = False
            elif was_pinching:
                pinching_now = closest_ratio < PINCH_OFF_RATIO
            else:
                pinching_now = closest_ratio < PINCH_ON_RATIO

            now = time.perf_counter()
            if (
                background_capture_deadline is not None
                and now >= background_capture_deadline
            ):
                background = frame.copy()
                previous_segmentation_mask = None
                background_capture_deadline = None

            if pinching_now and not was_pinching and now - last_toggle_time >= TOGGLE_COOLDOWN_SECONDS:
                ghost_enabled = not ghost_enabled
                last_toggle_time = now
            was_pinching = pinching_now

            if ghost_enabled:
                if clean_background_mode:
                  
                    output = background.copy()
                else:
                    person_alpha, previous_segmentation_mask = build_person_alpha(
                        segmentation_result.segmentation_mask,
                        previous_segmentation_mask,
                        frame,
                        background,
                    )
                    alpha_3d = person_alpha[..., None]
                    output = (
                        frame.astype(np.float32) * (1.0 - alpha_3d)
                        + background.astype(np.float32) * alpha_3d
                    ).astype(np.uint8)
            else:
                output = frame.copy()

          
            draw_neon_hands(output, detected_hands, mp_hands.HAND_CONNECTIONS)

            frame_time = max(now - previous_time, 1e-6)
            previous_time = now
            instantaneous_fps = 1.0 / frame_time
            smoothed_fps = (
                instantaneous_fps if smoothed_fps == 0.0 else 0.9 * smoothed_fps + 0.1 * instantaneous_fps
            )
            countdown_left = (
                max(0.0, background_capture_deadline - now)
                if background_capture_deadline is not None
                else None
            )
            draw_hud(
                output,
                ghost_enabled,
                smoothed_fps,
                closest_ratio,
                countdown_left,
                clean_background_mode,
            )

            cv2.imshow("Ghost / Invisibility Mode", output)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("b"):
                background_capture_deadline = time.perf_counter() + BACKGROUND_CAPTURE_DELAY_SECONDS
            elif key == ord("g"):
                ghost_enabled = not ghost_enabled
            elif key == ord("m"):
                clean_background_mode = not clean_background_mode
                previous_segmentation_mask = None

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
