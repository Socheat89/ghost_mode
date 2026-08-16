# Ghost / Invisibility Mode

A real-time Python webcam effect built with OpenCV and MediaPipe. Pinch your
thumb and index finger to toggle Ghost Mode: the app replaces the live scene
with a clean captured background and renders only a neon hand skeleton.

## Features

- MediaPipe Hands tracking with a custom neon skeleton
- Distance-normalized thumb/index pinch gesture with hysteresis
- MediaPipe Selfie Segmentation and an optional feathered matte mode
- Shadow-free **Clean Background** mode (the default)
- FPS, pinch, and status HUD
- Three-second background-capture countdown

## Requirements

- Python 3.10 or newer
- A webcam

## Install

```powershell
git clone https://github.com/Socheat89/ghost_mode.git
cd ghost_mode
python -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install opencv-python mediapipe numpy
```

If you prefer not to create a virtual environment, install the packages with:

```powershell
python -m pip install opencv-python mediapipe numpy
```

## Run

```powershell
python .\ghost_mode.py
```

To choose a different camera or requested capture resolution:

```powershell
python .\ghost_mode.py --camera 1 --width 1280 --height 720
```

## How to use

1. Run the program and keep the camera fixed.
2. Press `B`, then move completely out of view. The app captures a clean
   background after a three-second countdown.
3. Move back into view.
4. Touch your thumb and index finger together to toggle Ghost Mode.

When `GHOST MODE: ON — CLEAN BG` is visible, the app displays the saved clean
background for the full frame and draws the detected hand skeleton over it.
This removes the person **and their real-world shadow**.

## Controls

| Key / gesture | Action |
| --- | --- |
| Thumb + index pinch | Toggle Ghost Mode |
| `B` | Start a three-second clean-background capture |
| `G` | Toggle Ghost Mode from the keyboard |
| `M` | Switch between Clean Background and segmented-matte modes |
| `Q` or `Esc` | Quit |

## Tips

- Capture the background again with `B` whenever lighting or the camera
  position changes.
- Clean Background mode is recommended: it removes shadows completely.
- Use `M` only if you want to preserve current-frame background changes; the
  segmented-matte mode can leave real-world shadows behind.
