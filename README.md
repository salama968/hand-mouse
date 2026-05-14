# Hand Mouse

Camera-based hand tracking to control the Windows cursor.

## Setup

1. Create and activate a Python 3.10+ environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run:
   ```bash
   python main.py
   ```

## Controls

- Move: index finger up only.
- Click: index + middle fingertips close, ring + pinky down.
- Scroll: index + middle fingertips close, ring + pinky up; move hand up/down.
- Drag: pinch thumb + index for >200ms, keep holding to drag; release to drop.
- Precision mode: fold middle, ring, pinky to slow or speed motion based on hand velocity.
- App switch: open palm swipe left/right to trigger Alt+Tab.

## Notes

- Press `q` to quit.
- Adjust settings near the top of `main.py` for smoothing and box size.
- The first run downloads a MediaPipe hand model into the project folder.
