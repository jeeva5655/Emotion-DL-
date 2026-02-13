import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
from src.predict import predict_emotion
import ctypes
import numpy as np
from datetime import datetime


def get_screen_size():
    """Return (width, height) of the primary screen. Works on Windows and falls
    back to tkinter if ctypes call isn't available."""
    try:
        user32 = ctypes.windll.user32
        # Make the process DPI aware so GetSystemMetrics returns real pixels
        try:
            if hasattr(user32, 'SetProcessDPIAware'):
                user32.SetProcessDPIAware()
        except Exception:
            pass
        return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    except Exception:
        try:
            import tkinter as tk
            root = tk.Tk()
            w = root.winfo_screenwidth()
            h = root.winfo_screenheight()
            root.destroy()
            return w, h
        except Exception:
            return 800, 600


def main():
    cap = cv2.VideoCapture(0)

    # Try common camera resolutions (choose the first accepted by the camera).
    screen_w, screen_h = get_screen_size()
    def try_set_resolutions(cap, candidates):
        for w,h in candidates:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            # read back to see what the camera accepted
            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if actual_w == w and actual_h == h:
                return actual_w, actual_h
        # fallback: return the current capture size
        return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    preferred = [(1920,1080), (1280,720), (854,480), (640,480)]
    cam_w, cam_h = try_set_resolutions(cap, preferred)

    win_name = "Emotion Detection"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    # Force the window to the screen size and set fullscreen property.
    # resizeWindow helps when OpenCV doesn't expand the window automatically.
    try:
        cv2.resizeWindow(win_name, screen_w, screen_h)
    except Exception:
        pass
    cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def letterbox(frame, target_w, target_h, color=(64,64,64)):
        fh, fw = frame.shape[:2]
        scale = min(target_w / fw, target_h / fh)
        new_w, new_h = int(fw * scale), int(fh * scale)
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((target_h, target_w, 3), color, dtype=np.uint8)
        x_off = (target_w - new_w) // 2
        y_off = (target_h - new_h) // 2
        canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized
        return canvas

    # prepare recording/capture state
    recording = False
    video_writer = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # run prediction / draw boxes on the native frame
        frame = predict_emotion(frame)

        # letterbox the frame to preserve aspect ratio and center it on screen
        try:
            frame_display = letterbox(frame, screen_w, screen_h)
        except Exception:
            frame_display = cv2.resize(frame, (screen_w, screen_h), interpolation=cv2.INTER_LINEAR)

        # overlay small instructions
        instr = "Press 'c' to capture photo | 'r' start/stop recording | 'q' quit"
        cv2.putText(frame_display, instr, (10, screen_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220,220,220), 2)

        # handle recording state
        if recording and video_writer is not None:
            # show red REC indicator
            cv2.putText(frame_display, "REC", (screen_w - 100, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3)
            try:
                video_writer.write(frame_display)
            except Exception:
                pass

        cv2.imshow(win_name, frame_display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            # capture photo
            save_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'captures'))
            os.makedirs(save_dir, exist_ok=True)
            fname = datetime.now().strftime('capture_%Y%m%d_%H%M%S.jpg')
            save_path = os.path.join(save_dir, fname)
            cv2.imwrite(save_path, frame_display)
        elif key == ord('r'):
            # toggle recording
            if not recording:
                rec_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'recordings'))
                os.makedirs(rec_dir, exist_ok=True)
                fname = datetime.now().strftime('recording_%Y%m%d_%H%M%S.avi')
                rec_path = os.path.join(rec_dir, fname)
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                video_writer = cv2.VideoWriter(rec_path, fourcc, 20.0, (screen_w, screen_h))
                recording = True
            else:
                # stop recording
                try:
                    video_writer.release()
                except Exception:
                    pass
                video_writer = None
                recording = False

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
