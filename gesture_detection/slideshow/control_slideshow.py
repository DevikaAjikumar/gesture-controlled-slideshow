import argparse
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model_config import (  # noqa: E402
    BUFFER_SIZE,
    CLASS_TO_EVENT,
    LIVE_COOLDOWN_FRAMES,
    EventDebouncer,
    decide_event,
    has_motion,
    load_trained_model,
    should_predict,
)
from preprocess import process_dataframe_segment  # noqa: E402
from ss26_gesture_ml_core.losses import CrossEntropySoftmax  # noqa: E402

args = argparse.ArgumentParser()
args.add_argument(
    "--debug", action="store_true",
    help="Print the raw top prediction for every window, even ones that don't "
         "clear the confidence threshold - useful for diagnosing false positives "
         "or figuring out why a real gesture isn't being recognized.",
)
args = args.parse_args()

print("========================================")
print("  M3: LIVE REVEAL.JS SLIDESHOW CONTROL")
print("========================================\n")

SERVER_URL = "http://127.0.0.1:8800/event"
_debug_softmax = CrossEntropySoftmax()

print("Loading Neural Network...")
model = load_trained_model()

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
cap = cv2.VideoCapture(0)

frame_buffer = []
cooldown_counter = 0
debouncer = EventDebouncer()
status_text = "Warming up..."
status_color = (200, 200, 200)

print("Webcam active. Waiting for gestures... (press 'q' to quit, or Ctrl+C)")

try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Keep the AI-facing frame unflipped - it must match training data exactly.
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb_frame)

        # Draw the skeleton onto the unflipped frame (only for display - the
        # model already consumed rgb_frame above) so it stays correctly
        # oriented after the mirror flip below.
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style(),
            )

        # Mirror only the frame shown to the human operator.
        display_frame = cv2.flip(frame, 1)

        if cooldown_counter > 0:
            cooldown_counter -= 1
            cv2.putText(display_frame, "COOLDOWN", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        elif results.pose_landmarks:
            row_data = {}
            for idx, landmark in enumerate(results.pose_landmarks.landmark):
                name = mp_pose.PoseLandmark(idx).name.lower()
                row_data[f"{name}_x"] = landmark.x
                row_data[f"{name}_y"] = landmark.y
                row_data[f"{name}_z"] = landmark.z
                # "_confidence" matches training-time column naming (see
                # process_videos/helpers/data_to_csv.py) and the official exam CSV
                # format - MediaPipe's landmark.visibility is that same value.
                row_data[f"{name}_confidence"] = landmark.visibility

            frame_buffer.append(row_data)
            if len(frame_buffer) > BUFFER_SIZE:
                frame_buffer.pop(0)

            if len(frame_buffer) == BUFFER_SIZE:
                df_window = pd.DataFrame(frame_buffer)

                if not should_predict(df_window):
                    gesture_name, confidence = "idle", 1.0
                    if args.debug:
                        left_vis = df_window["left_wrist_confidence"].mean()
                        right_vis = df_window["right_wrist_confidence"].mean()
                        reason = "no motion" if not has_motion(df_window) else "low wrist visibility"
                        print(
                            f"[debug] {reason} (left_wrist_vis={left_vis:.2f}, "
                            f"right_wrist_vis={right_vis:.2f}) -> idle"
                        )
                else:
                    features = process_dataframe_segment(df_window)
                    if features is None:
                        gesture_name, confidence = "idle", 0.0
                        if args.debug:
                            print("[debug] preprocessing returned no features -> idle")
                    else:
                        logits = model.forward(features.reshape(1, -1))
                        gesture_name, confidence = decide_event(logits)
                        if args.debug:
                            probabilities = _debug_softmax.forward(logits)[0]
                            raw_top = int(np.argmax(probabilities))
                            breakdown = ", ".join(
                                f"{CLASS_TO_EVENT[i]}={probabilities[i] * 100:.1f}%"
                                for i in range(len(CLASS_TO_EVENT))
                            )
                            print(
                                f"[debug] raw top: {CLASS_TO_EVENT[raw_top]} "
                                f"({probabilities[raw_top] * 100:.1f}%) | {breakdown} "
                                f"-> gated result: {gesture_name}"
                            )

                confirmed_gesture = debouncer.observe(gesture_name)
                if args.debug and gesture_name != "idle" and confirmed_gesture is None:
                    print(
                        f"[debug] {gesture_name} streak {debouncer.streak_count}/"
                        f"{debouncer.required_hits} - waiting for confirmation"
                    )

                if gesture_name == "idle":
                    status_text, status_color = "IDLE", (0, 200, 0)
                else:
                    status_text = f"{gesture_name.upper()} {confidence * 100:.0f}%"
                    status_color = (0, 200, 0) if confirmed_gesture is not None else (0, 200, 255)

                if confirmed_gesture is not None:
                    print(f"Prediction: {confirmed_gesture.upper()} ({confidence * 100:.1f}%)")

                    try:
                        requests.post(SERVER_URL, json={"command": confirmed_gesture}, timeout=1.0)
                    except Exception as e:
                        print(f"Could not reach server: {e}")

                    cooldown_counter = LIVE_COOLDOWN_FRAMES
                    frame_buffer.clear()

        elif not results.pose_landmarks:
            status_text, status_color = "No person detected", (0, 0, 255)

        cv2.putText(
            display_frame, status_text, (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2,
        )
        cv2.imshow("M3: Live Gesture Control", display_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
except KeyboardInterrupt:
    print("\nStopped with Ctrl+C.")
finally:
    cap.release()
    cv2.destroyAllWindows()
