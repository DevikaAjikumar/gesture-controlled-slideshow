import cv2
import mediapipe as mp
from helpers import data_to_csv as dtc
import time
import os

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_pose = mp.solutions.pose

# ===========================================================
# ======================= SETTINGS ==========================
show_video = False  # keep off, otherwise 6 video windows pop up one after another
flip_image = False

# all 6 training videos
videos_to_process = [
    "Devika_Rotate.mp4",
    "Devika_Left.mp4",
    "Devika_Right.mp4",
    "Anwin_Rotate.mp4",
    "Anwin_Left.mp4",
    "Anwin_Right.mp4"
]
# ===========================================================

for video_name in videos_to_process:
    print(f"Processing {video_name}...")
    
    # Set up the paths automatically
    video_path = f"../demo_data/{video_name}"
    # Creates a unique CSV name based on the video name, e.g., "csv_Devika_Rotate.csv"
    result_csv_filename = f"../demo_data/csv_results/csv_{video_name.replace('.mp4', '')}.csv"
    
    cap = cv2.VideoCapture(video_path)
    csv_writer = dtc.CSVDataWriter()
    success = True
    
    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened() and success:
            success, image = cap.read()
            if not success:
                break
            if flip_image:
                image = cv2.flip(image, 1)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = pose.process(image)

            # process data
            csv_writer.read_data(data=results.pose_landmarks, timestamp=cap.get(cv2.CAP_PROP_POS_MSEC))

    csv_writer.to_csv(result_csv_filename)
    cap.release()
    print(f"Done! Saved to {result_csv_filename}")

print("\nAll 6 videos have been converted to CSVs!")