import os
import re

import cv2
import numpy as np
import pandas as pd

from process_videos.helpers.video_to_dataframe import video_to_dataframe


# ==========================================
# 1. CONFIGURATION
# ==========================================

TARGET_FRAMES = 30

LANDMARKS_TO_DROP = [
    "hip", "knee", "ankle", "heel", "foot_index",
    "eye", "ear",
    "pinky", "index", "thumb"
]

SMOOTHING_WINDOW = 10
EPS = 1e-9

LABEL_MAP = {
    "idle": 0,
    "left": 1,
    "right": 2,
    "rotate": 3,
}


# ==========================================
# 2. HELPERS FOR ANNOTATIONS / VIDEO META
# ==========================================

def parse_annotation_file(annotation_path):
    """
    Parses annotation files like:

    Begin Time - ss.msec    End Time - ss.msec    Duration - ss.msec    default gesture
    1.55    2.76    1.21    Left
    5.23    6.42    1.19    Left
    ...

    Returns:
        list of dicts: [{"start": float, "end": float, "label_text": str}, ...]
    """
    segments = []

    with open(annotation_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Skip headers
        lower = line.lower()
        if "begin time" in lower or "default gesture" in lower:
            continue

        # Split on whitespace
        parts = re.split(r"\s+", line)
        if len(parts) < 3:
            continue

        try:
            # We exported pure ms, so we divide by 1000 to get seconds
            start_time = float(parts[0]) / 1000.0
            end_time = float(parts[1]) / 1000.0
            label_text = parts[2].lower()
        except ValueError:
            continue

        segments.append({
            "start": start_time,
            "end": end_time,
            "label_text": label_text
        })

    return segments


def label_to_id(label_text):
    label_text = label_text.lower().strip()

    for key, value in LABEL_MAP.items():
        if key in label_text:
            return value

    raise ValueError(f"Unknown gesture label in annotation: {label_text}")


def get_video_fps(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    if fps <= 0:
        raise ValueError(f"Could not read FPS from video: {video_path}")

    return fps


def get_video_frame_count(video_path):
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return frame_count


# ==========================================
# 3. FEATURE PIPELINE
# ==========================================

def standardize_frame_count(df, target_frames=30):
    """
    Resample each gesture segment to a fixed number of frames.
    """
    if len(df) < 2:
        return df.copy()

    current_indices = np.arange(len(df))
    new_indices = np.linspace(0, len(df) - 1, target_frames)

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    resampled_dict = {
        col: np.interp(new_indices, current_indices, df[col].values)
        for col in numeric_cols
    }

    df_resampled = pd.DataFrame(resampled_dict)

    for col in df.columns:
        if col not in numeric_cols:
            df_resampled[col] = df[col].iloc[0]

    return df_resampled


def calculate_elbow_angles(df):
    """
    Add left/right elbow angles.
    """
    def get_angle(ax, ay, bx, by, cx, cy):
        ba_x, ba_y = ax - bx, ay - by
        bc_x, bc_y = cx - bx, cy - by
        dot = ba_x * bc_x + ba_y * bc_y
        mag_ba = np.sqrt(ba_x ** 2 + ba_y ** 2)
        mag_bc = np.sqrt(bc_x ** 2 + bc_y ** 2)
        denominator = (mag_ba * mag_bc) + EPS
        return np.degrees(np.arccos(np.clip(dot / denominator, -1.0, 1.0)))

    df_ang = df.copy()

    df_ang["left_elbow_angle"] = get_angle(
        df_ang["left_shoulder_x"], df_ang["left_shoulder_y"],
        df_ang["left_elbow_x"], df_ang["left_elbow_y"],
        df_ang["left_wrist_x"], df_ang["left_wrist_y"]
    )

    df_ang["right_elbow_angle"] = get_angle(
        df_ang["right_shoulder_x"], df_ang["right_shoulder_y"],
        df_ang["right_elbow_x"], df_ang["right_elbow_y"],
        df_ang["right_wrist_x"], df_ang["right_wrist_y"]
    )

    return df_ang


def _curvature_ratio(series):
    """log((total path length) / (net displacement)) for a 1D or 2D signal
    over the window - near 0 for a straight/monotonic path, larger for one
    that curves or oscillates and ends up back near where it started."""
    values = series.to_numpy(dtype=float) if hasattr(series, "to_numpy") else np.asarray(series, dtype=float)
    if values.ndim == 1:
        path_length = np.sum(np.abs(np.diff(values)))
        net_change = np.abs(values[-1] - values[0])
    else:
        path_length = np.sum(np.sqrt(np.sum(np.diff(values, axis=0) ** 2, axis=1)))
        net_change = np.sqrt(np.sum((values[-1] - values[0]) ** 2))
    return np.log((path_length + EPS) / (net_change + EPS))


def calculate_shape_features(df):
    """Not currently used by process_dataframe_segment() - see README.md
    ("Motion-shape features") for why. Was meant to help tell rotate apart
    from swipe_left, since both are right-arm gestures and the model can't
    use "which arm moved" to distinguish them - only the shape of the
    motion (curved vs. straight) can. Computes both wrists' and elbow
    angles' curvature so the network could read off whichever side is
    active for a given sample.

    Each value is log(path length travelled / net straight-line
    displacement) - near 0 for a straight swipe, larger for a circular
    rotate that ends up back near where it started. Has to run before
    smoothing, since a rolling mean would flatten out the exact oscillation
    this is trying to capture.
    """
    return np.array([
        _curvature_ratio(df[["right_wrist_x", "right_wrist_y"]]),
        _curvature_ratio(df["right_elbow_angle"]),
        _curvature_ratio(df[["left_wrist_x", "left_wrist_y"]]),
        _curvature_ratio(df["left_elbow_angle"]),
    ], dtype=float)


def calculate_motion_delta(df):
    """
    Add per-frame velocity features.
    """
    coord_cols = [c for c in df.columns if c.lower().endswith(("_x", "_y"))]
    velocity_features = df[coord_cols].diff().fillna(0)
    velocity_features.columns = [f"{c}_vel" for c in velocity_features.columns]
    return pd.concat([df, velocity_features], axis=1)


def apply_spatial_normalization(df):
    """
    Normalize coordinates by bounding box and shoulder width.
    """
    df = df.copy()

    x_cols = [c for c in df.columns if c.lower().endswith("_x") and "vel" not in c]
    y_cols = [c for c in df.columns if c.lower().endswith("_y") and "vel" not in c]

    xmin, xmax = df[x_cols].min().min(), df[x_cols].max().max()
    ymin, ymax = df[y_cols].min().min(), df[y_cols].max().max()

    w = (xmax - xmin) + EPS
    h = (ymax - ymin) + EPS

    df[x_cols] = (df[x_cols] - xmin) / w
    df[y_cols] = (df[y_cols] - ymin) / h

    shoulder_dist = np.sqrt(
        (df["right_shoulder_x"] - df["left_shoulder_x"]) ** 2 +
        (df["right_shoulder_y"] - df["left_shoulder_y"]) ** 2
    ).median()

    df[x_cols + y_cols] = df[x_cols + y_cols] / (shoulder_dist + EPS)

    return df


def apply_z_score_standardization(df):
    """
    Standardize numeric columns to zero mean and unit std.
    """
    df_std = df.copy()
    numeric_cols = df_std.select_dtypes(include=[np.number]).columns

    mean = df_std[numeric_cols].mean()
    std = df_std[numeric_cols].std().replace(0, 1)

    df_std[numeric_cols] = (df_std[numeric_cols] - mean) / std
    return df_std


def _landmark_pair_key(column_name):
    """Map a column to a key shared by its left/right counterpart, e.g.
    "left_wrist_x_vel" and "right_wrist_x_vel" both map to "wrist_x_vel".
    Columns with no left_/right_ prefix (e.g. "nose_x") map to themselves.
    """
    if column_name.startswith("left_"):
        return column_name[len("left_"):]
    if column_name.startswith("right_"):
        return column_name[len("right_"):]
    return column_name


def apply_z_score_standardization_paired(df):
    """Not currently used - see README.md ("Handedness normalization fix")
    before switching to this. Same idea as apply_z_score_standardization(),
    but left/right counterpart columns (e.g. left_wrist_x_vel /
    right_wrist_x_vel) share one mean/std instead of each getting its own.

    Normalizing each column separately lets a limb that barely moved get its
    sensor jitter rescaled up to look just as "active" as a limb that
    actually moved, which erases the signal needed to tell a right-arm
    rotate apart from a left-arm one. This fixes that, but it changes the
    feature values, so final_model_weights.npz would need to be retrained
    from scratch before this could be used - swapping it in without
    retraining makes predictions worse, not better, since the deployed
    weights would be reading differently-shaped input than they learned on.
    """
    df_std = df.copy()
    numeric_cols = df_std.select_dtypes(include=[np.number]).columns

    groups = {}
    for col in numeric_cols:
        groups.setdefault(_landmark_pair_key(col), []).append(col)

    for cols in groups.values():
        values = df_std[cols].to_numpy()
        mean = values.mean()
        std = values.std()
        if std == 0:
            std = 1
        df_std[cols] = (values - mean) / std

    return df_std


def _determine_active_arm(df):
    """Which wrist moved more during this window (by total x+y range) - the
    one actually performing the gesture, as opposed to the passive arm that
    may still show incidental motion (natural sway, balance, etc.)."""
    left_range = (
        (df["left_wrist_x"].max() - df["left_wrist_x"].min())
        + (df["left_wrist_y"].max() - df["left_wrist_y"].min())
    )
    right_range = (
        (df["right_wrist_x"].max() - df["right_wrist_x"].min())
        + (df["right_wrist_y"].max() - df["right_wrist_y"].min())
    )
    return "left" if left_range >= right_range else "right"


def mask_passive_arm(df, active_side):
    """Zero out the elbow/wrist columns (position, velocity, angle) of the
    non-active arm so its incidental motion can no longer influence
    classification - only the arm actually performing the gesture is left
    in the feature vector. Shoulders are left untouched (needed for
    centering, and don't belong to "one arm" specifically)."""
    passive_side = "right" if active_side == "left" else "left"
    cols_to_zero = [
        c for c in df.columns
        if c.startswith(f"{passive_side}_elbow") or c.startswith(f"{passive_side}_wrist")
    ]
    df = df.copy()
    df[cols_to_zero] = 0.0
    return df


def process_dataframe_segment(df):
    """
    Process ONE gesture segment dataframe into ONE flattened feature vector.
    """
    if df is None or len(df) < 2:
        return None

    df = df.copy()

    # 1) Fixed-length resampling
    df = standardize_frame_count(df, target_frames=TARGET_FRAMES)

    # 2) Drop irrelevant landmarks
    cols_to_remove = [
        c for c in df.columns
        if any(feat in c.lower() for feat in LANDMARKS_TO_DROP)
    ]
    df = df.drop(columns=cols_to_remove, errors="ignore")

    # 3) Center around shoulder midpoint
    x_cols = [c for c in df.columns if c.lower().endswith("_x")]
    y_cols = [c for c in df.columns if c.lower().endswith("_y")]

    ls_x, rs_x = "left_shoulder_x", "right_shoulder_x"
    ls_y, rs_y = "left_shoulder_y", "right_shoulder_y"

    if all(col in df.columns for col in [ls_x, rs_x, ls_y, rs_y]):
        mid_x = (df[ls_x] + df[rs_x]) / 2.0
        mid_y = (df[ls_y] + df[rs_y]) / 2.0
        df[x_cols] = df[x_cols].sub(mid_x, axis=0)
        df[y_cols] = df[y_cols].sub(mid_y, axis=0)

    # 3.5) Figure out which arm is actually doing the gesture, before later
    # steps change the raw wrist ranges this is judged from.
    active_arm = _determine_active_arm(df)

    # 4) Angles
    df = calculate_elbow_angles(df)

    # 5) Velocity
    df = calculate_motion_delta(df)

    # 6) Smoothing
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].rolling(
        window=SMOOTHING_WINDOW, min_periods=1
    ).mean()

    # 7) Spatial normalization
    df = apply_spatial_normalization(df)

    # 8) Z-score standardization
    df = apply_z_score_standardization(df)

    # 8.5) Zero out the passive arm (see mask_passive_arm). Done after
    # normalization so its real values still count toward the shared
    # bounding-box/shoulder-width scaling in step 7 - only the final values
    # get zeroed, not the stats they were computed from.
    df = mask_passive_arm(df, active_arm)

    # 9) Flatten
    final_numeric = df.select_dtypes(include=[np.number]).fillna(0)
    return final_numeric.to_numpy().flatten()


def process_single_video(video_path):
    """
    Extract the full MediaPipe dataframe for the whole video.
    """
    return video_to_dataframe(video_path)


# ==========================================
# 4. DATASET BUILDING USING ANNOTATIONS
# ==========================================

def build_dataset(video_dir="demo_data", output_csv="demo_data/csv_results/gesture_data_team47.csv"):
    """
    For each video:
      - load full dataframe once
      - read its annotation txt
      - slice each annotated gesture interval
      - process each interval as one training sample
    """
    output_dir = os.path.dirname(output_csv)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    all_data = []

    video_files = [
        os.path.join(video_dir, f)
        for f in os.listdir(video_dir)
        if f.endswith(".mp4") and "mahmoud" not in f.lower()
    ]

    for vid in video_files:
        try:
            base_name = os.path.splitext(os.path.basename(vid))[0]
            annotation_path = os.path.join("process_videos", f"{base_name}_Annotation.txt")

            if not os.path.exists(annotation_path):
                print(f"[skip] Missing annotation file for {base_name}: {annotation_path}")
                continue

            print(f"\nProcessing video: {base_name}")

            full_df = process_single_video(vid)
            if full_df is None or len(full_df) < 2:
                print(f"[error] No usable landmark dataframe for {base_name}")
                continue

            fps = get_video_fps(vid)
            frame_count = get_video_frame_count(vid)

            print(f"  Video frames: {frame_count}, dataframe rows: {len(full_df)}, fps: {fps:.2f}")

            segments = parse_annotation_file(annotation_path)
            if not segments:
                print(f"[skip] No valid segments found in {annotation_path}")
                continue

            for idx, seg in enumerate(segments, start=1):
                start_frame = int(seg["start"] * fps)
                end_frame = int(seg["end"] * fps)

                start_frame = max(0, start_frame)
                end_frame = min(len(full_df), end_frame)

                if end_frame - start_frame < 2:
                    print(f"  [skip] Segment {idx} too short, skipping")
                    continue

                segment_df = full_df.iloc[start_frame:end_frame].reset_index(drop=True)
                features = process_dataframe_segment(segment_df)

                if features is None:
                    print(f"  [skip] Segment {idx} failed during processing")
                    continue

                label = label_to_id(seg["label_text"])
                all_data.append(list(features) + [label])

                print(
                    f"  [ok] Segment {idx}: "
                    f"{seg['start']:.2f}s-{seg['end']:.2f}s "
                    f"(frames {start_frame}-{end_frame}) "
                    f"label={seg['label_text']}"
                )

        except Exception as e:
            print(f"[error] Error processing {vid}: {e}")

    if not all_data:
        print("[error] No samples were generated. Check annotations and frame alignment.")
        return

    pd.DataFrame(all_data).to_csv(output_csv, index=False, header=False)
    print(f"\nDone! Dataset saved to {output_csv}. Total samples: {len(all_data)}")


if __name__ == "__main__":
    build_dataset()