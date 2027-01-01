"""M6 performance-evaluation entry point for Team 47.

Run from the root of the ``gesture_detection`` repository:

    python performance_evaluation/log_emitted_events_to_csv.py \
        --import-csv-file="D:/A.csv" \
        --export-csv-file="D:/A_events.csv"

For every input frame, the script writes exactly one value to the ``events``
column: ``idle`` or one of the mandatory event names ``swipe_left``,
``swipe_right``, ``rotate``.

Only the current and previous frames are used. No future frame is inspected.
The output CSV contains just ``timestamp`` and ``events`` - this matches the
official project-material example
(``demo_data/demo_video_rotate_perfect_predicted_events.csv``), which the
score calculator reads by column name and ignores any extra columns anyway.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Final

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model_config import (  # noqa: E402
    BUFFER_SIZE,
    COOLDOWN_FRAMES,
    EventDebouncer,
    decide_event,
    load_trained_model,
    should_predict,
)
from preprocess import process_dataframe_segment  # noqa: E402

REQUIRED_MOTION_COLUMNS: Final[tuple[str, ...]] = ("left_wrist_x", "right_wrist_x")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict Team 47 gesture events for every frame of a MediaPipe CSV."
    )
    parser.add_argument(
        "--import-csv-file",
        required=True,
        type=Path,
        help="Path to the input frame transcript CSV.",
    )
    parser.add_argument(
        "--export-csv-file",
        required=True,
        type=Path,
        help="Path at which the CSV with the events column is written.",
    )
    return parser.parse_args()


def validate_input_dataframe(dataframe: pd.DataFrame) -> None:
    if dataframe.empty:
        raise ValueError("The input CSV contains no frames.")

    missing = [column for column in REQUIRED_MOTION_COLUMNS if column not in dataframe.columns]
    if missing:
        raise ValueError(
            "The input CSV does not have the expected MediaPipe columns. "
            f"Missing: {', '.join(missing)}"
        )


def predict_event(model, frame_window: pd.DataFrame) -> tuple[str, float]:
    """Predict one event from the current buffered window of frames."""
    if not should_predict(frame_window):
        return "idle", 1.0

    model_window = frame_window.drop(
        columns=["timestamp", "ground_truth", "events"], errors="ignore"
    )

    features = process_dataframe_segment(model_window)
    if features is None:
        return "idle", 0.0

    features = features.reshape(1, -1)
    if features.shape[1] != model.layers[0].weights.shape[0]:
        raise ValueError(
            "Preprocessing produced an unexpected number of features: "
            f"{features.shape[1]} instead of {model.layers[0].weights.shape[0]}. "
            "Check that the exam CSV has the same format as the training data."
        )

    logits = model.forward(features)
    return decide_event(logits)


def add_events(dataframe: pd.DataFrame, model) -> pd.DataFrame:
    """Return a dataframe containing one causal event value for every input frame."""
    source_frames = dataframe.drop(columns=["events"], errors="ignore")

    events = ["idle"] * len(source_frames)
    frame_buffer: list[dict[str, object]] = []
    cooldown_counter = 0
    debouncer = EventDebouncer()

    # Iteration is strictly chronological. At index i, only rows <= i are known.
    for output_position, (_, row) in enumerate(source_frames.iterrows()):
        if cooldown_counter > 0:
            cooldown_counter -= 1
            continue

        frame_buffer.append(row.to_dict())
        if len(frame_buffer) > BUFFER_SIZE:
            frame_buffer.pop(0)

        if len(frame_buffer) < BUFFER_SIZE:
            continue

        window = pd.DataFrame(frame_buffer, columns=source_frames.columns)
        event, _confidence = predict_event(model, window)
        confirmed_event = debouncer.observe(event)

        if confirmed_event is not None:
            # Exactly one event is emitted for the detected gesture. Clearing the
            # window and applying cooldown prevents redundant repeated events.
            events[output_position] = confirmed_event
            cooldown_counter = COOLDOWN_FRAMES
            frame_buffer.clear()

    return pd.DataFrame({"timestamp": dataframe["timestamp"], "events": events})


def main() -> int:
    args = parse_arguments()
    input_path: Path = args.import_csv_file.expanduser().resolve()
    output_path: Path = args.export_csv_file.expanduser().resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    dataframe = pd.read_csv(input_path)
    validate_input_dataframe(dataframe)

    model = load_trained_model()
    output_dataframe = add_events(dataframe, model)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_dataframe.to_csv(output_path, index=False)

    emitted = output_dataframe.loc[output_dataframe["events"] != "idle", "events"]
    print(f"Processed {len(output_dataframe)} frames.")
    print(f"Emitted {len(emitted)} gesture event(s).")
    print(f"Saved result to: {output_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, ImportError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
