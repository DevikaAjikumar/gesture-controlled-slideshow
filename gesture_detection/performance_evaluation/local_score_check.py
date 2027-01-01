"""Local M6-style scorer for pre-exam validation.

This is NOT the graded M6 deliverable (that's log_emitted_events_to_csv.py) -
it's a development helper, exactly what the spec suggests teams build for
themselves ("create your own test videos and compute the performance score
on them to evaluate your model"). It implements the exact scoring formula
from the WS25 project requirements ("Total Score = (marks - mali*0.2) /
achievable marks", "+0.1 bonus, x20, round up, clamp 0-20"), using the same
per-frame mark/malus state machine as the official project-material's
performance_score/calculator.py (one mark per correctly detected gesture
instance; a malus for a wrong, redundant, or missed event).

Usage:
    python performance_evaluation/local_score_check.py \
        --predicted-events-csv=path/to/A_events.csv \
        --ground-truth-csv=path/to/A_ground_truth.csv

Both CSVs must have the same number of rows, one row per frame: the first
needs a column named "events" (the output of log_emitted_events_to_csv.py),
the second a column named "ground_truth".
"""

import argparse
import math
import sys
from pathlib import Path

import pandas as pd


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predicted-events-csv", required=True, type=Path,
        help="CSV with a column 'events' - the output of log_emitted_events_to_csv.py",
    )
    parser.add_argument(
        "--ground-truth-csv", required=True, type=Path,
        help="CSV with a column 'ground_truth' for the same frames",
    )
    return parser.parse_args()


def count_individual_gestures(ground_truth):
    """Number of gesture instances in the ground truth: each instance is
    surrounded by idle, so counting idle<->gesture transitions and halving
    gives the instance count (one transition in, one transition out)."""
    transitions = (ground_truth.iloc[:-1].values != ground_truth.shift(-1).iloc[:-1].values).sum()
    return int(transitions) // 2


def calculate_score(events, ground_truth, malus_weight=0.2, bonus=0.1, scale=20):
    """Mirrors the mark/malus semantics of the official calculator.py, scaled
    with the current WS25 SS2026 formula:

        total_score = (marks - mali * malus_weight) / achievable_marks
        points = clamp(ceil((total_score + bonus) * scale), 0, scale)
    """
    assert len(events) == len(ground_truth), "events and ground truth must have the same length"

    achievable_marks = count_individual_gestures(ground_truth)
    marks = 0
    mali = 0

    last_frame_gesture = "idle"
    current_gesture_detected = False

    for frame_idx in range(len(ground_truth)):
        current_gesture = ground_truth.iloc[frame_idx]
        current_event = events.iloc[frame_idx]

        event_fired = current_event != "idle"
        gesture_in_progress = current_gesture != "idle"

        fired_wrong_event = gesture_in_progress and event_fired and current_event != current_gesture
        fired_event_but_no_gesture_in_progress = event_fired and not gesture_in_progress
        fired_event_more_than_once = event_fired and current_gesture_detected

        if last_frame_gesture != current_gesture:
            gesture_ended_but_no_event_fired = not gesture_in_progress and not current_gesture_detected
            current_gesture_detected = False
        else:
            gesture_ended_but_no_event_fired = False

        if (fired_event_but_no_gesture_in_progress or fired_event_more_than_once
                or fired_wrong_event or gesture_ended_but_no_event_fired):
            mali += 1
        elif gesture_in_progress and current_event == current_gesture:
            marks += 1
            current_gesture_detected = True

        last_frame_gesture = current_gesture

    total_score = 0.0 if achievable_marks == 0 else (marks - mali * malus_weight) / achievable_marks
    points = max(0, min(scale, math.ceil((total_score + bonus) * scale)))

    return {
        "achievable_marks": achievable_marks,
        "marks": marks,
        "mali": mali,
        "total_score": total_score,
        "points": points,
    }


def main():
    args = parse_arguments()
    events_df = pd.read_csv(args.predicted_events_csv)
    ground_truth_df = pd.read_csv(args.ground_truth_csv)

    if len(events_df) != len(ground_truth_df):
        print(
            f"ERROR: events CSV has {len(events_df)} rows, "
            f"ground truth has {len(ground_truth_df)} rows.",
            file=sys.stderr,
        )
        return 1

    # Matches project-material's calculator.py: drop frames with no ground
    # truth label (e.g. a partially-labeled test video) from both CSVs
    # before scoring, rather than letting NaN flow into the comparisons.
    unlabeled = ground_truth_df["ground_truth"].isna().values
    if unlabeled.any():
        print(f"Dropping {unlabeled.sum()} frame(s) with no ground truth label.")
        events_df = events_df[~unlabeled]
        ground_truth_df = ground_truth_df[~unlabeled]

    result = calculate_score(events_df["events"], ground_truth_df["ground_truth"])

    print(f"Achievable marks (gesture instances in ground truth): {result['achievable_marks']}")
    print(f"Marks (correct detections):                           {result['marks']}")
    print(f"Mali (wrong / redundant / missed events):             {result['mali']}")
    print(f"Total score:                                          {result['total_score']:.3f}")
    print(f"M6 points (0-20):                                     {result['points']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
