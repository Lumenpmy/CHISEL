import argparse
import logging
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)
DIRECTION_COLUMN = "udps.bi_flow_pkt_direction"
SIZE_COLUMN = "udps.bi_pkt_size"
PAYLOAD_COLUMN = "udps.bi_payload_hex"
MIN_PACKETS = 5
REJECTION_REASONS = ( "missing_direction", "invalid_size", "too_few_packets","unidirectional_first_n", "empty_payload_list")

def rejection_reason(direction, pkt_size, payload, node_counts):
    if not isinstance(direction, str) or len(direction.strip()) <= 1:
        return "missing_direction"
    if not isinstance(pkt_size, str):
        return "invalid_size"
    directions = direction.split(" ")
    pkt_sizes = pkt_size.split(" ")
    directions.pop()
    pkt_sizes.pop()
    if len(directions) < MIN_PACKETS:
        return "too_few_packets"
    window = np.asarray(directions[:node_counts])
    if (window == "1").all() or (window == "0").all():
        return "unidirectional_first_n"
    if isinstance(payload, str) and payload.strip() == "[]":
        return "empty_payload_list"
    if len(pkt_sizes) < min(len(directions), node_counts):
        return "invalid_size"
    return None

def filter_and_sample_flows(input_csv, output_dir, node_counts, max_per_class=2000, seed=42):
    input_csv = Path(input_csv).expanduser()
    output_dir = Path(output_dir).expanduser()
    if node_counts < 2:
        raise ValueError("--node-counts must be at least 2")
    if max_per_class < 1:
        raise ValueError("--max-per-class must be at least 1")
    if not input_csv.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    df = pd.read_csv(input_csv, dtype={
        "label": "string", DIRECTION_COLUMN: "string",
        SIZE_COLUMN: "string", PAYLOAD_COLUMN: "string",
    })
    required = ("label", DIRECTION_COLUMN, SIZE_COLUMN, PAYLOAD_COLUMN)
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("Input CSV contains no rows")
    if df["label"].isna().any():
        raise ValueError("Input CSV contains rows without class labels")

    reasons = [rejection_reason(direction, size, payload, node_counts)
        for direction, size, payload in df[[DIRECTION_COLUMN, SIZE_COLUMN, PAYLOAD_COLUMN]].itertuples(index=False, name=None)]
    df["_rejection_reason"] = reasons
    valid_mask = df["_rejection_reason"].isna()
    filtered = df.loc[valid_mask].drop(columns="_rejection_reason").copy()
    if filtered.empty:
        raise ValueError("No graph-eligible flows remain; no output was written")

    rng = np.random.default_rng(seed)
    selected_indices = []
    summary_rows = []
    for label, original_group in df.groupby("label", sort=True):
        valid_group = filtered.loc[filtered["label"] == label]
        keep = min(len(valid_group), max_per_class)
        if keep == len(valid_group):
            selected_indices.extend(valid_group.index.to_list())
        else:
            selected_indices.extend(rng.choice(valid_group.index.to_numpy(), size=keep, replace=False).tolist())
        reason_counts = Counter(original_group["_rejection_reason"].dropna())
        summary_row = {
            "label": label,
            "original": len(original_group),
            "valid": len(valid_group),
            "sampled": keep,
            "filtered_out": len(original_group) - len(valid_group),
            "valid_not_sampled": len(valid_group) - keep,
        }
        summary_row.update({reason: reason_counts.get(reason, 0) for reason in REJECTION_REASONS})
        summary_rows.append(summary_row)
        LOGGER.info("%-22s original=%d valid=%d sampled=%d", label, len(original_group), len(valid_group), keep)
        if len(valid_group) < max_per_class:
            LOGGER.warning("Class %s has only %d eligible flows; retaining all", label, len(valid_group))

    sampled = filtered.loc[sorted(selected_indices)].copy()
    summary = pd.DataFrame(summary_rows)
    prefix = input_csv.stem
    output_paths = {
        "filtered": output_dir / f"{prefix}_filtered_N{node_counts}.csv",
        "sampled": output_dir / f"{prefix}_sampled_N{node_counts}_K{max_per_class}.csv",
        "summary": output_dir / f"{prefix}_summary_N{node_counts}_K{max_per_class}.csv",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(output_paths["filtered"], index=False)
    sampled.to_csv(output_paths["sampled"], index=False)
    summary.to_csv(output_paths["summary"], index=False)
    LOGGER.info("TOTAL: original=%d valid=%d sampled=%d", len(df), len(filtered), len(sampled))
    for kind, path in output_paths.items():
        LOGGER.info("%s CSV: %s", kind.capitalize(), path)
    return output_paths


def main():
    parser = argparse.ArgumentParser(description="Filter flows using GraphMitDataset.process()'s first-N packet criterion, then sample per class.")
    parser.add_argument("--input-csv", type=Path, required=True, help="CSV produced by PCAP feature extraction")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for CSV files")
    parser.add_argument("--node-counts", type=int, required=True, help="Same value as GraphMitDataset.node_counts (e.g. 9 or 10)")
    parser.add_argument("--max-per-class", type=int, default=2000, help="Maximum eligible flows sampled per class (default: 2000)")
    parser.add_argument("--seed", type=int, default=42, help="Random sampling seed (default: 42)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    try:
        filter_and_sample_flows(args.input_csv, args.output_dir, args.node_counts, args.max_per_class, args.seed)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        parser.exit(1, f"[ERROR] {exc}\n")

if __name__ == "__main__":
    main()
