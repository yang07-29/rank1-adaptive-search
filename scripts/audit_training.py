"""Inspect the complete published Rank1 training mix without exposing any text."""
from collections import Counter
import argparse
import json
from pathlib import Path
from evaluate import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = args.root / "data/training/train.json"
    dataset = json.loads(path.read_text(encoding="utf-8-sig"))
    if not dataset:
        raise ValueError("No training records")
    counts, prefix = Counter(), Counter()
    lengths, instructions = [], set()
    for i, row in enumerate(dataset):
        instructions.add(row["instruction"])
        answer = row["output"].rpartition("</think>")[-1].strip()
        if answer not in {"true", "false"}:
            answer = "unparsed"
        counts[answer] += 1
        if i < 1000:
            prefix[answer] += 1
        lengths.append(len(row["output"]))
    lengths.sort()
    report = {"sha256": digest(path), "n_records": len(dataset), "distinct_instructions": len(instructions),
              "labels": counts, "first_1000_labels": prefix,
              "output_chars": {str(p): lengths[round((len(lengths)-1)*p/100)] for p in (0, 50, 95, 99, 100)}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, allow_nan=False, indent=2)
    args.output.write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
