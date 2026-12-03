import argparse
import json
from pathlib import Path
from . import decode


def main():
    parser = argparse.ArgumentParser(description="Decode REZE clip scores (no GPU required)")
    parser.add_argument("scores", type=Path)
    parser.add_argument("--task", choices=["single", "multiple", "highlight"], required=True)
    args = parser.parse_args()
    row = json.loads(args.scores.read_text(encoding="utf-8"))
    print(json.dumps(decode(row["segments"], row["scores"], row["duration"], args.task)))


if __name__ == "__main__":
    main()
