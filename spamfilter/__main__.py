"""Score an email from a command-line argument or standard input."""

import argparse
import json
import sys

from .model import Model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", help="Subject and plain-text body")
    parser.add_argument("--threshold", type=float, help="Override the validation-selected threshold")
    args = parser.parse_args()
    try:
        prediction = Model.load().predict(args.text if args.text is not None else sys.stdin.read(), args.threshold)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(prediction))


if __name__ == "__main__":
    main()
