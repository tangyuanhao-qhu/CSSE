"""Convert an existing local fixed-three CSSE checkpoint."""

import argparse

from csse.checkpoint import convert_experiment_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Path to a local fixed-three experiment checkpoint")
    parser.add_argument("output", help="Output path for release-format weights")
    args = parser.parse_args()
    convert_experiment_checkpoint(args.source, args.output)


if __name__ == "__main__":
    main()
