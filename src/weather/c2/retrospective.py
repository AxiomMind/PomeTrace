"""Private retrospective statistics only. No predictive use."""
import argparse
from .reviewed import load_reviewed, ROOT
from .__main__ import fit_panel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    frame, pairs = load_reviewed(args.version, args.manifest_sha256)
    fit_panel(ROOT / "local" / "c2_formal", 17, 800, 1200, frame, pairs, simulated=False)


if __name__ == "__main__":
    main()
