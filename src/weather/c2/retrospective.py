"""Private retrospective statistics only. No predictive use."""
import argparse
import hashlib
import re

from .reviewed import load_reviewed, ROOT
from .__main__ import fit_panel


def handoff():
    cli = argparse.ArgumentParser()
    cli.add_argument("--version", required=True)
    cli.add_argument("--manifest-sha256", required=True)
    cli.add_argument("--out", default="c2_formal")
    args = cli.parse_args()
    if not re.fullmatch(r"c2_formal(?:_[a-zA-Z0-9_-]+)?", args.out):
        cli.error("Use c2_formal or c2_formal_<run> under local/")
    out = ROOT / "local" / args.out
    if out.is_symlink() or getattr(out, "is_junction", lambda: False)():
        cli.error("No redirected output directory")
    frame, pairs = load_reviewed(args.version, args.manifest_sha256)
    return out, frame, pairs, provenance(args.version, args.manifest_sha256, frame)


def provenance(version, digest, frame):
    # Include the actual weather panel, not just the label package version.
    raw = frame.to_csv(index=False, lineterminator="\n").encode("utf8")
    return dict(version=version, manifest_sha256=digest.lower(),
                panel_sha256=hashlib.sha256(raw).hexdigest())


def main():
    out, frame, pairs, source = handoff()
    fit_panel(out, 17, 800, 1200, frame, pairs, simulated=False, source=source)


if __name__ == "__main__":
    main()
