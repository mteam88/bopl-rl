"""Prospective Mx01 import repair. Use `train` or `panel`, then the original CLI."""
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mirror_train import trial as mx

TRAIN = "df7f9cec62f0dd22eed5e389f50f4c9bb7a1249cffa62115d20e339c7dc51637"
PANEL = "ca9bfc70a2ba187b127d4b2753f883bffde14fd9beb6dd8cb4124cb80f8fac3f"
ROUTE = HERE / "route.py"


def plan():
    spec = mx_plan()
    mx.require(mx.checksum(spec) == TRAIN, "original training freeze drift")
    return dict(spec, route_bootstrap={str(p.relative_to(mx.ROOT)): mx.digest(p)
                                       for p in (HERE / "run.py", ROUTE)})


def supervise(cmd, *args, **kwargs):
    if cmd == [mx.PYTHON, "-B", mx.R / "bank_route/route.py", "--gpu", mx.ROUTE]:
        cmd = [mx.PYTHON, "-B", ROUTE, "--gpu", mx.ROUTE]
    return mx_supervise(cmd, *args, **kwargs)


def probe(mode):
    if mode == "route":
        with patch.object(mx, "ENGINE", ROUTE):
            return mx_probe(mode)
    return mx_probe(mode)


mx_plan, mx_supervise, mx_probe = mx.plan, mx.supervise, mx.probe


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "panel"):
        raise SystemExit("expected train or panel, then original arguments")
    stage = sys.argv.pop(1)
    with patch.object(mx, "plan", plan), patch.object(mx, "supervise", supervise), patch.object(mx, "probe", probe):
        if stage == "train":
            return mx.main()
        from mirror_panel import run as panel
        original = panel.freeze
        def freeze():
            spec = original()
            mx.require(panel.train is mx and mx.checksum(dict(spec, trainer=TRAIN)) == PANEL,
                       "original panel freeze drift")
            return spec
        with patch.object(panel, "freeze", freeze):
            return panel.main()


if __name__ == "__main__":
    main()
