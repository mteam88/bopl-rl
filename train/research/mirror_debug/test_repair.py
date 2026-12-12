"""Fresh-interpreter import regression. No device, rollout, live lock or study outputs."""
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mirror_debug import run
from mirror_train import trial as mx


class Repair(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "")
        self.assertTrue(__debug__)

    def fresh(self, code):
        subprocess.run([mx.PYTHON, "-B", "-c", code], cwd=mx.ROOT,
                       env=mx.cpu(PYTHONPATH=str(mx.PRIVATE)), check=True, timeout=90)

    def test_original_collision(self):
        self.fresh("""
import runpy
from pathlib import Path
runpy.run_path("train/research/bank_route/route.py")
import build_private, recipe, preflight
assert Path(preflight.__file__).resolve() == Path("eval/preflight.py").resolve()
assert not hasattr(preflight, "check_build")
""")

    def test_repaired_import_and_real_plain_config(self):
        self.fresh("""
import runpy, sys, tempfile
from pathlib import Path
from unittest.mock import patch
p = Path("train/research/mirror_debug/route.py").resolve()
r = runpy.run_path(str(p))["original"]
import build_private, recipe, preflight, preload
assert Path(r.__file__) == p and r.HERE == p.parent.parent / "bank_route"
assert preflight.check_build() and preload.recipe is recipe
sys.path.insert(0, str(r.ROOT / "train"))
import train, torch
preflight.check_modules(train)
import registry_pair as pair
with tempfile.TemporaryDirectory() as tmp, patch.object(recipe, "SEEDS", (r.SEED,)):
    cfg, hashes = preflight.resolve(train, pair, None, Path(tmp)/"run", "plain", r.SEED)
    assert hashes == [recipe.rsp.pins()["models"]["142b"]["sha256"]]*4
    assert cfg["seed"] == 57371 and not torch.cuda.is_initialized()
""")

    def test_synthetic_private_route_receipt(self):
        self.fresh("""
import sys, tempfile, runpy, json, io, contextlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
root = Path.cwd()
sys.path.insert(0, str(root/"train/research"))
from mirror_train import trial as mx
from bank_route import test_route as fixture
r = fixture.r
launcher = root/"train/research/mirror_debug/route.py"
with tempfile.TemporaryDirectory() as tmp, patch.object(mx, "ROUTE", Path(tmp)):
    folder = Path(tmp)
    runs = fixture.synthetic()
    for k, data in runs.items():
        np.savez(folder/(k+".npz"), **data)
        (folder/(k+".log")).write_text("synthetic")
    model = mx.rsp.pins()["models"]["142b"]
    src = root/model["path"]
    b = r.canary(src.read_bytes(), mx.read(Path(str(src)+".json")))
    rec = dict(schema=1, seed=r.SEED, script=mx.digest(launcher), pins=mx.rsp.PINS_SHA,
               a=model["sha256"], b=mx.sha256(b).hexdigest(), reset_state=True,
               private_receipt=mx.digest(mx.PRIVATE.parent/"receipt.json"),
               traces={k:mx.digest(folder/(k+".npz")) for k in r.ARMS}, **r.compare(runs))
    path = folder/"route.json"
    path.write_bytes(mx.canonical(rec))
    sys.argv = [str(launcher), "route"]
    with contextlib.redirect_stdout(io.StringIO()) as out:
        runpy.run_path(str(launcher), run_name="__main__")
    assert json.loads(out.getvalue())["receipt"] == mx.digest(path)
    from mirror_train import engine
    path.write_bytes(mx.canonical(dict(rec, script=mx.digest(Path(r.__file__)))))
    try:
        engine.route()
    except ValueError as e:
        assert "packed aim canary mismatch" in str(e)
    else:
        raise AssertionError("unrepaired route hash accepted")
""")

    def test_route_only_redirection(self):
        cmd = [mx.PYTHON, "-B", mx.R/"bank_route/route.py", "--gpu", mx.ROUTE]
        with patch.object(run, "mx_supervise") as call:
            run.supervise(cmd, 1000)
            call.assert_called_once_with(cmd[:2] + [run.ROUTE] + cmd[3:], 1000)
            worker = [mx.PYTHON, "-B", "-u", mx.ENGINE, "canary"]
            run.supervise(worker, 360, fds=(8,))
            call.assert_called_with(worker, 360, fds=(8,))
        with patch.object(run, "mx_probe", lambda mode: mx.ENGINE):
            engine = mx.ENGINE
            self.assertEqual(run.probe("route"), run.ROUTE)
            self.assertEqual(run.probe("resolve"), engine)

    def test_training_freeze_delta(self):
        spec = run.plan()
        self.assertEqual(set(spec.pop("route_bootstrap")),
                         {"train/research/mirror_debug/" + name for name in ("run.py", "route.py")})
        self.assertEqual(mx.checksum(spec), run.TRAIN)
        with patch.object(run, "mx_plan", return_value={}), self.assertRaisesRegex(ValueError, "freeze drift"):
            run.plan()

if __name__ == "__main__":
    unittest.main()
