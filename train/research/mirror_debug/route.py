"""Private Mx01 route entrypoint. Pin the same bootstrap in workers and verifier."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path[:0] = [str(R / "exposure"), str(R)]
# Resolve BEFORE bank_route.route prepends eval/ (also contains preflight.py).
import preflight as pf
import build_private, recipe, preload
from bank_route import route as original

for module in (pf, build_private, recipe, preload):
    original.require(Path(module.__file__).resolve() == R / "exposure" / (module.__name__ + ".py"),
                     "wrong exposure module: " + module.__name__)
original.require(pf.build is build_private and pf.recipe is preload.recipe is recipe
                 and Path(original.layout.__file__).resolve() == original.ROOT / "eval/layout.py",
                 "wrong exposure or layout dependency")
original.require(Path(original.__file__).resolve() == R / "bank_route/route.py", "wrong route source")
# The original computes HERE/ROOT at import. Its later __file__ uses
# are argv[0], the worker entrypoint and the route.json script hash (checked by
# engine.route). Use this launcher throughout; the plan binds both sources.
original.__file__ = str(HERE / "route.py")

if __name__ == "__main__":
    if sys.argv[1:] == ["route"]:
        from mirror_train import engine
        engine.main()  # unchanged CPU receipt verifier, including the script hash
    else:
        original.main()
