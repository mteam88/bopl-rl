# 1v1 hidden-rival scene witness (CPU, offline only)

**Result:** Filtering input to the stock CPU writer removes both observed disclosures,
including the count change from Drill, while preserving the real simulator projectile
in the scripted control. This does **not** establish a visually fair actor. No policy,
training, CUDA writer or live bridge is changed or tested here.

From repo root (requires the existing two simulator builds and research library):

```sh
nice -n15 taskset -c 9 native/artifacts/rl/venv/bin/python -B train/research/public_scene/check.py
```

`check.py` builds a temporary shared library under this folder. Its control re-encodes
one **idle** observer from the current ABI state with map 0, 10,800-tick horizon,
D0, four ticks/decision, v4 ablation 112, action flags 7, no ability spawns. Only
that observer's history and action latch are reconstructed. Do not apply it to
non-idle observers. The privileged critic block is never written and is excluded
from the evaluator comparison. The geometry extension and the action mask are checked.

## Measured 2026-12-12

`../visibility/probe.py` scripts, seed 17440071, both caster seats, both builds.
Bow extends the witness by 11 decisions after release; Drill ends at the witness.
These are deterministic regression checks, **not** independent games or a win-rate sample.

- All 652 prefixes (including resets) matched stock actor rows and masks byte for
  byte before filtering. All 528 non-hidden prefixes were unchanged by filtering;
  all 124 hidden prefixes lost rival slots and retained the observer's slot rows.
  All masks were unchanged and the borrowed states were not mutated.
- Tick 192: in 4/4 Bow cases, three rival slots (including full charge and 0.592
  Platform progress) became zero rival slots. Tick 236: the caster was again hidden
  and the fired projectile remained; the entire entity block matched stock in 4/4.
- Tick 408: in 4/4 Drill cases, three rival layer-18 hitboxes became zero; the
  denormalized active count fell by exactly three within float rounding. **All three
  have source ability ID zero**: dropping only rows sourced from Drill would miss them.
- Synthetic changes to hidden player flags, body count, clocks, position, velocity
  and slot state changed stock rows but not filtered rows or masks. Injecting a
  massive, source-tagged copy of a hitbox near the observer changed raw census and
  rays; overfilling nearest-48 changed raw overflow. Neither changed a filtered bit.
  Marking the same injected collider as a projectile restored count/ray sensitivity.
  This stress test is not evidence the three real hitboxes affect rays.

HEAD `2e76c802525ac3bc1a5d904318eaba022ebab878`; SHA-256 of used libraries:

```
99e617f3b087b9ab799a067ec72c57987c2e758b7e4505824603e9b7a4dd0a00  native/artifacts/rl/libbopl_research.so
26d86e6a698d32fd6a5f290c3e21257ba121bac2acff5c59c3be02ddf084614a  native/artifacts/rl/libbopl_sim.so (FORM_BODY=1)
4a955ebe9fa1cf50a8dbc12112f7c4b82e35dcf65cad092246c4ed89094f34da  native/target-q32/release/libbopl_sim.so (FORM_BODY=0)
```

## Boundary and blockers

`scene.c` makes a per-observer copy before `bopl_encode_v4_row`, not a mask on
encoded tokens. Once `bopl_spatial_hidden` fires (stock fade alpha <0.2), it
removes rival slimes including the otherwise forced controller, substitutes a
constant hidden rival record (identity/team retained; 2s clocks keep the writer's
alpha check hidden), and stably compacts candidate private colliders. This occurs
before form substitution, ranking, overflow, source/sector counts, terrain and
rays. The constant record intentionally also loses possible public information
(e.g. score); real HUD-derived fields would need explicit handling.

`private_shape` is an approximation, not a general attachment classifier.
`bridge/RlObservation.cs` exports collider owner, hierarchy number and component
flags, not a parent pointer or observer visibility. A layer-18 hitbox may be an
independent effect; another attached shape might lack that layer, flag or owner.
Exempting explicitly tagged effects does not settle those cases. The fade predicate
itself can signal a cast; it isn't a measurement of rendered cues. Camera bounds,
smoke/occlusion, audio, actual HUD/own-body visibility and apparently visible
objects' hidden metadata remain outside this experiment.

Before benchmarking: capture observer-specific render/HUD witnesses and establish
an explicit per-object disclosure rule. Enforce it **before** all actor reductions
in live inference and training, including shared census/packed CUDA paths; keep the
critic separate. Check paired hidden-state perturbations through non-idle action
history and recurrent inference, and positive controls for each independent effect.
