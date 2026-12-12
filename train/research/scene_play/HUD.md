# What the local duel actually discloses

**Track the indicator separately from the player.** A fully visible transformed player can have *no* cooldown HUD; an invisible player can still move the camera or produce visible effects. Neither deleting the rival nor freezing a few columns when `alpha < .2` implements this contract.

Source audit, 2026-12-12. RL `412b5274a3e5`, private `game/` `4447af16fde2`; C# names below are under `game/Assets/Scripts/Assembly-CSharp/`, asset paths relative to `game/Assets/`. `game/Assets/Bridge` resolves to this repo's `bridge/`. These are the local Unity project and serialized defaults, **not** verified frames from the installed Mac build or retail parity. No builds or matches.

## Evidence

- **Kit icons are world objects, not a permanent screen overlay.** `GameSessionHandler.cs:294–352` resolves random picks and creates three followers per player before the local-input branch. `SlimeController.cs:582–585` enables equipped icons at spawn. All 124 level scenes with the first indicator reference bind prefabs **1, 3, 2** in slot order (left, right, above; e.g. `Scenes/FFA/Level1.unity:9165–9169`). `GameObject/AbilityReadyIndicator{1,2,3}.prefab:31,57,98–103` all disable renderers with an inactive leader. `FollowTransform.cs:35–45,59–77` enforces this in LateUpdate. Non-instant casts deactivate the leader until exit (`SlimeController.cs:185–204,687–694`; `Ability.cs:161–164`); instant casts need not do this (`InstantAbility.cs:74–90,117–120`). Clones get independent followers (`PlayerCollision.cs:244–282`). An icon may also be clipped independently of the body.
- **There really is a progress cue, not a timer readout.** `SlimeController.cs:718–785,937–949` updates outside the form, conditionally advances player-time clocks, pulses at `>=`, substitutes rope icons, and sends a ratio. `AbilityReadyIndicator.cs:23–48,51–94,121–161` clamps the radial fill, animates size/RGB and distinguishes displayed vs cached primary sprite. Dimming caps alpha for castability, not the separate strict `>` readiness test (`SlimeController.cs:438–455,824`). Neither an opaque full ring nor a dim one reveals both readiness bits. The bridge enumerates inactive, non-destroyed controllers too, exports the cached primary and reads exact cooldowns, activation and private animation state (`bridge/RlObservation.cs:75–78,163–168,342–378`; `Updater.cs:289–304`).
- **Zero renderer alpha hides both glyph and ring.** Follow the prefab material GUID to `Material/AbilityIndi2.mat:11` then `Shader/Custom_AbilityIndicatorWithCircle.shader:15,54,107–121`: renderer tint multiplies the combined result before premultiplied blending. All 12 `playerMaterial` references in `MonoBehaviour/PlayerColors.asset` resolve to `Shader/Custom_CustomColourShader.shader:17,52,76–84`, also alpha-gated (`CharacterSelectHandler.cs:103`, `bridge/RlAgent.cs:352–353`). `Invisibility.cs:21–65`, `Player.cs:344–352`, `SlimeController.cs:185–204,438–455`, `Ability.cs:114–117`: fade out over one player-second since cast/transition, fade in during the last of five; only **online local** has a .2 floor. Offline self fades too. A non-instant transition can briefly reveal a form again without its HUD. This doesn't establish a perceptual threshold or fade every child.
- **Drill's three boxes are not sprites.** `GameObject/Drill.prefab:473–507` → `GameObject/invisibleHitbox.prefab` (layer 18, no renderer). `HitboxCombo.cs:49–71,87–98` spawns separate objects, moves and rotates them with the form; `Hitbox.cs:31–45` stores ownership. Only these two prefabs match the combo, box component or box prefab GUIDs. `bridge/RlObservation.cs:296–303` and `native/src/rollout/mod.rs:41455–41464,41489–41499` identify these by bit 12, independent of public source ID. `Drill.cs:141–157,357–390` has separate trails, particles and sounds; `BowTransform.cs:108–114,150–182,200–214` has audio, animation and a detached projectile. Infer from those *if observed*, not the hidden boxes or loading counter.
- **Indirect cues matter.** All 124 matching scenes configure enabled camera tracking with X on, Y off, min/max zoom both 30, and enabled edge arrows (`Scenes/FFA/Level1.unity:7915–7931,10889–10898`). `PlayerAverageCamera.cs:45–119` smooths/clamps/rounds position; `SceneBoundArrowController.cs:38–101` shows clamped side/top cues with near-boundary jitter. Neither checks invisibility. Keep rendered motion and arrows, not their exact target coordinates. The camera defaults do not imply gameplay zoom varies.

## Smallest credible next test

1. **D0, last completed public frame.** `Updater.cs:411–439` can simulate multiple ticks per Update; `bridge/RlAgent.cs:435–475` observes before simulation, earlier than LateUpdate. Log frame→tick→action and reuse the last presented sample on repeated ticks. Do not add a fixed reaction delay or allow an unrendered intervening cast to update memory.
2. **Separate the public slot cache from the current controller.** Seed only disclosed kits. Update per actually seen icon, recording shown sprite/override, coarse fill, brightness and pulse; while absent retain history and infer with elapsed public time, not exact player clocks. Mark ambiguity after clones/swaps. Never validate a cache hit against a hidden ID or refresh presence, order, cooldown (including column 5), flags, charge or remaining from latent data. Use public estimates or unknowns for slot columns 4–9,13 even while visible. Keep public form/animation cues distinct. Apply to both seats. `train/bopl_rows_v4.h:516–559,632–650` and `train/bopl_rays_v4.cu:510–553,826` force controller slots before encoding; changing the final row alone misses counts and ranking.
3. **Exclude `BOPL_ENTITY_HITBOX` from the strict visual actor before all reductions** in both writers. Infer shape from a visible form and known rules if useful. Do not drop all layer-18 objects or all owned effects. Also remove hidden player clocks/status and truth-centered offline self geometry (`train/bopl_rows_v4.h:212–233,282–305`; see [visibility](../visibility/README.md)). These fixes alone don't resolve offscreen entities, smoke, audio audibility, debug overlays, or packet/render parity.

Gate on synchronized display captures: a **visible** transformation and return, invisible instant and non-instant casts, both seats including offline self, clipped icons, arrow crossings, rope overrides, clones and a detached projectile. Hold public history fixed while changing hidden state: require identical actor rows, counts, masks, recurrence and logits; then vary a visible cue as positive control. Don't equate the [opening sensitivity probe](README.md) with a match outcome.

Recheck the serialized census from the RL root (read only; `.meta` GUIDs link assets):

```sh
cd game/Assets
rg -l 'guid: (49fa0d2c49753083cdc607a653e2bc6b|94bd05740fbaca5cb8b5eb9f4589df73|20c881b9794d4e741acb29d3ae254b14)' -g '*.unity' -g '*.prefab' .
python3 -B - <<'PY'
from pathlib import Path
from collections import Counter
import re
counts = Counter()
for f in Path('Scenes').rglob('*.unity'):
    s = f.read_text()
    if '687da2fddba7f1a4f9977e0f5b702ab9' not in s: continue
    def block(name):
        guid = re.search(r'^guid: (\w+)', Path('Scripts/Assembly-CSharp', name+'.cs.meta').read_text(), re.M)[1]
        return next(b for b in s.split('--- !u!') if 'guid: '+guid in b)
    h = block('GameSessionHandler').split('AbilityReadyIndicators:')[1].split('playerSpawnsRoot:')[0]
    c = block('PlayerAverageCamera')
    a = block('SceneBoundArrowController')
    counts[tuple(re.findall(r'guid: (\w+)',h)), tuple(re.search(r'^  '+k+': (.*)$', c, re.M)[1] for k in 'm_Enabled UpdateX UpdateY MIN_ZOOM MAX_ZOOM'.split()), '  m_Enabled: 1' in a] += 1
print(counts)
PY
```
