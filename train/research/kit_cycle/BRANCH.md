# KB01 · does a simple switch help?

No persuasive gain. In 992 paired simulated starts, replacing the first qualifying Beam request with Platform scored 56.40% against the original bot versus 58.42% unchanged, **−2.02 ± 3.58 percentage points**. Improved 163, worse 177, otherwise tied. Half the starts used the recorded enemy kit (−1.11 ± 5.85), half random concrete triples (−2.92 ± 3.89). Map-clustered descriptive 1.96 SE half-widths. Keep this rule out of training.

[Setup](branch.py) · [sealed result](branch.json) · [activation replay](casts.py) · [counts](casts.json). Four blocks × 124 maps × both seats. KC01, Roll/Beam/Platform, D0 both, repeat four, 10,800 ticks, FP32. Original aim, jump and tap retained. One decision only, on the first sampled Beam request with both strict timer flags, no competing ready Roll requested and legal Platform single. Free play for both policies before and after. 1,984 games total. Both policies' sampled actions through the root must match, then the edit applies, with no reset to either memory. All 263 untriggered starts have identical full raw rows. This tests a particular input under the old aim, not optimal Platform use or a new aim policy.

Replaying both action tapes on CPU to all 729 changed decisions produced identical pre-edit observations on both paths. The private reader in casts.c taps the simulator's actual per-slot activation increments over the following four ticks. Post hoc accounting of 20 points lost across all starts follows. The exposed groups depend on both potential actions and cannot be used as observable features.

| Original → edited activation | Decisions | Net score points |
|---|---:|---:|
| Beam → Platform | 359 | −29 |
| Neither activated | 237 | +9.5 |
| None → Platform | 133 | −0.5 |

Only 18 roots had a visible projectile with a non-self owner flag or unknown ownership, within 12 units of surface distance. Eight resulted in a direct cast swap. The blanket intervention scarcely tests imminent threats like the film example. The sign on just those 18 is unstable. A better next intervention conditions on the threat first and changes timing and aim as well as the choice. The per-group arrays in casts.json are count, net points and points per hundred. This replay checks roots and completed prefixes, not every subsequent action.

Invocation `9f19b58c89824d9ea9fb5a5bba3cfe2f`, release 903ea82b. With local artifacts, single-threaded CPU venv, CUDA hidden and no inherited BOPL settings, from repository root:

```sh
d=train/research/kit_cycle
w=$(mktemp -d)
cc -O3 -march=native -shared -fPIC -Isim/abi -Itrain "$d/casts.c" sim/abi/bopl_rl.c -lm -lpthread -ldl -o "$w/private.so"
python -B "$d/branch.py" verify 95f10944e364d810224549288ab92ffc965688a0d43c66750bb98f4f761628ae f956aa3f7b3b7c77775458644856512202c84e9704982bbd2f4f4e60d98813b7
python -B "$d/casts.py" "$w/private.so" | diff -u "$d/casts.json" -
```
