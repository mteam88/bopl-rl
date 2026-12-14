# Specialist transfer into one Bopl agent

[Prior work and next experiment](RESEARCH.md) · [teacher](../kit_school/SPECIALIST.md) · [training](PROTOCOL.md) · [evaluation](PANEL.md) · [training receipt](training.json) · [film probe](film.json)

## Results · KC02

One consolidated actor gained on both target groups in a first paired screen. Weight averaging remains competitive. No evidence yet for scaling this particular distillation recipe over the cheaper baseline. [Full breakdown by kit, counter-kit, timing and rival](score.json).

| Track | Parent | Specialist | Weight mean | Student | Student minus parent, pp | Student minus mean, pp |
|---|---:|---:|---:|---:|---:|---:|
| Close Brawl vs parent | 63.00% | 78.63% | 77.22% | 73.69% | +10.69 ± 5.72 | −3.53 ± 4.77 |
| Film kits vs parent | 50.20% | 61.49% | 55.44% | 56.35% | +6.15 ± 5.90 | +0.91 ± 6.06 |
| Other ordered triples vs K2 | 57.96% | — | 61.90% | 59.78% | +1.81 ± 5.55 | −2.12 ± 5.66 |

Each cell has 496 games, two seat-swapped pairs per map on 124 maps. 5,456 scored games total. Student W/L/D was 363/128/5, 271/208/17 and 294/197/5. Draws score half. Approximate 95% half-widths use map variation only, with no correction for multiple comparisons. The unrelated-kit result allows a loss of about 3.7 points. One training seed, two fixed opponents, ancestry shared with the training opponent. The study does not separate extra learning and delay acclimation from concentration. There was no equal-compute ordinary RL arm or human evaluation. KC02 closed 19:25:57 ET. Both raw scorers agree on the fixture assignment, counts and paired contrasts. Neither re-simulates the matches.

Point gains over parent are positive on all six ordered learner kits, with very different sizes. On film kits the specialist gained +4.23 points on Roll/Beam/Platform and +18.35 on Bow/Mjolnir/Drill. The student retained +3.23 and +9.07 respectively. The student's film gain splits into +6.05 against the recorded counter-kits and +6.25 on random opponents' kits. These are descriptive splits, 248 games per condition per policy. Of the student gain, endings by tick 600 account for +8.67 points on Brawl and just +0.91 on film kits. Later endings are selected by the opening. These numbers do not prove better late play.

**Decision.** Continue the specialist path with a teacher qualification test on concrete tactical choices. Require improvement over simple parameter averaging and ordinary matched-cost continuation, then repeat across seeds and test reordered slots and adaptive rivals before scaling. Keep this checkpoint for development only.

## What the film shows

I reviewed sampled frames of the Dec 11 Mac session's 35.8-second comparison reel and the endings of rounds 1, 8 and 11 in the Unity re-renders. Purple was the bot. In the opening section, Beam repeatedly hits the island sheltering yellow. In the round 1 comparison around 5–14 s, purple clears the small island as a missile curves underneath. Removing the final Beam input lets Platform intercept it. In the ice sequence a shot into cover buys little, while a later shot catches the exposed corner. At roughly 24–31 s the edited input belongs to **yellow**. Removing the opponent's Magnet changes the outcome of purple's commitment near the edge. The branches keep the remaining recorded input stream. Neither side replans. The 14 original rounds in this development session are not a new evaluation.

[Film probe](film.py) goes back to the packets. In round 1 the first edited tick is 2,173 after warmup. The original button code at the preceding decision is 15, and the edit removes bit 4 to give 11 one tick **inside** a four-tick repeat. Roll's timer was unavailable and both Beam and Platform were strictly ready. In the reconstructed D0 state at 2,172, all three networks give the recorded combination low probability and the edited combination even less (student about 1e−11). The filmed edit itself cannot be selected on that exact tick. Avoid diagnosing a high-probability D0 Beam mistake from the historical D9 play.

On all 262 decision starts in the three Roll/Beam/Platform rounds with both timers strictly ready, the highest probability of requesting Platform with Beam withheld, regardless of jump and Roll, was 0.099% for parent, 0.735% for specialist and 0.395% for student. No network reaches 1% on any of them. Readiness is a timer condition. This measures input probability, not actual casts, whether the body could act or when Platform was desirable. In round 4, the Magnet edit is at tick 937 on the other seat. On tick 936 all three networks give the recorded bot combination over 99% probability.

The [fixed-history replay](../actor_drift/README.md) checks 4,144 decision starts, reconstructing D0, q32, FORM_BODY off with original packets, assumed tap durations and independent policy memories. The original session is inferred D9. On the two exact kits (3,998 decisions), teacher-to-student divergence is smaller than teacher-to-parent in both opening and later windows for each kit. This is compatible with copying the teacher's blind spots. No recorded human actions entered training and no edited branch is a new match.

## Training and validation

KS01 finished 1,500 updates, 36,864,000 learner decisions and 52,203 training games (26,237 and 25,966 by bank). CPU verification rechecked the trainer allocation, endpoint and exposure. It learned on the two observed kit pairs mixed with random opposing triples. The other teacher is D01's four-kit response seed 12881. KC01 used both and the parent, then exported one ordinary 512-wide recurrent checkpoint, 15,102,976 bytes with a separate sidecar. The test policy takes no explicit teacher label, extra observation or routing network. It trained on 312,927 active decision starts in 2,480 simulated openings. The exported value head was not retrained and should not be treated as calibrated.

Mean forward KL in nats per active decision on a separate set of histories sampled by the final student. Lower means closer to the corresponding teacher. The retention target is the unchanged parent.

| Target | Decisions | Parent | Three-way weight mean | Student |
|---|---:|---:|---:|---:|
| Close Brawl | 10,491 | 5.948 | 2.161 | 0.814 |
| Film kits | 8,495 | 1.760 | 0.533 | 0.425 |
| Other kits | 12,134 | 0 | 0.903 | 0.729 |

Film-kit conditional aim alone was slightly closer under the weight mean (0.326 vs 0.353). The student did better at buttons (0.072 vs 0.207). Duration divergence was negligible. The KL readout comes from the training process. CPU verification checks counts and files, not an independent replay of the floating-point gradients or KL.

## Receipts and reproducibility

All runs were local on Dec 13, 2026 ET. Root-relative artifact paths below use `native/artifacts/rl`. Freeze commits 1b383d04, 4134cf28, 9b1b7e24 and 44e936f3.

- KS01 invocation `a6aef6431f29432bb1a7398a2b7ebbdb`, pin `64c53275486542cd5a5222d7e28b74eabb40ceb118d16ca066f175de3c042869`, closure `421eaab5554076b20c51cb8599244cc8468e8b99fc856154e789bd79ebadf530`.
- Excluded KC01 smoke pin `08714fd699063cfebbd092705321c127cafb6fe906f4f0ee39ac1ed1d344552b`, closure `a62b6d363dd472745dbee18f551089d5d8fca6d36dec9a649f6dc48053bb9895`.
- KC01 invocation `c8d386af8f0e4b388d533cd5eda848a1`, student `kc01/round10.bin`, SHA-256 `819c7f521baff6c9c1de83432782d1d77792547e60acc851c2d09a3a1ac25189`.
- Aborted KC01 panel `5e95fc4430c24fccab6c79e6b526ce5a`, pin `43b7e77ce2f7d67f8421f2bbed08d6e004f0889904e72ff72f540498e91e8ea4`. A transcription process using 1,454 MiB triggered the GPU guard. Four of 22 batches written, 992 games excluded, no scoring or restart. KC02 binds all four hashes, keeps models and scorer unchanged, uses new seeds for every task and parity check, and waits up to 120 seconds for transient occupancy at batch boundaries.
- KC02 invocation `caa63457c74e497a89bbdead9f428047`. With local artifacts installed, use the RL venv from repository root with CUDA hidden, TF32 override zero, one numeric thread and bytecode disabled. These commands do not launch games.

```sh
d=train/research/consolidate
python -B "$d/test_distill.py"
python -B "$d/run.py" verify --pin 9e87b1d47ca6125cde51d3a3cb5be2d36b891dbe5a21ad85106d3e1ee02c4ade --seal 1a5971d956e735559293465471c54b5182750acc269c9ede1b6edd621a6cc3c1
python -B "$d/film.py" | diff -u "$d/film.json" -
seal=4050cd0462362fb2262438e76c17f7a938a06a8f6af42e87c9a8c65e8e1c719e
python -B "$d/fresh.py" verify --pin 0f78aecb7636b7acb5b440de389c4ae6afb484a4f41806e5dc4404fffe46138e --receipt "$seal"
python -B "$d/check_games.py" "$seal"
```
