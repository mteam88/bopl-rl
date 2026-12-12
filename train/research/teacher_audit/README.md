# Tch01 · skip imitation

December 12, 2026. [Frozen screen](../teacher_screen/README.md) · [full results](report.json). Neither W4 specialist meets both criteria. Both beat the S3 starting policy but neither shows a gain over 142B playing the exact same kits. This does **not** establish inferiority or equivalence to 142B. The separate D01 fresh-response hypothesis is still open.

5,952 simulator games against the same frozen 142B rival. Matched maps, four ordered kits per family and both seats; 992 games per pilot per family. D0 both seats. Score = wins + half draws, divided by games. Intervals in percentage points, simultaneous 95% over four contrasts, 124 map clusters. One trained realization per family, not a training variance estimate.

|W4 minus pilot|Score difference [interval]|Late games as draws|
|---|---:|---:|
|Close Brawl − S3|+6.10 [+1.22, +10.97]|+6.60|
|Close Brawl − 142B|−1.16 [−5.76, +3.44]|−0.71|
|Magnet Pull − S3|+9.58 [+4.91, +14.24]|+9.43|
|Magnet Pull − 142B|−4.44 [−8.96, +0.09]|−1.92|

The 142B control scores 67.69% and 69.86% against itself with the same matchup advantages. Raw win rates without that control would have suggested a teacher where we don't have evidence for one. No human strength inference.

Independent reconstruction from all 24 raw blocks checked schedule, input/model hashes, receipts, S3 parentage, effects and gates. CPU `screen.py score` also matched the parsed summary exactly. Invocation `0767a22c87bc49de8f921c2d2039d6c7`, pin `accf0c40c7f1444adaa565a32eb71b06c7ce6b76b4a69c771f126663ad6e76fe`, original summary SHA256 `822c1291b6c33c4db9d290ea5d31f7daa21d93f51c312c2bdc4a25edae518e7d`, receipt `a8e0aeb76c4261726ec2d31a2b6c1142aee2b7c6553e3ac60d4c54e74bb574f7`.
