# KB07 secondary analysis · Which decisions account for the effect?

Define before inspecting any [KB07](KB07.md) outcomes. The original primary and decision remain unchanged. Apply only after clean closure and both verifiers pass. Use `kb07_follow.py P C` on CPU in the same environment.

Keep all 2,976 paired starts, including every unedited pair. Summarize the first Bow-slot activation in decisions 0–148 and the reasons for no change. Count the following events for each **edited** pair.

- Did a window strictly before the cast contain only a single Drill activation with matching controller IDs and identifiable self slots? Group all others together. This is a history marker. Drill can have occurred long before Bow, and ambiguous rows can conceal a cast.
- How far did the sampled release direction differ from the current opponent bearing? Fold nonzero codes on the 255-direction circle. Split into at most 45 degrees, above 45 through 90, and above 90. Keep neutral code zero separate. A large angle can serve movement, lead or recoil. The quantity measures a difference from the direct bearing without judging aiming accuracy.
- In the six decisions starting at release, sum pilot arrows and fatal arrow hits up to termination for each arm. Also count arrows in the decision immediately after release. These are timing counts, without identifying the arrow responsible for a hit. Count outcomes by the end of this 24-tick window, with unfinished games contributing zero signed points.

For each partition report raw starts edited, better, worse and tied outcomes, 24-tick counts, and contributions to the terminal and local changes. For the local change, use the same release-relative deadline in both arms, through tick 4 × (release index + 6). For both changes, use the signed win-minus-loss difference times 50 divided by **all starts**. Sum each contribution inside its map before estimating 1.96 standard errors across 124 maps. Verify each partition sums back to the primary effect. Also contrast Drill before Bow in the assigned slot order against Bow before Drill on paired maps, using all 1,488 starts on each side. Keep both rival splits. No outcome-selected subgroup, policy change, rerun or pooling.

A change within the 24-tick window can also reflect movement and recoil. Differences between history or angle groups cannot establish that changing the history or group would help. Follow up any lead only on fresh starts.
