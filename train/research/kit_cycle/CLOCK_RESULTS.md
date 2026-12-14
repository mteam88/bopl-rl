# The clock moves both policies, with little change in their disagreement

On 340,237 voluntary decisions from 2,976 Bow openings the two policies' button distributions differed by **2.401 ± 0.112 percentage points** under the full clock. Substituting the 640-tick clock from the start changed that distance by **−0.017 ± 0.051 points**. There is little evidence the short clock hid a large disagreement on these histories.

[Registered probe](CLOCK.md) · [Readout](kb04_clock.json) · [Source](clock_probe.py) · [Opening activations](KB04_RESULTS.md)

## Distance between button distributions

Total variation over 16 masked button choices, in percentage points. Each eligible decision counts equally, so longer openings contribute more. Half-widths are 1.96 standard errors clustered over 124 maps. Each actor used its own recurrent state at each horizon.

| Clock | Student shift from full | Teacher shift from full | Student vs teacher | Change in gap |
|---|---:|---:|---:|---:|
| 10,800 | — | — | 2.401 ± 0.112 | — |
| 2,560 | 0.530 ± 0.029 | 0.499 ± 0.029 | 2.397 ± 0.112 | −0.004 ± 0.012 |
| 640 | 3.012 ± 0.158 | 2.845 ± 0.151 | 2.384 ± 0.112 | −0.017 ± 0.051 |

For the 640 clock the change in gap was −0.043 ± 0.064 against DC and +0.009 ± 0.086 against R2. The same average distance can occur with different mistakes. On the 324,899 voluntary decisions following no ability buttons, the student exceeded the teacher's probability of requesting any ability by 0.180 ± 0.042 points on the full clock. Multiple-button requests accounted for 0.170 ± 0.042. The 640 clock increased that excess by 0.036 ± 0.022 points. The student already starts more often at the intended horizon. Fixing time inputs alone has little support as an explanation of the gap.

## Checks and limits

The probe regenerated both players' complete inputs and telemetry for all twelve student tapes through termination or tick 600. All actor and reference checks passed. A separate count directly from tape masks and preceding button codes matched all 362,768 live rows, including 2,976 initial, 19,555 forced, zero locked and 340,237 voluntary. Initial clock effects were exactly zero, as expected. No action in the simulator was changed. The estimates do not cover aim, hold duration, a different sequence of actions, retraining, other kits or win rates. Keep the full observation clock for future opening studies. Prioritize the Brawl retention test over retraining on the clock hypothesis alone.

Reproduce in the environment specified in [KB04](KB04.md) with `clock_probe.py a5f78fc7b985a62c7a5a46978a13880d85e8016f18410db2aab02cf69805cbab`. Source SHA-256 `be7a35bb3cf35e5d92cd1bbfba8e6baa9a7a1adaa4018492ef2e4bd5c1d76b30`. Output SHA-256 `86f48c593509fa5bf396f0b5f97d949cc40388ea9face0b6576f5d2a059be666`.
