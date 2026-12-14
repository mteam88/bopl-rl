"""Plans for react.py, in discovery order. Each packet lasts four ticks."""

import json
import sys


def group(a, b, rows):
    return {
        "roles": [a, b],
        "cases": [
            {"start": t, "seeds": [s, s + n], "sequences": actions, "horizon": h}
            for t, s, n, actions, h in rows
        ],
    }


STAGES = (
    "scout",
    "base",
    "aim",
    "combo",
    "late",
    "dodge",
    "full",
    "rob",
    "action",
    "bit",
    "release",
    "timing",
)


def panel(stage):
    pilots = [("parent", "student"), ("d9", "d9")]
    if stage == "scout":
        tests = [[]] + [[[255, b]] for b in (11, 15, 9, 5, 1, 8, 4, 0)]
        return [group(a, b, [(2172, 7000, 8, tests, 200)]) for a, b in pilots]
    if stage == "base":
        tests = [[], [[255, 15]], [[255, 11]]]
        return [
            {"roles": [a, b], "cases": [{"start": 2172, "seeds": [7111, 7127], "sequences": tests}]}
            for a, b in pilots
        ]
    if stage == "aim":
        tests = [[[i, 15]] * 25 for i in (*range(1, 21), *range(248, 256))]
        return [group("parent", "student", [(2172, 7220, 2, tests, 150)])]
    if stage == "combo":
        tests = [
            [[1, b]] + [[1, 0]] * (n - 1) + [[a, 4]] * 37
            for b, delays in [(1, [2, 5, 8, 11, 14, 17, 20]), (9, [12, 18, 24])]
            for n in delays
            for a in (240, 245, 250, 255, 5, 10)
        ]
        return [group("parent", "student", [(2172, 7300, 1, tests, 256)])]
    if stage == "late":
        tests = [[]] + [
            [[a, b]] * n
            for a, b, n in [
                (96, 15, 12),
                (1, 0, 10),
                (129, 0, 10),
                (1, 8, 10),
                (129, 8, 10),
                (65, 8, 10),
                (192, 8, 10),
            ]
        ]
        return [
            group(
                "parent",
                "student",
                [(t, 7400, 2, tests, 116) for t in [2180, 2196, 2204, 2208, 2212, 2216, 2220, 2224, 2228]],
            )
        ]
    left = [[129, 0]]
    platform = [[129, 8]]
    if stage == "dodge":
        tests = [[], [[96, 15]], platform * 3] + [left * n for n in (1, 2, 3, 4, 6, 10)]
        tests += [left * n + platform for n in (2, 3, 4, 5, 6, 8, 10)] + [
            [[i, 0]] * 5 for i in [97, 113, 145, 161]
        ]
        return [group(a, b, [(2220, 7500, 5, tests, 100)]) for a, b in pilots + [("teacher", "student")]]
    if stage == "full":
        tests = [[], [[95, 15]], left * 2 + platform, left, left * 4, left * 3 + platform]
        return [
            group(a, b, [(2220, seed, n, tests, 10800)])
            for a, b, seed, n in [
                ("parent", "student", 8000, 20),
                ("d9", "d9", 8100, 12),
                ("teacher", "student", 8200, 12),
            ]
        ]
    if stage == "rob":
        tests = [
            [],
            left,
            left * 4,
            left * 3 + platform,
            [[1, 0]],
            [[0, 0]],
            platform * 3,
            [[129, 1]],
            [[1, 1]],
            [[129, 0], [1, 0]],
            [[1, 0], [129, 0]],
        ] + [[[a, 0]] for a in [65, 97, 113, 145, 161, 193]]
        return [
            group("parent", "student", [(t, 8400, 5, tests, 84) for t in [2208, 2212, 2216, 2220, 2224]])
        ]
    cross = [("parent", "student"), ("parent", "teacher"), ("parent", "parent"), ("d9", "d9")]
    if stage == "action":
        tests = [[], [[95, 15]], [[95, 11]], [[95, 4]], [[95, 0]], [[95, 8]], left]
        return [
            group(a, b, [(2216, 8500, 8, [[], [[98, 15], [129, 0]]], 84), (2220, 8500, 8, tests, 84)])
            for a, b in cross
        ]
    if stage == "release":
        return [
            group(a, b, [(2220, 9000 + i * 100, 12, [[[95, 0]]], 10800)]) for i, (a, b) in enumerate(cross)
        ]
    if stage == "bit":
        return [
            group(a, b, [(2220, 9000 + i * 100, 12, [[], [[95, 15]], [[95, 11]]], 10800)])
            for i, (a, b) in enumerate(cross)
        ]
    if stage == "timing":
        return [
            group(
                a,
                b,
                [
                    (2216, 9600 + 10 * i, 8, [[], [[98, 15], [95, 0]], [[95, 0]]], 84),
                    (2220, 9600 + 10 * i, 8, [[], [[95, 0]]], 84),
                    (2224, 9600 + 10 * i, 8, [[], [[95, 0]]], 84),
                ],
            )
            for i, (a, b) in enumerate(cross)
        ]
    raise ValueError(stage)


if __name__ == "__main__":
    print(json.dumps(panel(sys.argv[1])))
