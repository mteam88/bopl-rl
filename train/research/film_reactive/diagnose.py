"""Independent short traces using native continuous draws after each forced input."""

from react import (
    LIMIT,
    META,
    PACKETS,
    PATHS,
    ExitStack,
    Path,
    TemporaryDirectory,
    advance,
    c,
    counts,
    json,
    layout,
    manifest,
    np,
    prefix,
    sampler_offset,
    setup,
)


def summary(w):
    data = w.state
    me = data.players[1]
    platform = [
        e.id
        for e in data.entities[: data.header.entity_count]
        if e.kind == 2 and e.reserved0 == 14 and e.flags & 1
    ]
    return {
        "bot_xy": [round(v / 2**32, 3) for v in (me.x, me.y)],
        "counts": counts(w),
        "platform_entities": platform,
    }


def inspect(w, agents, start, seq):
    prefix(w, agents, 0, start)
    old = summary(w)
    assert not old["platform_entities"]
    report = {"before": old, "transitions": [], "choice": seq}
    for t in range(start, start + 120):
        wire = c.state_bytes(w.state)
        j = (t - start) // 4
        pair = [
            advance(a, wire, t, seq[j] if i and j < len(seq) and t % 4 == 0 else None)
            for i, a in enumerate(agents)
        ]
        if t == start:
            a = agents[1]
            slots = a.observation[layout.V4_SLOT_OFFSET : layout.V4_SLOT_OFFSET + 54].reshape(3, 18)
            assert list(slots[:, 17]) == [16, 28, 14]
            logits = a.logits[256:272].astype(float)
            assert a.mask[256:272].all()
            prob = np.exp(logits - logits.max())
            prob /= prob.sum()
            report.update(
                ready=slots[:, 6:8].astype(int).tolist(),
                buttons=prob.tolist(),
                beam_bit=float(prob[np.arange(16) & 4 != 0].sum()),
            )
        w.step(pair)
        new = summary(w)
        if (
            t - start in (3, 7, 8, 9, 10, 11, 12, 15, 19, 59, 119)
            or w.ended
            or any(new[k] != old[k] for k in ("counts", "platform_entities"))
        ):
            report["transitions"].append(dict(t=t, pair=pair, **new))
        old = new
        if w.ended:
            report.update(end=t + 1)
            break
    return report


def main():
    hashes = manifest()
    with TemporaryDirectory(dir="/tmp") as folder:
        offset = sampler_offset(Path(folder))
        for role in PATHS:
            for start, seq in (
                [(2220, [])]
                if role != "student"
                else [
                    (2172, [(255, 15)]),
                    (2172, [(255, 11)]),
                    (2220, []),
                    (2220, [(129, 0)]),
                    (2220, [(129, 0)] * 2 + [(129, 8)]),
                    (2220, [(129, 0)] * 3 + [(129, 8)]),
                ]
            ):
                with ExitStack() as stack:
                    w = stack.enter_context(
                        c.ReplayWorld(
                            META,
                            "/dev/null",
                            limit=LIMIT,
                            warmup_ticks=240,
                            game=c.SIMS["q32"],
                            check_identity=False,
                        )
                    )
                    agents = [setup(stack, name, i, offset) for i, name in enumerate(("parent", role))]
                    print(
                        json.dumps(
                            dict(
                                role=role,
                                start=start,
                                film=PACKETS[start][1],
                                **inspect(w, agents, start, seq),
                            )
                        ),
                        flush=True,
                    )
    assert hashes == manifest()


if __name__ == "__main__":
    main()
