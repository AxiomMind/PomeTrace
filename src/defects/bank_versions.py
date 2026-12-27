"""Content dependencies for leave-tree-out banks. No features or labels are opened here."""
from .subspace import fingerprint, require, tree, valid_sha, week_number


def bank_versions(groups, frame_pins, *, fold, context_sha256):
    """Bind each query to its ordered history and to the exact version of its bank.

    groups is the result of bank_groups. Pass one identity digest per *required*
    key, including bank-only frames. The caller validates the source and permissions.
    """
    require(type(fold) is int and 1 <= fold <= 5 and valid_sha(context_sha256)
            and groups and all(valid_sha(h) for h in frame_pins.values()),
            "Invalid bank version context or frame digest")
    used, seen = set(), set()
    banks, windows = [], []

    def identities(keys):
        require(all(k in frame_pins for k in keys), "Missing bank or history version")
        used.update(keys)
        return [[f, w, frame_pins[f, w]] for f, w in keys]

    for (t, q), (queries, members) in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1] or 0)):
        require(type(t) is int and 3 <= t <= 10 and
                (q is None if t == 10 else type(q) is int and 1 <= q <= 10),
                "Invalid origin or excluded tree")
        require(queries and members and len(set(members)) == len(members),
                "Empty query set or missing/duplicate bank members")
        excluded = {tree(f) for f in queries}
        require((q is None or excluded == {q})
                and all(tree(f) not in excluded and week_number(w) <= t - 2 for f, w in members),
                "Query tree or future frame in normal bank")
        roster = sorted(members)
        bank = dict(fold=fold, origin=t, exclude=q, cutoff=t-2, count=len(roster),
                    members_sha256=fingerprint(roster), inputs_sha256=fingerprint(identities(roster)))
        bank_pin = fingerprint([context_sha256, bank])
        banks.append(dict(bank, bank_sha256=bank_pin))
        for f in sorted(queries):
            require((f, t) not in seen, "Repeated query window")
            seen.add((f, t))
            history = [(f, f"week_{i:02d}") for i in range(t-2, t+1)]
            history_pin = fingerprint(identities(history))
            windows.append(dict(fruit_id=f, origin=t, history_sha256=history_pin,
                                bank_sha256=bank_pin, window_sha256=fingerprint([bank_pin, history_pin])))
    require(used == frame_pins.keys(), "Unexpected frame outside bank and window dependencies")
    return dict(schema="b2-bank-versions-v1", fold=fold, context_sha256=context_sha256,
                frames=len(used), groups=banks, windows=windows)
