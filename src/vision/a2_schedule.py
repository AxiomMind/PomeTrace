"""Resource estimates from previously published counts only. Never schedules a job."""
import json
import math

from .a2_archive_plan import BASE, BYTES, COUNTS, GIB
from .a2_fold import PILOT_SECONDS
from .a2_sources import EVAL_COUNTS
from .a2_train import SEEDS

SECONDS = 1583.1456623077393 / 773
RESERVE = 3 * GIB
SLOT = 45


def comparisons():
    """Planned comparisons only. No data, model, GPU or metric access."""
    return [dict(fold=f, seed=seed, method=method, cutoff=10,
                 pair=f"fold_{f}/seed_{seed}", training_allowed=False,
                 scoring_allowed=False)
            for f in range(1, 6) for seed in SEEDS
            for method in ("A2-1", "A2-2", "A2-3", "A2-4")]


def estimate(n):
    return dict(frames=n, npz_bytes=n * BYTES, gib=round(n * BYTES / GIB, 3),
                minutes=round(n * SECONDS / 60, 1),
                pilot_minutes=round(n * PILOT_SECONDS / 60, 1))


def schedule():
    # Keep original + projected changed frames. One extra full copy at a time.
    retained = 0
    train = []
    for fold, n in COUNTS.items():
        size = estimate(n)
        raw = size["npz_bytes"]
        revised = math.ceil(n * 233 / 773)
        retained += raw + revised * BYTES
        train.append(dict(fold=fold, **size, role="train", slot_minutes=SLOT,
                          projected_revisions=revised,
                          peak_with_staging_gib=round((retained + raw + RESERVE) / GIB, 3),
                          work_free_required_bytes=2 * raw + revised * BYTES + RESERVE))
    return dict(schema="a2-schedule-v1", baseline=BASE, cutoff=10, layout="a2",
                refit_layout="joint_npz", refit_fold=0, refit_included=False,
                train=train, train_total=estimate(sum(COUNTS.values())),
                evaluation=[dict(fold=i, role="eval", windows=n // 3, **estimate(n))
                            for i, n in enumerate(EVAL_COUNTS, 1)],
                eval_total=estimate(sum(EVAL_COUNTS)), reserve_bytes=RESERVE,
                comparisons=comparisons(), extraction_allowed=False,
                training_allowed=False, scoring_allowed=False)


def check_space(fold, free_bytes, *, revised_frames, extra_bytes=0):
    """Fresh bytes needed for this fold before starting; no assumed deletion."""
    if (type(fold) is not int or fold not in COUNTS
            or any(type(x) is not int or x < 0 for x in (free_bytes, revised_frames, extra_bytes))
            or revised_frames > COUNTS[fold]):
        raise ValueError("Invalid fold or storage input")
    needed = (2 * COUNTS[fold] + revised_frames) * BYTES + RESERVE + extra_bytes
    if needed > free_bytes:
        raise OSError("Insufficient free space: pause for archive or quota coordination")
    return needed


if __name__ == "__main__":
    print(json.dumps(schedule(), indent=2))
