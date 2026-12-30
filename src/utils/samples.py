from collections import defaultdict
from dataclasses import dataclass

from AReS import DisturbanceType, VolumeStatus
import itertools


# AReS
@dataclass(frozen=True)
class CustomVolumeStatus:
    value: dict


def sample_demographics(rng):
    height = rng.integers(155, 195)
    bmi = float(rng.uniform(17.5, 35.0))
    height_m = height / 100.0
    weight = round(bmi * (height_m**2))
    age = rng.integers(18, 70)
    sex = rng.integers(0, 2)

    return [height, weight, age, sex, bmi]


def merge_events(events1, events2):
    merged = defaultdict(list)
    for events in (events1, events2):
        for k, v in events.items():
            merged[k].extend(v)
    return merged


def sample_time(time, std, rng):
    return int(rng.normal(loc=time, scale=std))


def sample_intubation(start_intubation, rng):
    duration = rng.integers(30, 2.5 * 60)  # min 30 seconds, max 2.5 min
    severity = [
        rng.integers(5, 20),  # effect on DoH
        rng.integers(20, 45),  # effect on HR
        rng.integers(20, 40),  # effect on MAP
    ]
    return {start_intubation: (DisturbanceType.INTUBATION, duration, severity)}, {
        start_intubation: ["Intubation"]
    }


def sample_surgical_stimuli(surgery_start, surgery_duration, rng):
    surgery_end = surgery_start + surgery_duration
    stimuli = {}
    surgery_events = defaultdict(list)
    surgery_events[surgery_end].append("Surgery done")

    amount_incisions = rng.integers(1, 4)  # max 3 incisions

    cursor = surgery_end

    for i in range(amount_incisions):
        suture_duration = rng.integers(1 * 60, 4 * 60)  # between 1 and 4 min
        incision_duration = rng.integers(30, 3 * 60)  # incision between 0.5 and 3 min

        # need room for suture + incision + at least 60 s of manipulation
        if i > 0 and cursor - surgery_start < suture_duration + incision_duration + 60:
            break

        suture_severity = [
            rng.integers(2, 8),  # DoH
            rng.integers(2, 12),  # HR
            rng.integers(2, 12),  # MAP
        ]
        suture_start = cursor - suture_duration
        stimuli[suture_start] = (
            DisturbanceType.SUTURE,
            suture_duration,
            suture_severity,
        )
        surgery_events[suture_start].append(f"Suture {amount_incisions - i}")

        cursor = suture_start

        incision_severity = [
            rng.integers(10, 25),
            rng.integers(15, 30),
            rng.integers(15, 40),
        ]

        manipulation_severity = [
            rng.integers(5, 15),
            rng.integers(5, 20),
            rng.integers(5, 25),
        ]

        if i == amount_incisions - 1:
            # last manipulation to add, use remainder of operation for its incision and manipulation length
            incision_start = surgery_start

            manipulation_start = incision_start + incision_duration
            manipulation_duration = cursor - manipulation_start
        else:
            remainder_duration = cursor - surgery_start - incision_duration
            manipulation_duration = int(
                min(rng.integers(5 * 60, 15 * 60), 0.6 * remainder_duration)
            )  # max 15 min, or max 60% of remainder time
            manipulation_start = cursor - manipulation_duration
            incision_start = manipulation_start - incision_duration
            cursor = incision_start

        stimuli[incision_start] = (
            DisturbanceType.INCISION,
            incision_duration,
            incision_severity,
        )
        surgery_events[incision_start].append(f"Incision {amount_incisions - i}")
        stimuli[manipulation_start] = (
            DisturbanceType.SKIN_MANIPULATION,
            manipulation_duration,
            manipulation_severity,
        )

    # safety check for overlap
    items = sorted(stimuli.items())
    for (s1, v1), (s2, v2) in itertools.pairwise(items):
        assert s1 + v1[1] <= s2, (
            f"overlap: {s1} {v1[0]} dur={v1[1]} vs next {s2} {v2[0]}"
        )

    return stimuli, surgery_events


def sample_blood_loss_episode(rng):
    sv = round(rng.uniform(0.6, 0.9), 2)
    co = round(rng.uniform(0.7, 0.9), 2)
    map_ratio = round(rng.uniform(0.6, 0.9), 2)
    hr = round(rng.uniform(1.15, 1.5), 2)

    return CustomVolumeStatus(value={"sv": sv, "co": co, "map": map_ratio, "hr": hr})


def give_transfusion():
    return VolumeStatus.NORMOVOLEMIA


def _snap(t, step):
    return int(round(t / step) * step)


def sample_blood_losses(surgery_start, surgery_duration, rng, t_s=10):
    surgery_end = surgery_start + surgery_duration
    amount_blood_losses = rng.integers(1, 4)
    volume_status = {}
    volume_events = defaultdict(list)

    cursor = surgery_end
    for i in range(amount_blood_losses):
        blood_loss = sample_blood_loss_episode(rng)

        if i == amount_blood_losses - 1:
            lower = surgery_start
        else:
            lower = int(
                surgery_start + (cursor - surgery_start) / 2
            )  # leave at least half of remainder for other blood losses

        upper = cursor - 60  # leave at least a minute for transfusion

        if upper <= lower:
            break  # no room left for blood loss

        blood_loss_start = rng.integers(lower, upper)
        blood_loss_end = rng.integers(blood_loss_start + 1, cursor)

        blood_loss_start = _snap(blood_loss_start, t_s)
        blood_loss_end = min(
            _snap(blood_loss_end, t_s), _snap(cursor, t_s) - t_s
        )  # never reaches cursor
        blood_loss_end = max(
            blood_loss_end, blood_loss_start + t_s
        )  # always after start

        cursor = blood_loss_start

        volume_status[blood_loss_start] = blood_loss
        volume_events[blood_loss_start].append("Blood loss")
        volume_status[blood_loss_end] = give_transfusion()
        volume_events[blood_loss_end].append("Transfusion")

    return volume_status, volume_events


def add_noise(value, name, std, rng):
    result = max(0, value + rng.normal(loc=0, scale=std))
    if name.lower() in ("bis", "wav"):
        return min(100, result)
    return result
