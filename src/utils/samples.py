from dataclasses import dataclass

import numpy as np
import python_anesthesia_simulator as pas
from AReS import DisturbanceType, VolumeStatus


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


def sample_intubation(start_intubation, rng):
    duration = rng.integers(30, 2.5 * 60)  # min 30 seconds, max 2.5 min
    severity = [
        rng.integers(5, 20),  # effect on DoH
        rng.integers(20, 45),  # effect on HR
        rng.integers(20, 40),  # effect on MAP
    ]
    return {start_intubation: (DisturbanceType.INTUBATION, duration, severity)}, {
        "Intubation": start_intubation
    }


def sample_surgical_stimuli(surgery_start, surgery_duration, rng):
    surgery_end = surgery_start + surgery_duration
    stimuli = {}
    surgery_events = {"Surgery done": surgery_end}

    amount_incisions = rng.integers(1, 4)  # max 3 incisions

    cursor = surgery_end

    for i in range(amount_incisions):
        suture_duration = rng.integers(2 * 60, 4 * 60)  # between 2 and 4 min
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
        surgery_events[f"Suture {amount_incisions - i}"] = suture_start

        cursor = suture_start

        incision_duration = rng.integers(30, 3 * 60)  # incision between 0.5 and 3 min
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
            manipulation_duration = min(
                rng.integers(5 * 60, 15 * 60), 0.6 * remainder_duration
            )  # max 15 min, or max 60% of remainder time
            manipulation_start = cursor - manipulation_duration
            incision_start = manipulation_start - incision_duration
            cursor = incision_start

        stimuli[incision_start] = (
            DisturbanceType.INCISION,
            incision_duration,
            incision_severity,
        )
        surgery_events[f"Incision {amount_incisions - i}"] = incision_start
        stimuli[manipulation_start] = (
            DisturbanceType.SKIN_MANIPULATION,
            manipulation_duration,
            manipulation_severity,
        )

    return stimuli, surgery_events


def sample_blood_loss_episode(rng):
    sv = round(rng.uniform(0.6, 0.9), 2)
    co = round(rng.uniform(0.7, 0.9), 2)
    map_ratio = round(rng.uniform(0.7, 0.95), 2)
    hr = round(rng.uniform(1.1, 1.5), 2)

    return CustomVolumeStatus(value={"sv": sv, "co": co, "map": map_ratio, "hr": hr})


def give_transfusion():
    return VolumeStatus.NORMOVOLEMIA


def sample_blood_losses(surgery_start, surgery_duration, rng):
    surgery_end = surgery_start + surgery_duration
    amount_blood_losses = rng.integers(1, 4)
    volume_status = {}
    volume_events = {}

    cursor = surgery_end
    for i in range(amount_blood_losses):
        blood_loss = sample_blood_loss_episode(rng)

        remainder_duration = cursor - surgery_start
        remainder_half_time = int(surgery_start + remainder_duration / 2)

        # leave at least other remaind half for other blood losses
        blood_loss_start = rng.integers(remainder_half_time, cursor)
        blood_loss_end = rng.integers(blood_loss_start + 1, cursor)

        if i == amount_blood_losses - 1:
            blood_loss_start = rng.integers(
                surgery_start, cursor - 60
            )  # give at least one minute time left to give tranfusion

        blood_loss_end = rng.integers(blood_loss_start + 1, cursor)
        cursor = blood_loss_start

        volume_status[blood_loss_start] = blood_loss
        volume_events["Blood loss"] = blood_loss_start
        volume_status[blood_loss_end] = give_transfusion()
        volume_events["Transfusion"] = blood_loss_end

    return volume_status, volume_events


def add_noise(value, name, std, rng):
    result = max(0, value + rng.normal(loc=0, scale=std))
    if name.lower() in ("bis", "wav"):
        return min(100, result)
    return result


def create(age, height, weight, sex, map_base, hr_base, co_base):
    return pas.Patient(
        patient_characteristic=[age, height, weight, sex],
        map_base=map_base,
        hr_base=hr_base,
        co_base=co_base,
    )


# PAS
def create_random(seed):
    age = np.random.randrange(18, 70)
    height = np.random.randrange(155, 195)
    weight = height + np.random.randrange(-15, 25)
    sex = np.random.randrange(0, 1)
    map_base = np.random.randrange(55, 90)
    hr_base = np.random.randrange(0, 1)
    co_base = round(np.random.uniform(4, 8))

    return pas.Patient(
        patient_characteristic=[age, height, weight, sex],
        map_base=map_base,
        hr_base=hr_base,
        co_base=co_base,
    )


def get_parameters(simulator):
    df = simulator.dataframe
    return {"bis": df["BIS"], "hr": df["HR"], "map": df["map"]}
