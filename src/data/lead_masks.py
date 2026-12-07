from typing import List
import random
from .leads import STANDARD_LEADS


def sample_lead_subset(min_leads: int = 1, max_leads: int = 12) -> List[str]:
    if not (1 <= min_leads <= max_leads <= 12):
        raise ValueError("Require 1 <= min_leads <= max_leads <= 12.")
    k = random.randint(min_leads, max_leads)
    return sorted(random.sample(STANDARD_LEADS, k), key=STANDARD_LEADS.index)


def predefined_masks() -> dict[str, List[str]]:
    return {
        "full_12": STANDARD_LEADS.copy(),
        "limb_6": ["I", "II", "III", "aVR", "aVL", "aVF"],
        "precordial_6": ["V1", "V2", "V3", "V4", "V5", "V6"],
        "two_lead_I_II": ["I", "II"],
        "three_lead_I_II_V2": ["I", "II", "V2"],
        "single_II": ["II"],
    }
