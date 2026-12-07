from typing import List

STANDARD_LEADS: List[str] = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6"
]

LEAD_TO_ID = {lead: idx for idx, lead in enumerate(STANDARD_LEADS)}
ID_TO_LEAD = {idx: lead for lead, idx in LEAD_TO_ID.items()}


def canonicalize_lead_name(name: str) -> str:
    """
    Convert lead-name variants to the standard lead naming used
    throughout the project.

    Example:
        AVR -> aVR
        AVL -> aVL
        AVF -> aVF
    """
    name = str(name).strip()
    upper = name.upper()

    aliases = {
        "I": "I",
        "II": "II",
        "III": "III",
        "AVR": "aVR",
        "AVL": "aVL",
        "AVF": "aVF",
        "V1": "V1",
        "V2": "V2",
        "V3": "V3",
        "V4": "V4",
        "V5": "V5",
        "V6": "V6",
    }

    return aliases.get(upper, name)


def lead_count_group(k: int) -> int:
    if k == 1:
        return 0
    if k == 2:
        return 1
    if 3 <= k <= 4:
        return 2
    if 5 <= k <= 6:
        return 3
    if 7 <= k <= 9:
        return 4
    if 10 <= k <= 11:
        return 5
    if k == 12:
        return 6

    raise ValueError(f"Invalid number of leads: {k}")