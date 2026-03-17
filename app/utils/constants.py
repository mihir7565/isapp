"""
Constants and type definitions for the Inference API.
"""
from typing import Literal

Status = Literal["normal", "warning", "critical"]

severityRank: dict[Status, int] = {"normal": 0, "warning": 1, "critical": 2}
rankToStatus: dict[int, Status] = {v: k for k, v in severityRank.items()}

accidentTypeByStatus: dict[Status, str] = {
    "normal": "no incident",
    "warning": "process deviation (early warning)",
    "critical": "high-risk condition",
}

messageTemplateByStatus: dict[Status, str] = {
    "normal": (
        "operating readings are within expected bounds for {equipment} at {industry_type}. "
        "{parameter_label} is at {parameter_value}. continue routine monitoring and housekeeping."
    ),
    "warning": (
        "a warning-level deviation was detected for {equipment} at {industry_type}. "
        "{parameter_label} is at {parameter_value}. monitor closely and schedule inspection."
    ),
    "critical": (
        "a critical condition was detected for {equipment} at {industry_type}. "
        "{parameter_label} is at {parameter_value}. immediate action is required to reduce risk."
    ),
}
