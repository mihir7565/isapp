"""
Constants and type definitions for the Inference API.
"""
from typing import Literal

Status = Literal["normal", "warning", "critical", "regression_critical"]

severityRank: dict[Status, int] = {"normal": 0, "warning": 1, "regression_critical": 2, "critical": 3}
rankToStatus: dict[int, Status] = {v: k for k, v in severityRank.items()}

accidentTypeByStatus: dict[Status, str] = {
    "normal": "no incident",
    "warning": "process deviation (early warning)",
    "regression_critical": "predicted high-risk condition",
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
    "regression_critical": (
        "in 30 mins the {parameter_label} reading will go critical and cause unprecedented issues. "
        "current reading for {equipment} at {industry_type} is {parameter_value}."
    ),
}
