from __future__ import annotations

import math
import random
from typing import Any, Dict, List

DEFAULT_NUM_NODES = 16
DEFAULT_GPUS_PER_NODE = 8
DEFAULT_RATE_PER_GPU_HR = 2.0
DEFAULT_HOURS_PER_MONTH = 730
DEFAULT_OPEX = 35000.0
DEFAULT_DEBT_SERVICE = 120000.0
DEFAULT_COVENANT = 1.20
DEFAULT_SLA_TIER1_THRESHOLD = 0.99
DEFAULT_SLA_TIER1_CREDIT = 0.10
DEFAULT_SLA_TIER2_THRESHOLD = 0.95
DEFAULT_SLA_TIER2_CREDIT = 0.25

_BASE_TEMPS = [62, 64, 61, 63, 65, 62, 60, 64, 63, 61, 62, 66, 63, 61, 64, 62]
_BASE_UTILS = [
    0.93, 0.95, 0.91, 0.94, 0.92, 0.96, 0.93, 0.92,
    0.94, 0.95, 0.91, 0.93, 0.94, 0.92, 0.95, 0.93,
]


def _clean_number(value: float) -> int | float:
    rounded = round(value, 2)
    if abs(rounded - round(rounded)) < 1e-9:
        return int(round(rounded))
    return rounded


class TripwireEngine:
    def __init__(self) -> None:
        self.num_nodes: int = DEFAULT_NUM_NODES
        self.gpus_per_node: int = DEFAULT_GPUS_PER_NODE
        self.rate_per_gpu_hr: float = DEFAULT_RATE_PER_GPU_HR
        self.hours_per_month: float = DEFAULT_HOURS_PER_MONTH
        self.opex: float = DEFAULT_OPEX
        self.debt_service: float = DEFAULT_DEBT_SERVICE
        self.covenant: float = DEFAULT_COVENANT
        self.sla_tier1_threshold: float = DEFAULT_SLA_TIER1_THRESHOLD
        self.sla_tier1_credit: float = DEFAULT_SLA_TIER1_CREDIT
        self.sla_tier2_threshold: float = DEFAULT_SLA_TIER2_THRESHOLD
        self.sla_tier2_credit: float = DEFAULT_SLA_TIER2_CREDIT
        self.nodes: List[Dict[str, Any]] = []
        self.reset()

    def reset(self) -> Dict[str, Any]:
        self.num_nodes = DEFAULT_NUM_NODES
        self.gpus_per_node = DEFAULT_GPUS_PER_NODE
        self.rate_per_gpu_hr = DEFAULT_RATE_PER_GPU_HR
        self.hours_per_month = DEFAULT_HOURS_PER_MONTH
        self.opex = DEFAULT_OPEX
        self.debt_service = DEFAULT_DEBT_SERVICE
        self.covenant = DEFAULT_COVENANT
        self.sla_tier1_threshold = DEFAULT_SLA_TIER1_THRESHOLD
        self.sla_tier1_credit = DEFAULT_SLA_TIER1_CREDIT
        self.sla_tier2_threshold = DEFAULT_SLA_TIER2_THRESHOLD
        self.sla_tier2_credit = DEFAULT_SLA_TIER2_CREDIT
        self.nodes = [
            {
                "id": i + 1,
                "healthy": True,
                "temp_c": _BASE_TEMPS[i % len(_BASE_TEMPS)],
                "util": _BASE_UTILS[i % len(_BASE_UTILS)],
                "xid": 0,
            }
            for i in range(self.num_nodes)
        ]
        return self.get_state()

    def fail_random_node(self) -> Dict[str, Any]:
        healthy_nodes = [node for node in self.nodes if node["healthy"]]
        if healthy_nodes:
            target = random.choice(healthy_nodes)
            target["healthy"] = False
            target["xid"] = 79
            target["util"] = 0
            target["temp_c"] = 38
        return self.get_state()

    def apply_contract(self, terms: Dict[str, Any]) -> Dict[str, Any]:
        max_bounds = {
            "rate_per_gpu_hr": 1e6,
            "hours_per_month": 744.0,
            "opex": 1e12,
            "debt_service": 1e12,
            "covenant": 100.0,
            "sla_tier1_threshold": 1.0,
            "sla_tier1_credit": 1.0,
            "sla_tier2_threshold": 1.0,
            "sla_tier2_credit": 1.0,
        }
        validated: Dict[str, float] = {}
        for field, upper_bound in max_bounds.items():
            if field in terms and terms[field] is not None:
                try:
                    val = float(terms[field])
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(val) or val < 0 or val > upper_bound:
                    continue
                if field == "debt_service" and val == 0:
                    continue
                validated[field] = val
        for field, val in validated.items():
            setattr(self, field, val)
        return self.get_state()

    def get_state(self) -> Dict[str, Any]:
        total_gpus = self.num_nodes * self.gpus_per_node
        healthy_nodes = sum(1 for node in self.nodes if node["healthy"])
        healthy_gpus = healthy_nodes * self.gpus_per_node
        availability = round(healthy_gpus / total_gpus, 4) if total_gpus > 0 else 0.0

        raw_revenue = total_gpus * self.rate_per_gpu_hr * self.hours_per_month

        if availability < self.sla_tier2_threshold:
            credit_rate = self.sla_tier2_credit
        elif availability < self.sla_tier1_threshold:
            credit_rate = self.sla_tier1_credit
        else:
            credit_rate = 0.0

        raw_sla_credit = raw_revenue * credit_rate
        raw_dscr = (
            (raw_revenue - raw_sla_credit - self.opex) / self.debt_service
            if self.debt_service > 0
            else 0.0
        )
        dscr = round(raw_dscr, 2)
        covenant = round(self.covenant, 2)

        return {
            "nodes": [dict(node) for node in self.nodes],
            "availability": availability,
            "revenue": _clean_number(raw_revenue),
            "sla_credit": _clean_number(raw_sla_credit),
            "opex": _clean_number(self.opex),
            "debt_service": _clean_number(self.debt_service),
            "dscr": dscr,
            "covenant": covenant,
            "breach": raw_dscr < self.covenant,
        }
