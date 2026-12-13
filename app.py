from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from engine import TripwireEngine

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")

app = FastAPI(title="GPU Tripwire")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

engine = TripwireEngine()


class ContractRequest(BaseModel):
    text: str


def _fallback_memo(state: Dict[str, Any]) -> str:
    down_nodes = [n for n in state["nodes"] if not n["healthy"]]
    healthy_count = len(state["nodes"]) - len(down_nodes)
    avail_pct = state["availability"] * 100
    net_operating_income = state["revenue"] - state["sla_credit"] - state["opex"]

    if state["breach"]:
        failed_ids = ", ".join(f"Node {n['id']} (XID {n['xid']})" for n in down_nodes)
        return (
            f"COVENANT BREACH ALERT — GPU-Backed Debt Facility\n\n"
            f"Status: BREACH (DSCR {state['dscr']:.2f}x vs {state['covenant']:.2f}x covenant).\n"
            f"Telemetry: {healthy_count}/{len(state['nodes'])} nodes healthy "
            f"({avail_pct:.2f}% availability). Faulted: {failed_ids}.\n"
            f"Financial Impact: Monthly revenue ${state['revenue']:,}, SLA credit "
            f"-${state['sla_credit']:,}, opex -${state['opex']:,}, resulting in NOI of "
            f"${net_operating_income:,} against ${state['debt_service']:,} debt service.\n"
            f"Recommended Action: Dispatch immediate H100 node remediation/failover, "
            f"notify lender agent under Section 7.1 reporting covenant, and prepare "
            f"cure notice or reserve-account draw."
        )

    return (
        f"CREDIT HEALTH MEMO — GPU-Backed Debt Facility\n\n"
        f"Status: COMPLIANT (DSCR {state['dscr']:.2f}x vs {state['covenant']:.2f}x covenant).\n"
        f"Telemetry: {healthy_count}/{len(state['nodes'])} H100 nodes healthy "
        f"({avail_pct:.2f}% availability), zero active XID faults.\n"
        f"Financial Summary: Monthly revenue ${state['revenue']:,}, SLA credits "
        f"${state['sla_credit']:,}, opex ${state['opex']:,}, NOI ${net_operating_income:,} "
        f"covering ${state['debt_service']:,} monthly debt service.\n"
        f"Outlook: Facility remains in compliance; continue monitoring cluster uptime "
        f"against the 99% and 95% SLA credit tripwires."
    )


def _generate_memo(state: Dict[str, Any]) -> str:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return _fallback_memo(state)

    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        prompt = (
            "Write a concise, 4-5 sentence lender/credit risk memo for a GPU-backed loan "
            "facility based on this live cluster telemetry and DSCR state. Include exact "
            "DSCR, covenant threshold, availability, SLA credit impact, and immediate next step.\n\n"
            f"State JSON:\n{json.dumps(state)}"
        )
        response = client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=350,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        ).strip()
        return text or _fallback_memo(state)
    except Exception:
        return _fallback_memo(state)


def _parse_number(raw: str, suffix: str | None = None) -> float:
    val = float(raw.replace(",", "").strip())
    if suffix:
        unit = suffix.lower()
        if unit == "k":
            val *= 1_000
        elif unit == "m":
            val *= 1_000_000
    return val


def _fallback_parse_contract(text: str) -> Dict[str, float]:
    terms: Dict[str, float] = {}

    rate_match = re.search(
        r"\$\s*([\d,]+(?:\.\d+)?)\s*(?:/|per\s+)gpu(?:\s*[-/]\s*|\s+per\s+)(?:hr|hour|h)\b",
        text,
        re.IGNORECASE,
    )
    if rate_match:
        terms["rate_per_gpu_hr"] = _parse_number(rate_match.group(1))

    hours_match = re.search(
        r"([\d,]+(?:\.\d+)?)\s*(?:hrs?|hours?)\s*(?:/|per\s+)mo(?:nth)?\b",
        text,
        re.IGNORECASE,
    )
    if hours_match:
        terms["hours_per_month"] = _parse_number(hours_match.group(1))

    opex_match = re.search(
        r"\bopex\s*(?:(?:is|at|of)\s+|[:=]\s*)*\$?\s*([\d,]+(?:\.\d+)?)\s*([kKmM])?\b",
        text,
        re.IGNORECASE,
    )
    if opex_match:
        terms["opex"] = _parse_number(opex_match.group(1), opex_match.group(2))

    debt_match = re.search(
        r"\bdebt\s+service\s*(?:(?:is|at|of)\s+|[:=]\s*)*\$?\s*([\d,]+(?:\.\d+)?)\s*([kKmM])?\b",
        text,
        re.IGNORECASE,
    )
    if debt_match:
        terms["debt_service"] = _parse_number(debt_match.group(1), debt_match.group(2))

    covenant_match = re.search(
        r"\b(?:dscr\s+covenant|covenant(?:\s+dscr)?|min(?:imum)?\s+dscr)\s*(?:(?:is|at|of)\s+|[:=]\s*)*([\d]+(?:\.\d+)?)x?\b",
        text,
        re.IGNORECASE,
    )
    if covenant_match:
        terms["covenant"] = _parse_number(covenant_match.group(1))

    return terms


def _parse_contract(text: str) -> Dict[str, Any]:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return _fallback_parse_contract(text)

    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        prompt = (
            "Extract any GPU loan/SLA contract parameters explicitly mentioned in the text below. "
            "Return ONLY a JSON object with any subset of these keys: "
            "rate_per_gpu_hr (number, USD), hours_per_month (number), opex (number, USD), "
            "debt_service (number, USD), covenant (number, DSCR ratio e.g. 1.2), "
            "sla_tier1_threshold (number 0-1 e.g. 0.99), sla_tier1_credit (number 0-1 e.g. 0.10), "
            "sla_tier2_threshold (number 0-1 e.g. 0.95), sla_tier2_credit (number 0-1 e.g. 0.25). "
            "Omit keys not mentioned.\n\n"
            f"Contract text:\n{text}"
        )
        response = client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=250,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = "".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        ).strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
        return _fallback_parse_contract(text)
    except Exception:
        return _fallback_parse_contract(text)


@app.get("/")
def serve_index() -> Any:
    index_path = STATIC_DIR / "index.html"
    if index_path.is_file():
        return FileResponse(index_path)
    return JSONResponse({"status": "ok", "service": "gpu-tripwire"})


@app.get("/state")
def get_state() -> Dict[str, Any]:
    return engine.get_state()


@app.post("/fail")
def fail_node() -> Dict[str, Any]:
    return engine.fail_random_node()


@app.post("/reset")
def reset_state() -> Dict[str, Any]:
    return engine.reset()


@app.post("/memo")
def create_memo() -> Dict[str, str]:
    state = engine.get_state()
    return {"memo": _generate_memo(state)}


@app.post("/contract")
def update_contract(req: ContractRequest) -> Dict[str, Any]:
    terms = _parse_contract(req.text)
    return engine.apply_contract(terms)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
