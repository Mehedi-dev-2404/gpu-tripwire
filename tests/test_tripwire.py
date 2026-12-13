import pytest
from fastapi.testclient import TestClient

import app as app_module
from engine import TripwireEngine


@pytest.fixture(autouse=True)
def reset_engine(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app_module.engine.reset()


def test_engine_healthy_state():
    eng = TripwireEngine()
    state = eng.get_state()

    assert len(state["nodes"]) == 16
    assert all(n["healthy"] is True and n["xid"] == 0 for n in state["nodes"])
    assert state["availability"] == 1.0
    assert state["revenue"] == 186880
    assert state["sla_credit"] == 0
    assert state["opex"] == 35000
    assert state["debt_service"] == 120000
    assert state["dscr"] == 1.27
    assert state["covenant"] == 1.20
    assert state["breach"] is False


def test_engine_one_node_down_breaches_covenant():
    eng = TripwireEngine()
    state = eng.fail_random_node()

    unhealthy = [n for n in state["nodes"] if not n["healthy"]]
    assert len(unhealthy) == 1
    assert unhealthy[0]["xid"] == 79
    assert unhealthy[0]["util"] == 0

    assert state["availability"] == 0.9375
    assert state["revenue"] == 186880
    assert state["sla_credit"] == 46720
    assert state["dscr"] == 0.88
    assert state["covenant"] == 1.20
    assert state["breach"] is True


def test_engine_reset_restores_healthy_state():
    eng = TripwireEngine()
    eng.fail_random_node()
    state = eng.reset()

    assert state["dscr"] == 1.27
    assert state["breach"] is False
    assert state["availability"] == 1.0
    assert all(n["healthy"] and n["xid"] == 0 for n in state["nodes"])


def test_api_state_fail_reset():
    client = TestClient(app_module.app)

    res = client.get("/state")
    assert res.status_code == 200
    data = res.json()
    assert data["dscr"] == 1.27
    assert data["breach"] is False

    res = client.post("/fail")
    assert res.status_code == 200
    failed = res.json()
    assert failed["dscr"] == 0.88
    assert failed["breach"] is True
    down_nodes = [n for n in failed["nodes"] if not n["healthy"]]
    assert len(down_nodes) == 1
    assert down_nodes[0]["xid"] == 79
    assert down_nodes[0]["util"] == 0

    res = client.post("/reset")
    assert res.status_code == 200
    reset_data = res.json()
    assert reset_data["dscr"] == 1.27
    assert reset_data["breach"] is False


def test_api_memo_fallback():
    client = TestClient(app_module.app)

    healthy_memo = client.post("/memo")
    assert healthy_memo.status_code == 200
    assert "memo" in healthy_memo.json()
    assert "1.27" in healthy_memo.json()["memo"]

    client.post("/fail")
    breach_memo = client.post("/memo")
    assert breach_memo.status_code == 200
    assert "BREACH" in breach_memo.json()["memo"]
    assert "0.88" in breach_memo.json()["memo"]


def test_api_contract_fallback():
    client = TestClient(app_module.app)

    res = client.post(
        "/contract",
        json={
            "text": "16 nodes at $2.50/GPU-hr, 730 hrs/month, opex $40,000, debt service $100,000, DSCR covenant 1.30."
        },
    )
    assert res.status_code == 200
    state = res.json()
    assert state["revenue"] == 233600
    assert state["opex"] == 40000
    assert state["debt_service"] == 100000
    assert state["covenant"] == 1.30
    assert state["dscr"] == 1.94
    assert state["breach"] is False


def test_root_serves_index_when_present_and_ok_when_absent(tmp_path, monkeypatch):
    client = TestClient(app_module.app)

    monkeypatch.setattr(app_module, "STATIC_DIR", tmp_path)
    res_missing = client.get("/")
    assert res_missing.status_code == 200

    index_file = tmp_path / "index.html"
    index_file.write_text("<h1>GPU Tripwire</h1>", encoding="utf-8")
    res_present = client.get("/")
    assert res_present.status_code == 200
    assert "GPU Tripwire" in res_present.text


def test_fail_all_nodes_is_safe_noop():
    eng = TripwireEngine()
    for _ in range(18):
        state = eng.fail_random_node()
    assert state["availability"] == 0.0
    assert all(not n["healthy"] and n["xid"] == 79 and n["util"] == 0 for n in state["nodes"])
    assert state["breach"] is True


def test_anthropic_error_falls_back_cleanly(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-invalid-test-key")
    import anthropic

    class FailingClient:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("API unavailable")

    monkeypatch.setattr(anthropic, "Anthropic", FailingClient)
    client = TestClient(app_module.app)

    memo_res = client.post("/memo")
    assert memo_res.status_code == 200
    assert "1.27" in memo_res.json()["memo"]

    contract_res = client.post("/contract", json={"text": "debt service $100,000, covenant 1.10"})
    assert contract_res.status_code == 200
    assert contract_res.json()["debt_service"] == 100000
    assert contract_res.json()["covenant"] == 1.10


def test_apply_contract_rejects_out_of_range_and_non_finite_values():
    eng = TripwireEngine()
    state = eng.apply_contract(
        {
            "opex": float("inf"),
            "debt_service": 0,
            "rate_per_gpu_hr": float("nan"),
            "covenant": 1e309,
        }
    )
    assert state["opex"] == 35000
    assert state["debt_service"] == 120000
    assert state["dscr"] == 1.27
    assert state["covenant"] == 1.20


def test_marginal_dscr_below_covenant_still_breaches():
    eng = TripwireEngine()
    state = eng.apply_contract({"debt_service": 126990, "covenant": 1.20})
    assert state["dscr"] == 1.20
    assert state["breach"] is True


def test_fallback_contract_parser_edge_cases():
    client = TestClient(app_module.app)

    res = client.post(
        "/contract",
        json={
            "text": "Opex unchanged; debt service $100k; $500 per GPU setup fee; 4 hours remediation window."
        },
    )
    assert res.status_code == 200
    state = res.json()
    assert state["opex"] == 35000
    assert state["debt_service"] == 100000
    assert state["revenue"] == 186880
    assert state["breach"] is False



