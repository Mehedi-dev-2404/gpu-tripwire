# gpu-tripwire

GPU loan/SLA monitor. Hackathon demo, keep it minimal. No database, no auth.

## Spec

- **Cluster**: 16 nodes x 8 H100s (128 GPUs), `$2/GPU-hr`, `730 hrs/month`
- **Financials**: `opex` `$35,000`, `debt_service` `$120,000`, DSCR `covenant` `1.20`
- **Availability**: `healthy GPUs / 128`
  - `< 0.99` -> 10% revenue credit
  - `< 0.95` -> 25% revenue credit
- **DSCR**: `(revenue - sla_credit - opex) / debt_service`
  - Healthy (16/16 nodes): `dscr = 1.27`, `breach = false`
  - 1 node down (15/16 nodes, XID 79, util 0): `availability = 0.9375`, `sla_credit = 46720`, `dscr = 0.88`, `breach = true`

## API

- `GET /` — serves `static/index.html` if it exists
- `GET /state`, `POST /fail`, `POST /reset` return:
  ```json
  {
    "nodes": [{"id": 1, "healthy": true, "temp_c": 62, "util": 0.93, "xid": 0}],
    "availability": 1.0,
    "revenue": 186880,
    "sla_credit": 0,
    "opex": 35000,
    "debt_service": 120000,
    "dscr": 1.27,
    "covenant": 1.20,
    "breach": false
  }
  ```
- `POST /fail` — takes down one random healthy node (`xid: 79`, `util: 0`)
- `POST /memo` — returns `{"memo": "..."}` (uses Anthropic API via `ANTHROPIC_API_KEY` with hardcoded fallback)
- `POST /contract` — takes `{"text": "..."}`, updates terms via Anthropic API (with regex fallback), and returns the new state

## Running

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

## Testing

```bash
pytest
```
