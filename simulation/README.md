# Farm simulation

## Run (CLI)

From the repository root:

```bash
python simulation/farm_simulator.py --steps 50 --fusion D --threshold 55
```

Optional JSON export (for experiments / debugging):

```bash
python simulation/farm_simulator.py --steps 200 --fusion D --write-json results/latest_events.json
```

### Live stream for the dashboard (JSONL tail)

In one terminal, append one event per second until you press Ctrl+C:

```bash
python simulation/farm_simulator.py --stream-jsonl results/live_sim.jsonl --fusion D --threshold 55 --interval 1.0
```

With `python ui/dashboard_server.py` running, open the dashboard, choose **MAS simulator (tail results/live_sim.jsonl)**. The UI polls `/api/sim_tick` and updates DCS / zones from the **last line** of that file.

## Notes

- Implements **GeophoneAgent**, **VisionAgent**, and **CoordinatorAgent** roles with a simple `FarmModel.step()` loop (no hard dependency on Mesa scheduling APIs).
- Default threshold matches `config.DCS_ALERT_THRESHOLD` (55).
- The simulator emits a binary `threat` flag plus a synthetic geophone `geo_dig` proxy for DCS. It does **not** implement the full 4-class paper behavior model.
- Fusion modes follow the shared labels in `config.FUSION_CONFIGS`: A vision-only, B geophone-only, C rule fusion, D learned/coordinator fusion.

## Dashboard

Use **`python ui/dashboard_server.py`** then **`http://127.0.0.1:8742/dashboard.html`**. Pick validation / SDXL / **MAS simulator** as the frame source; for the simulator, run `--stream-jsonl` as above so `results/live_sim.jsonl` grows while the page is open.
