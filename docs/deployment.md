# Deployment feasibility

This document gives a deployment-feasibility sketch for AgriDetect,
addressing reviewer item P2. The numbers reported here come from
[`tools/bench_latency.py`](../tools/bench_latency.py) and the
hand-computed MAC budget in
[`results/exp_revision/cnn1d_architecture.txt`](../results/exp_revision/cnn1d_architecture.txt).

This is a **simulation study** characterisation: the geophone CNN runs
on the synthetic 1 kHz / 2 s waveforms produced by
[`exp1/signal_simulator.py`](../exp1/signal_simulator.py); we have not
yet measured a real geophone driver pipeline.

## Per-event latency (developer workstation)

Single-event latency over 1000 events (warm-up 50), reported as
mean / median / p95 in milliseconds.

| Stage | mean (ms) | median (ms) | p95 (ms) |
| :--   | --:       | --:         | --:      |
| Geophone 1D-CNN (CPU)         | see [`latency_bench.csv`](../results/exp_revision/latency_bench.csv) | -- | -- |
| Random-Forest coordinator     | see CSV | -- | -- |
| End-to-end (CNN + RF + features) | see CSV | -- | -- |

Re-run `python tools/bench_latency.py` to refresh the CSV on your machine.

## Edge-device estimates

The geophone 1D-CNN has 166,916 parameters and ~55.8 million MACs per
2-second event (hand-computed, see
`results/exp_revision/cnn1d_architecture.txt`). Translating MACs to
wall-clock with a conservative single-core throughput budget gives:

| Target | Compute budget | Estimated CNN per-event |
| :--    | :--            | --:                     |
| Raspberry Pi 4 (Cortex-A72, ARMv8)  | ~1 GFLOPS / core | ~110 ms |
| NVIDIA Jetson Nano (Maxwell, FP16)  | ~250 GFLOPS      | ~0.5 ms |
| Workstation (measured)              | -                | ~1-3 ms (CPU) |

These numbers are **back-of-envelope budgets**, not measurements on the
actual SBC; they are used in the paper only to argue that the geophone
branch is comfortably real-time on a Pi-class device.

For the Random-Forest coordinator, scikit-learn's
`predict_proba` on a 7-d feature with 200 trees / depth 12 is dominated
by Python overhead; in production the trees would be exported through
`onnxmltools` or replaced by a C-implemented forest, which removes the
~9 ms/event Python tax visible in our benchmark.

## Inter-agent communication protocol

The current prototype uses a simple JSON-Lines streaming protocol
between agents and the dashboard, implemented in
[`simulation/farm_simulator.py`](../simulation/farm_simulator.py)
(see `run_stream_jsonl`). Each event is a single JSON object with at
least these keys:

```jsonl
{"seq": 0, "threat": false, "fusion_label": "D Learned / coordinator fusion",
 "geo_dig": 0.15, "vision_max": 0.34, "vision_boar": 0.13, "vision_crow": 0.17,
 "dcs": 0.0, "fusion": "D", "species_argmax": "pigeon", "alert": false}
```

The dashboard tail-reads this file and renders the most recent N events.
This protocol is intentionally human-readable, append-only, and tooling
agnostic: any process can be the producer (the offline simulator, a
later real-sensor driver, or a containerised inference service) and any
process can be the consumer.

A production deployment would replace the file tail by an MQTT or ZeroMQ
topic (`agridetect/events/<farm_id>`), keeping the same per-event
schema. This is left as future work.

## Hardware proposal

For a single-zone deployment we propose:

- 1 x outdoor IP camera (1080p, weatherproof) - feeds the Vision Agent.
- 1 x SM-24 geophone + 24-bit ADC (e.g. ADS1256) sampling at 1 kHz -
  feeds the Geophone Agent.
- 1 x Raspberry Pi 4 (4 GB) running both agents and the Coordinator
  Agent over the JSONL protocol; alerts are surfaced to a dashboard
  hosted on the same Pi or pushed to a farm-side LAN endpoint.

Power and connectivity are out of scope for the paper but the budget
above suggests the system fits a typical solar / 12 V battery setup.
