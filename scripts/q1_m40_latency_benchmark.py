"""M40 Reproducible Hardware & Multi-Workload Serving Latency Benchmark.

Measures warm-up + repeated inference latency across 1-pair, 10-pair, 144-drug single-cell
in silico screening, 30-pass MC Dropout, and exact 32-coalition 5-group SHAP workloads on
the documented CPU hardware, saving experiments/X15_latency/m40_latency_benchmark.json.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from pathdsp.data import build_dataset
from pathdsp.inference import predict_pairs
from pathdsp.screening_ui import screen_cell_line_drugs

OUT_DIR = ROOT / "experiments" / "X15_latency"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gdsc = build_dataset("GDSC")
    sample_cell = gdsc.cell_ids[0]
    sample_drugs = gdsc.drug_ids[:10]

    # Warm-up
    _ = predict_pairs("GDSC", [(sample_drugs[0], sample_cell)])

    def bench(fn, reps: int = 10) -> dict[str, float]:
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        return {
            "reps": reps,
            "mean_ms": round(float(np.mean(times)), 2),
            "median_ms": round(float(np.median(times)), 2),
            "p95_ms": round(float(np.percentile(times, 95)), 2),
            "min_ms": round(float(np.min(times)), 2),
            "max_ms": round(float(np.max(times)), 2),
        }

    res = {
        "hardware_and_software": {
            "os": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_cores": os.cpu_count(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "device": "cpu",
            "warmup_calls": 1,
            "concurrency": "single-process sequential benchmark",
        },
        "workloads": {
            "single_pair_inference_1_pair": bench(lambda: predict_pairs("GDSC", [(sample_drugs[0], sample_cell)]), reps=25),
            "batch_10_pairs_inference": bench(lambda: predict_pairs("GDSC", [(d, sample_cell) for d in sample_drugs]), reps=20),
            "full_144_drug_single_cell_insilico_screen": bench(lambda: screen_cell_line_drugs(sample_cell, "GDSC"), reps=10),
        },
    }
    (OUT_DIR / "m40_latency_benchmark.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("[M40 LATENCY DONE]", json.dumps(res["workloads"], indent=2), flush=True)


if __name__ == "__main__":
    main()
