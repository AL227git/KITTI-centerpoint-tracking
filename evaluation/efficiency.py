import time
import numpy as np
import torch


def benchmark_model(
    model,
    inputs,
    device,
    warmup=20,
    iterations=100,
):
    """
    Benchmark model forward-pass latency.

    inputs should be the exact input dictionary expected
    by model.forward().
    """
    model.eval()
    device = torch.device(device)

    if iterations <= 0 or warmup < 0:
        raise ValueError("Invalid benchmark iteration counts")

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.inference_mode():
        for _ in range(warmup):
            model(**inputs)

        synchronize()

        timings_ms = []

        for _ in range(iterations):
            synchronize()
            start = time.perf_counter()

            model(**inputs)

            synchronize()
            elapsed = time.perf_counter() - start
            timings_ms.append(elapsed * 1000.0)

    timings_ms = np.asarray(timings_ms)

    result = {
        "iterations": int(iterations),
        "mean_latency_ms": float(np.mean(timings_ms)),
        "median_latency_ms": float(np.median(timings_ms)),
        "p95_latency_ms": float(np.percentile(timings_ms, 95)),
        "fps": float(1000.0 / np.mean(timings_ms)),
        "peak_gpu_memory_allocated_mb": None,
        "peak_gpu_memory_reserved_mb": None,
    }

    if device.type == "cuda":
        result["peak_gpu_memory_allocated_mb"] = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        )
        result["peak_gpu_memory_reserved_mb"] = (
            torch.cuda.max_memory_reserved(device) / (1024 ** 2)
        )

    return result
