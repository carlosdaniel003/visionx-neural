# -*- coding: utf-8 -*-
"""Benchmark OFFLINE, Python 3.4/Windows XP. Sem rede, agente ou teclas."""
import argparse
import ctypes
import json
import os
import statistics
import tempfile
import time
import zlib

LEVELS = (1, 3, 6)
MAX_BMP_BYTES = 80 * 1024 * 1024
MAX_WIRE_BYTES = 16 * 1024 * 1024


def make_tick_clock():
    if os.name == "nt":
        tick = ctypes.WinDLL("kernel32").GetTickCount
        tick.argtypes = []
        tick.restype = ctypes.c_uint32
        return "GetTickCount", tick
    return "monotonic_non_windows", lambda: int(time.monotonic() * 1000) & 0xffffffff


def tick_elapsed(start, end):
    return (int(end) - int(start)) & 0xffffffff


def dual_measure(operation, tick):
    start_tick = tick()
    start_perf = time.perf_counter()
    result = operation()
    perf_ms = round((time.perf_counter() - start_perf) * 1000, 3)
    return result, {"tick_ms": tick_elapsed(start_tick, tick()), "perf_ms": perf_ms}


def clock_check(tick):
    checks = []
    for seconds in (.05, .35, 1.0):
        for _ in range(3):
            _, measured = dual_measure(lambda: time.sleep(seconds), tick)
            measured["requested_ms"] = int(seconds * 1000)
            checks.append(measured)
    long_checks = [x for x in checks if x["requested_ms"] >= 350]
    requested = sum(x["requested_ms"] for x in long_checks)
    tick_sum = sum(x["tick_ms"] for x in long_checks)
    perf_sum = sum(x["perf_ms"] for x in long_checks)
    return {"samples": checks, "long_sleep_requested_ms": requested,
            "long_sleep_tick_ms": tick_sum, "long_sleep_perf_ms": round(perf_sum, 3),
            "tick_not_substantially_short": tick_sum >= requested - 100,
            "clocks_agree_within_10_percent": abs(perf_sum - tick_sum) <= .1 * max(1, tick_sum)}


def load_bmp(path):
    with open(path, "rb") as handle:
        raw = handle.read(MAX_BMP_BYTES + 1)
    if len(raw) > MAX_BMP_BYTES or len(raw) < 54 or raw[:2] != b"BM":
        raise ValueError("BMP ausente/invalido ou maior que limite: " + path)
    return raw


def benchmark(raw, repeats, tick):
    samples = {level: [] for level in LEVELS}
    for level in LEVELS:
        if zlib.decompress(zlib.compress(raw, level)) != raw:
            raise ValueError("Roundtrip divergente no aquecimento.")
    for iteration in range(repeats):
        offset = iteration % len(LEVELS)
        order = LEVELS[offset:] + LEVELS[:offset]
        for level in order:
            compressed, measured = dual_measure(lambda: zlib.compress(raw, level), tick)
            restored, decode = dual_measure(lambda: zlib.decompress(compressed), tick)
            if restored != raw:
                raise ValueError("Roundtrip divergente no nivel {0}.".format(level))
            measured["compressed_bytes"] = len(compressed)
            measured["decode_tick_ms"] = decode["tick_ms"]
            measured["decode_perf_ms"] = decode["perf_ms"]
            samples[level].append(measured)
    results = []
    for level in LEVELS:
        rows = samples[level]
        sizes = [x["compressed_bytes"] for x in rows]
        results.append({
            "level": level, "repeats": len(rows), "exact_roundtrips": len(rows),
            "compressed_bytes": max(sizes),
            "within_receiver_limit": max(sizes) <= MAX_WIRE_BYTES,
            "compress_tick_mean_ms": round(statistics.mean(x["tick_ms"] for x in rows), 3),
            "compress_perf_mean_ms": round(statistics.mean(x["perf_ms"] for x in rows), 3),
            "compress_tick_median_ms": statistics.median(x["tick_ms"] for x in rows),
            "decode_tick_mean_ms": round(statistics.mean(x["decode_tick_ms"] for x in rows), 3),
            "decode_perf_mean_ms": round(statistics.mean(x["decode_perf_ms"] for x in rows), 3),
            "samples": rows,
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bmp", nargs="*", help="BMPs reais; padrao: TEMP/aoi_trigger.bmp")
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    if not 3 <= args.repeats <= 60:
        parser.error("repeats deve estar entre 3 e 60")
    paths = args.bmp or [os.path.join(tempfile.gettempdir(), "aoi_trigger.bmp")]
    clock_name, tick = make_tick_clock()
    report = {"schema": "visionx.xp_zlib_benchmark.v1", "tick_clock": clock_name,
              "zlib_version": zlib.ZLIB_VERSION, "clock_check": clock_check(tick), "images": []}
    for path in paths:
        raw = load_bmp(path)
        report["images"].append({"file": os.path.basename(path), "bmp_bytes": len(raw),
                                 "levels": benchmark(raw, args.repeats, tick)})
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
