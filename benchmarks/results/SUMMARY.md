# Benchmark Run Metadata & Summary

- **Commit hash:** `769a2d5`
- **OS / Kernel:** Arch Linux (`Linux 7.3.11-arch1-2 x86_64`)
- **CPU:** Intel(R) Core(TM) i7-14650HX (16 cores, 24 logical CPUs)
- **RAM:** 15 GiB total (6.0 GiB available)
- **API server:** `uvicorn src.api.main:app --host 127.0.0.1 --port 8001` (1 Uvicorn worker, Redis 7-alpine connected on port 6379)
- **ONNX Runtime:** INT8 (`models/autoencoder_int8.onnx`, calibrated threshold `1.911275`)

## Commands & Results (`POST /predict`, 120s each, 0 failures)

### 10 users (`u10_120s`)
```bash
locust -f benchmarks/locustfile.py --host http://127.0.0.1:8001 --headless -u 10 -r 10 -t 120s --csv=benchmarks/results/u10_120s/locust --html=benchmarks/results/u10_120s/report.html
```
- **Total `/predict` requests:** 237,689 (0 failures)
- **Throughput:** 1,982.3 req/s
- **Average latency:** 2.19 ms | **p95:** 3.00 ms | **p99:** 4 ms
- **Locust CPU warnings:** None

### 50 users (`u50_120s`)
```bash
locust -f benchmarks/locustfile.py --host http://127.0.0.1:8001 --headless -u 50 -r 20 -t 120s --csv=benchmarks/results/u50_120s/locust --html=benchmarks/results/u50_120s/report.html
```
- **Total `/predict` requests:** 181,560 (0 failures)
- **Throughput:** 1,514.0 req/s
- **Average latency:** 22.99 ms | **p95:** 28.00 ms | **p99:** 42 ms
- **Locust CPU warnings:** None

### 200 users (`u200_120s`, `--processes 4`)
```bash
locust -f benchmarks/locustfile.py --host http://127.0.0.1:8001 --headless -u 200 -r 20 -t 120s --processes 4 --csv=benchmarks/results/u200_120s/locust --html=benchmarks/results/u200_120s/report.html
```
- **Total `/predict` requests:** 202,742 (0 failures)
- **Throughput:** 1,689.02 req/s (master summary printed 1,685.2 req/s over 200,589 requests; 0 failures)
- **Average latency:** 95 ms (summary: 96.16 ms) | **p95:** 150.00 ms | **p99:** 650 ms
- **Locust CPU warnings:** None
