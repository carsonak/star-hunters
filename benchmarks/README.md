# Star Hunters Stress-Test & Resource-Profiling Suite

This directory (maintained strictly on `star-hunters-fork`) contains the airgapped, production-fidelity backend stress-test and per-function RAM/CPU profiling suite for **Star Hunters** (`FastAPI` + `SpatialSqliteCache` + SPHEREx/WISE/SkyView/Gaia/SIMBAD pipeline).

## Key Architecture

- **100% Airgapped Loopback HTTP/1.1 Replay (`lib/upstream_replay.py`):**
  Serves synthetic, full-fidelity multi-extension SPHEREx Level-2 FITS (`PRIMARY`, `IMAGE`, `FLAGS` 32-bit, `VARIANCE`, `ZODI`, `WCS-WAVE` with rotated `TAN-SIP` WCS and `HIERARCH` cards at native `80×80` `6.15"/px` resolution), WISE W1/W2 `.fits`/`.fits.gz`, NASA SkyView DSS2 `.fits` plates, and SIMBAD/Gaia IVOA TAP JSON over loopback HTTP/1.1 keep-alive sockets in a separate OS process. The backend executes **100% of its unmodified production HTTP + FITS/WCS/ZODI/SLRU code path** while blocking any external network access.
- **Isolated Per-Function `VmHWM` RAM & Concurrent Co-add Profiler (`profile_resources.py`):**
  Spawns a fresh Python child process per pipeline stage and across `1..N` concurrent co-adds to measure exact C/NumPy/Astropy/SciPy physical peak RSS deltas (`VmHWM` + 2ms `/proc/self/status` polling) and `tracemalloc` heap peaks without glibc `malloc`-arena cross-talk.
- **Fast Pre-Built Tier Snapshots + 5×5 Stress Matrix (`run_stress_test.py`):**
  Pre-warms checkpoints for `ram_75`, `ram_97`, `db_75`, and `db_97` in one progressive pass and restores each `(Concurrency × Tier)` cell in-place (~0.15s, zero Uvicorn restarts) with controlled cold-miss frontier churn, live per-function thread-CPU attribution (`CLOCK_THREAD_CPUTIME_ID`), and **Little's Law** human concurrency / arrival ceilings.

---

## Directory Layout

- `generate_stress_dataset.py` — Builds `sky_patches_catalog.json`, `cutout_templates.npz`, and `action_library.json`.
- `profile_resources.py` — Isolated fresh-subprocess per-function & concurrent-coadd `VmHWM` RAM/CPU profiler.
- `run_stress_test.py` — 5×5 step-load & cache-saturation runner (`C = 2,6,15,25,40` × `ram_75,ram_97,db_75,db_97,db_125`).
- `CLI_HANDOFF.md` — Exact execution guide for running the suite cleanly from Antigravity CLI (`agy`).
- `lib/` — Modular helpers (`host.py`, `http_load.py`, `instrumentation.py`, `paths.py`, `telemetry.py`, `upstream_replay.py`).
- `results/` *(git-ignored)* — JSON payloads, Markdown reports, and server `.log` files.
- `data/` *(git-ignored)* — Generated dataset, SQLite DBs, and temporary tier snapshots.

---

## Quick Start

### 1. Generate the Production-Fidelity Dataset

```bash
# Default 512 MB SQLite cap (~241 unique patches across 5 sky regimes + 80x80 MEF templates)
../star-hunters-main/backend/.venv/bin/python benchmarks/generate_stress_dataset.py --sqlite-max-mb 512
```

### 2. Run the Isolated Per-Function & Per-Coadd `VmHWM` RAM Profiler

```bash
../star-hunters-main/backend/.venv/bin/python benchmarks/profile_resources.py --iterations 3
```

Outputs `benchmarks/results/resource_profile.json` and `benchmarks/results/resource_profile_report.md`.

### 3. Run the 5×5 Stress & Function-Attribution Matrix

```bash
# Full 5x5 matrix at 0ms upstream latency (raw hardware limits) + linked resource profile:
../star-hunters-main/backend/.venv/bin/python benchmarks/run_stress_test.py \
  --in-memory-mb 192 --sqlite-max-mb 512 --with-profile

# Optional: simulate realistic WAN latency (e.g. 180ms RTT, triggering hedged WISE/SkyView):
../star-hunters-main/backend/.venv/bin/python benchmarks/run_stress_test.py \
  --in-memory-mb 192 --sqlite-max-mb 512 --upstream-latency-ms 180
```

Outputs `benchmarks/results/stress_test_results.json` and `benchmarks/results/stress_test_report.md`.
