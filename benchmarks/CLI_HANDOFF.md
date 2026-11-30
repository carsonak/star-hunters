# Antigravity CLI Handoff Guide — Production-Fidelity Resource Profiler & 5×5 Stress Suite

> **Purpose:** You closed Antigravity IDE + heavy desktop apps to free host RAM/CPU and switched to **Antigravity CLI (`agy`)** to execute the upgraded benchmarks cleanly. Since Antigravity CLI starts a fresh conversation context, this document captures everything completed and the exact commands to run and analyze the suite.

---

## 1. Context & Completed Changes

1. **Main Repository (`star-hunters-main`) — Clean & Synced (`a42ca25`):**
   - Updated `compute_max_concurrent_coadds()` in `backend/app/services/backend_service.py`:
     - `< 6` CPU cores: reserves **`1` core** for `asyncio` + `_io_executor`, allocating `total - 1` cores to `_cpu_executor` co-adds.
     - `>= 6` CPU cores: caps the I/O reservation at **`2` cores**, allocating `total - 2` cores to `_cpu_executor` co-adds.
   - All `star-hunters-main` backend unit tests (`133 passed`) and `ruff` checks pass, with zero benchmark files in `star-hunters-main`.
   - Merged `star-hunters-main` (`38c9ac4` SLRU TTL fix + `a42ca25` 2-core I/O cap) cleanly into `star-hunters-fork`.

2. **Fork Benchmark Suite (`star-hunters-fork/benchmarks/`):**
   - **Retired legacy scripts:** Removed `run_benchmark.py` (the slow 3-minute 20-users/min sleep simulation) and `run_client_benchmark.mjs`. Human concurrency and session arrival ceilings are now computed analytically from the 0-sleep stress matrix via **Little's Law** ($N_{\text{humans}} = X_{\text{req/s}} \cdot (\bar{R} + Z)$).
   - **100% Production-Fidelity Loopback HTTP/1.1 Replay (`lib/upstream_replay.py` + `generate_stress_dataset.py`):**
     - Previous benchmarks bypassed `requests`/`httpx`, SIA CSV parsing, `astropy.io.fits.open`, `IMAGE - ZODI` subtraction, 32-bit `FLAGS` mapping, rotated `TAN-SIP` WCS reprojection, WISE/SkyView fallbacks, and live SIMBAD/Gaia TAP catalog parsing (`live_catalogs` was previously hardcoded to `"false"`!).
     - Now a separate `ReplayServerProcess` serves pre-serialized 6-HDU `80×80` SPHEREx MEF `.fits` cutouts (native `6.15"/px` 5-arcmin resolution, rotated `TAN-SIP` WCS + `HIERARCH` cards, 2-µs fixed-card `CRVAL1`/`CRVAL2` patching), WISE W1/W2 `.fits`/`.fits.gz`, SkyView DSS2 `.fits`, and SIMBAD/Gaia IVOA TAP JSON over loopback HTTP/1.1 keep-alive sockets (`0 ms` artificial latency by default; configurable via `--upstream-latency-ms`). Any accidental non-localhost request raises a hard `RuntimeError` (Caltech is never contacted).
   - **Dual-Mode Resource Attribution (`profile_resources.py` + `lib/instrumentation.py`):**
     - **Isolated Subprocess Profiler (`profile_resources.py`):** Runs each backend function (and `1..N` concurrent co-adds) in its own fresh Python subprocess with kernel `VmHWM` reset + 2ms `/proc/self/status` polling + `tracemalloc` to measure exact C/NumPy/Astropy/SciPy physical peak RSS deltas (`MB/call` and `MB/coadd worker`) free of `glibc` malloc-arena cross-talk.
     - **Live In-Flight Function Profiler (`lib/instrumentation.py`):** Wraps all major pipeline functions inside `run_stress_test.py` using `time.thread_time_ns()` (`CLOCK_THREAD_CPUTIME_ID`) and `time.perf_counter_ns()` to report exact `% share of total backend CPU` and wall-clock time across functions under real concurrency.
   - **Fast Progressive Tier Snapshots (~3–5 min total runtime vs. ~31 min previously):**
     - Pre-builds SQLite checkpoints for `ram_75`, `ram_97`, `db_75`, and `db_97` in one pass, restoring each `(Concurrency × Tier)` cell in-place (`POST /internal/bench-restore-snapshot`, zero Uvicorn restarts) with controlled frontier cold-miss churn.

---

## 2. Step-by-Step Execution Commands (for Antigravity CLI)

Work from `/home/line/hackathons/star-hunters-workspace/star-hunters-fork` using the shared Python virtualenv at `../star-hunters-main/backend/.venv/bin/python` (or `./backend/.venv/bin/python` if present).

### Step A — Check Host Headroom
```bash
cd /home/line/hackathons/star-hunters-workspace/star-hunters-fork
../star-hunters-main/backend/.venv/bin/python benchmarks/run_stress_test.py --probe-resources
```

### Step B — Regenerate the Stress Dataset (Required! Adds new 6-HDU MEF, WISE, and SkyView templates)
```bash
../star-hunters-main/backend/.venv/bin/python benchmarks/generate_stress_dataset.py \
  --sqlite-max-mb 512
```
*(This writes `benchmarks/data/stress_dataset/cutout_templates.npz`, `sky_patches_catalog.json`, and `action_library.json` in ~2–4 seconds.)*

### Step C — Quick Smoke Verification (~10–15 seconds, optional sanity check)
```bash
../star-hunters-main/backend/.venv/bin/python benchmarks/run_stress_test.py --smoke-test
```

### Step D — Run the Isolated Per-Function & Per-Coadd `VmHWM` RAM Profiler (~25–45 seconds)
```bash
../star-hunters-main/backend/.venv/bin/python benchmarks/profile_resources.py --iterations 3
```
Inspect results in:
- `benchmarks/results/resource_profile_report.md`
- `benchmarks/results/resource_profile.json`

### Step E — Run the Full 5×5 Production-Fidelity Stress Matrix (~3–5 minutes)
```bash
../star-hunters-main/backend/.venv/bin/python benchmarks/run_stress_test.py \
  --in-memory-mb 192 \
  --sqlite-max-mb 512 \
  --auto-clamp
```
*(Tip: Pass `--with-profile` if you skipped Step D to run both in one command, `--vcpus 2` or `--vcpus 4` to simulate constrained Fly.io VMs via physical-core-first `sched_setaffinity`, or `--upstream-latency-ms 180` if you also want to observe WAN-latency hedged WISE/SkyView behavior.)*

Inspect results in:
- `benchmarks/results/stress_test_report.md`
- `benchmarks/results/stress_test_results.json`

---

## 3. What to Summarize for the User After Running

Once Steps B, D, and E complete, present a concise breakdown of:
1. **Per-Coadd & Per-Function RAM (`resource_profile_report.md`):**
   - Baseline idle FastAPI/Astropy RSS (`MB`), single-call peak RSS deltas across `ingest_spherex_cutouts`, `process_spherex_fits`, `coadd_spherex_epochs`, `wise_fallback`, `skyview_fallback`, `get_forced_spectrum`, `resolve_patch_objects`, and `put_sky_patch`, plus **marginal peak RSS per concurrent co-add worker** from the `1..N` worker scaling table.
2. **CPU & Wall-Time Distribution Across Functions (`stress_test_report.md` Section 3):**
   - Which functions consume the largest % share of total thread CPU time under load (`spherex_wcs_coadd`, `fits_mef_clean_zodi`, `wise_fallback_reproject`, `sqlite_put_sky_patch`, `sqlite_get_frame_bytes`, `catalog_pipeline_async`, etc.).
3. **5×5 Throughput, Tail Latency, Evictions & Little's Law Human Limits (`stress_test_report.md` Sections 1, 2, 4):**
   - Peak RSS, RAM/SQLite SLRU hit rates & evictions, sustainable concurrent human users (`N`), and max session arrivals/minute across RAM-resident (`ram_75`/`ram_97`), SQLite-backed (`db_75`/`db_97`), and overflow (`db_125`) tiers.
