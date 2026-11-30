#!/usr/bin/env python3
"""5x5 Production-Fidelity Step-Load, Cache-Saturation & Function-Attribution Stress Suite.

Drives ``StarHuntersBackendService`` with zero client timer sleeps across 5 concurrency
levels (``C = 2, 6, 15, 25, 40``) x 5 cache-saturation tiers (``ram_75``, ``ram_97``,
``db_75``, ``db_97``, ``db_125``) while routing all upstream astronomy traffic
(SPHEREx SIA + 6-HDU MEF FITS, WISE IBE + .fits/.fits.gz, SkyView DSS2 .fits,
SIMBAD/Gaia TAP JSON, JPL Horizons, IRSA MOST) to a separate airgapped loopback
HTTP/1.1 replay server process.

Key features:
- Progressive one-pass tier snapshot builder: builds checkpoints for ``ram_75``,
  ``ram_97``, ``db_75``, and ``db_97`` once, restoring each cell to its exact starting
  cache occupancy in-place (~0.15s, zero Uvicorn restarts) with controlled cold-miss
  frontier churn so the full 25-cell matrix completes in ~3-5 minutes.
- Live per-function thread-CPU (``CLOCK_THREAD_CPUTIME_ID``) & wall-clock attribution.
- Little's Law human-capacity & Fly.io $5/month sustainability modeling derived directly
  from measured step-load throughput, latencies, and wire egress.
- Optional ``--with-profile`` flag to run ``profile_resources.py`` (isolated fresh-subprocess
  ``VmHWM`` per-coadd & per-function RAM profiler) alongside the stress matrix.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

from lib.host import (
    apply_cpu_affinity,
    compute_dynamic_coadd_workers,
    copy_db_group,
    percentiles,
    pick_free_port,
    probe_host_resources,
    select_physical_first_cpus,
    unlink_db_group,
)
from lib.http_load import fetch_patch_and_frames, summarize_endpoints, timed_get
from lib.instrumentation import (
    compute_function_stats_delta,
    instrument_backend_functions,
    instrument_cache,
    register_bench_stats_route,
    seed_benchmark_ephemeris,
)
from lib.paths import (
    DATA_DIR,
    RESULTS_DIR,
    archive_dated_results,
    ensure_runtime_dirs,
    get_git_commit_short,
    resolve_backend_dir,
    utc_iso_now,
    utc_timestamp_slug,
)
from lib.telemetry import ProcTelemetrySampler
from lib.upstream_replay import ReplayServerProcess, install_loopback_upstream_redirect

DATASET_DIR = DATA_DIR / "stress_dataset"
DB_PATH = DATA_DIR / "stress_cache.db"
RESULTS_PATH = RESULTS_DIR / "stress_test_results.json"
REPORT_PATH = RESULTS_DIR / "stress_test_report.md"

DEFAULT_CONCURRENCIES = [2, 6, 15, 25, 40]
DEFAULT_SATURATION_TIERS = ["ram_75", "ram_97", "db_75", "db_97", "db_125"]
DEFAULT_THINK_TIME_REQ_S = 1.5  # ~40 HTTP reqs/min (~60 reqs over a 90s human session)
DEFAULT_REQS_PER_HUMAN_SESSION = 60.0


def _parse_tier_spec(
    raw_tier: str,
    in_memory_mb: int,
    sqlite_max_mb: int,
    max_patches: int,
    mb_per_patch: float = 2.66,
) -> dict[str, Any]:
    token = raw_tier.strip().lower()
    if token.startswith("ram_"):
        scope = "ram"
        pct = int(token.split("_", 1)[1].rstrip("%"))
    elif token.startswith("db_"):
        scope = "db"
        pct = int(token.split("_", 1)[1].rstrip("%"))
    else:
        scope = "db"
        pct = int(token.rstrip("%"))
        token = f"db_{pct}"
    base_mb = in_memory_mb if scope == "ram" else sqlite_max_mb
    pool_size = max(
        10, min(max_patches, int(round((base_mb * (pct / 100.0)) / max(0.1, mb_per_patch))))
    )
    if scope == "ram":
        seed_count = pool_size
    elif pct > 100:
        # Overflow tier starts at ~97% SQLite occupancy so cold misses immediately evict
        db97 = int(round((sqlite_max_mb * 0.97) / max(0.1, mb_per_patch)))
        seed_count = max(10, min(pool_size - 4, db97))
    else:
        # Disk tiers start ~92% seeded with ~8% uncached frontier for realistic cold churn
        seed_count = max(8, min(pool_size - 2, int(round(pool_size * 0.92))))
    return {
        "label": token,
        "scope": scope,
        "pct": pct,
        "pool_size": pool_size,
        "seed_count": seed_count,
    }


def _clear_mem_lru(cache: Any) -> None:
    with cache._mem_cache._lock:
        cache._mem_cache._entries.clear()
        cache._mem_cache._tag_to_keys.clear()
        cache._mem_cache._current_bytes = 0


def run_stress_server(
    *,
    port: int,
    replay_url: str,
    db_path: Path,
    backend_dir: Path,
    vcpus: int,
    coadd_workers: int,
    in_memory_mb: int,
    sqlite_max_mb: int,
) -> None:
    """Launch an instrumented FastAPI stress server using real HTTP/FITS loopback replay."""
    apply_cpu_affinity(vcpus)
    resolved_coadds = coadd_workers if coadd_workers > 0 else compute_dynamic_coadd_workers(vcpus)

    sys.path.insert(0, str(backend_dir))
    os.environ["SQLITE_DB_PATH"] = str(db_path)
    os.environ["ENABLE_ARCHIVAL_DATA"] = "true"
    os.environ["IN_MEMORY_CACHE_MB"] = str(in_memory_mb)
    os.environ["ARCHIVAL_MAX_CONCURRENT_COADDS"] = str(resolved_coadds)
    os.environ["COLD_MISS_RATE_LIMIT_PER_IP_PER_MIN"] = "0"
    os.environ["LOG_LEVEL"] = "WARNING"

    install_loopback_upstream_redirect(replay_url)

    import uvicorn

    from app.main import create_app
    from app.services import catalog_clients as cc_mod
    from app.services.backend_service import StarHuntersBackendService
    from app.services.spatial_cache import SpatialSqliteCache
    from app.utils.astronomy import datetime_to_mjd

    cache = SpatialSqliteCache(
        db_path=str(db_path),
        max_cache_bytes=int(sqlite_max_mb) * 1024 * 1024,
        max_memory_bytes=int(in_memory_mb) * 1024 * 1024,
    )
    seed_benchmark_ephemeris(
        cache,
        cc_mod.HORIZONS_FEATURED_BODIES,
        datetime_to_mjd(),
        source="jpl_horizons_stress",
    )
    stats_lock, stats = instrument_cache(cache, track_evictions=True)

    service = StarHuntersBackendService(
        cache=cache,
        enable_archival_data=True,
    )
    instrument_backend_functions(service, stats_lock, stats)

    app = create_app(service)
    register_bench_stats_route(app, cache, stats_lock, stats, include_evictions=True)

    @app.post("/internal/bench-save-snapshot")
    async def bench_save_snapshot(payload: dict[str, Any]) -> dict[str, Any]:
        dst = Path(str(payload["snapshot_path"]))
        with cache.connection() as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        cache.close()
        copy_db_group(db_path, dst)
        return {"saved": str(dst)}

    @app.post("/internal/bench-restore-snapshot")
    async def bench_restore_snapshot(payload: dict[str, Any]) -> dict[str, Any]:
        src_raw = payload.get("snapshot_path")
        service.cancel_background_tasks()
        cache.close()
        _clear_mem_lru(cache)
        if src_raw:
            copy_db_group(Path(str(src_raw)), db_path)
        else:
            unlink_db_group(db_path)
            cache._init_db()
            seed_benchmark_ephemeris(
                cache,
                cc_mod.HORIZONS_FEATURED_BODIES,
                datetime_to_mjd(),
                source="jpl_horizons_stress",
            )
        return {"restored": str(src_raw or "empty")}

    # Ensure internal snapshot routes precede SPA catch-all mount
    for _ in range(2):
        app.router.routes.insert(0, app.router.routes.pop())

    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


def _pick_patch_80_20(
    rng: random.Random,
    active_pool: list[dict[str, Any]],
    frontier_start_idx: int,
    frontier_deck: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Drive controlled frontier cold misses while preserving realistic 80/20 hot reuse."""
    if frontier_deck and rng.random() < 0.55:
        return frontier_deck.pop()
    if rng.random() < 0.25 and frontier_start_idx < len(active_pool):
        return active_pool[rng.randint(frontier_start_idx, len(active_pool) - 1)]
    if rng.random() < 0.50:
        top_n = max(1, len(active_pool) // 8)
        return active_pool[rng.randint(0, top_n - 1)]
    return active_pool[rng.randint(0, len(active_pool) - 1)]


async def _execute_user_journey(
    client: Any,
    user_rng: random.Random,
    archetype: dict[str, Any],
    active_pool: list[dict[str, Any]],
    frontier_start_idx: int,
    frontier_deck: list[dict[str, Any]],
    action_buckets: dict[str, list[dict[str, Any]]],
    records: list[dict[str, Any]],
    user_id: int = 0,
) -> int:
    """Execute curated actions (zero timer sleeps) matching the chosen archetype."""
    user_headers = {
        "X-Forwarded-For": f"10.{(user_id // 256) % 256}.{user_id % 256}.1",
        "User-Agent": f"StarHuntersBench/{user_id}",
    }
    target_actions = user_rng.randint(archetype["min_actions"], archetype["max_actions"])
    name = archetype["name"]
    actions_done = 0

    search_acts = action_buckets["/api/v1/catalogs/search"]
    e2s_acts = action_buckets["/api/v1/earth-to-sky"]
    fov_acts = action_buckets["/api/v1/solar-system/in-fov"]
    epoch_acts = action_buckets["/api/v1/catalogs/object-epochs"]
    most_acts = action_buckets["/api/v1/solar-system/most"]
    frame_modes = action_buckets["/api/v1/frames"]

    herd_patch = active_pool[min(len(active_pool) - 1, frontier_start_idx)]

    while actions_done < target_actions:
        if name == "rapid_globe_frustum_thrasher":
            for _ in range(user_rng.randint(6, 10)):
                act = user_rng.choice(fov_acts)
                await timed_get(client, act["endpoint"], act["params"], records, "in_fov")
                actions_done += 1
                if actions_done >= target_actions:
                    break
            act_s = user_rng.choice(search_acts)
            await timed_get(client, act_s["endpoint"], act_s["params"], records, "search")
            actions_done += 1
            continue

        if name in ("zenith_to_blinker", "capital_city_hopper"):
            e2s = user_rng.choice(e2s_acts)
            await timed_get(client, e2s["endpoint"], e2s["params"], records, "earth_to_sky")
            actions_done += 1
        elif name in ("search_blinker_spectra", "spectroscopy_lab_intensive"):
            sa = user_rng.choice(search_acts)
            await timed_get(client, sa["endpoint"], sa["params"], records, "search")
            actions_done += 1
        elif name == "solar_system_most_tracker":
            ma = user_rng.choice(most_acts)
            await timed_get(client, ma["endpoint"], ma["params"], records, "most")
            ea = user_rng.choice(epoch_acts)
            await timed_get(client, ea["endpoint"], ea["params"], records, "object_epochs")
            actions_done += 2

        if name == "thundering_herd_coalescer":
            patch = herd_patch
        elif name == "deep_cold_sky_sweep":
            if frontier_deck:
                patch = frontier_deck.pop()
            else:
                patch = active_pool[user_rng.randint(frontier_start_idx, len(active_pool) - 1)]
        elif name == "polar_boundary_edge":
            patch = active_pool[-1 - (user_rng.randint(0, min(25, len(active_pool) - 1)))]
        else:
            patch = _pick_patch_80_20(user_rng, active_pool, frontier_start_idx, frontier_deck)

        ra, dec = patch["ra"], patch["dec"]
        fm = user_rng.choice(frame_modes)["params"]
        is_legacy = name == "legacy_float32_identity"
        precision = "float32" if is_legacy else fm["precision"]
        frame_headers = {"Accept-Encoding": "identity"} if is_legacy else None

        spec_prob = 0.80 if name == "spectroscopy_lab_intensive" else 0.35
        want_spectrum = user_rng.random() < spec_prob and (actions_done + 5) < target_actions
        actions_done += await fetch_patch_and_frames(
            client,
            ra,
            dec,
            records,
            catalogs_endpoint="catalogs",
            sky_patch_endpoint="sky_patch",
            frame_endpoint=f"frame:{precision}",
            spectrum_endpoint="spectrum",
            fetch_spectrum=want_spectrum,
            spectrum_label=patch["label"],
            precision=precision,
            frame_headers=frame_headers,
            user_headers=user_headers,
        )

        for _ in range(user_rng.randint(1, 2)):
            if actions_done >= target_actions:
                break
            fa = user_rng.choice(fov_acts)
            await timed_get(client, fa["endpoint"], fa["params"], records, "in_fov")
            actions_done += 1

    return actions_done


async def _warm_patches(
    base_url: str,
    pool: list[dict[str, Any]],
    *,
    concurrency: int = 10,
    warm_frames: bool = True,
) -> None:
    """Populate SQLite and/or RAM LRU for ``pool`` via real backend endpoints."""
    import httpx

    if not pool:
        return
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    for p in pool:
        queue.put_nowait(p)

    async with httpx.AsyncClient(
        base_url=base_url,
        timeout=httpx.Timeout(90.0, connect=10.0),
        headers={"Accept-Encoding": "gzip"},
        limits=httpx.Limits(max_connections=max(32, concurrency * 6)),
    ) as client:

        async def _get_retry(url: str, *, params: dict[str, Any], hdrs: dict[str, str] | None = None) -> httpx.Response:
            for attempt in range(3):
                try:
                    return await client.get(url, params=params, headers=hdrs)
                except httpx.TransportError:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(0.05 * (attempt + 1))
            raise AssertionError("unreachable")

        async def _worker() -> None:
            while True:
                try:
                    patch = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                headers = {
                    "X-Forwarded-For": "10.250.0.1",
                    "User-Agent": "StarHuntersPrewarm/1",
                }
                await _get_retry(
                    "/api/v1/catalogs",
                    params={
                        "ra": patch["ra"],
                        "dec": patch["dec"],
                        "fov": 5.0,
                        "live_catalogs": "true",
                    },
                    hdrs=headers,
                )
                pr = await _get_retry(
                    "/api/v1/sky-patch",
                    params={
                        "ra": patch["ra"],
                        "dec": patch["dec"],
                        "fov": 5.0,
                        "live_catalogs": "true",
                    },
                    hdrs=headers,
                )
                if warm_frames and pr.status_code == 200:
                    manifest = pr.json()
                    urls: list[tuple[str, dict[str, Any]]] = []
                    for ep in manifest.get("epochs", []):
                        if ep.get("detectors_data_url"):
                            urls.append((ep["detectors_data_url"], {"precision": "float32"}))
                        if ep.get("flags_mask_url"):
                            urls.append((ep["flags_mask_url"], {}))
                    if urls:
                        await asyncio.gather(*(_get_retry(u, params=p) for u, p in urls))

        await asyncio.gather(*(_worker() for _ in range(max(1, concurrency))))


async def _build_tier_snapshots_once(
    base_url: str,
    patches: list[dict[str, Any]],
    tier_specs: list[dict[str, Any]],
    snapshot_dir: Path,
    *,
    concurrency: int,
) -> dict[int, Path]:
    """Progressively prewarm unique ``seed_count`` checkpoints in a single pass."""
    import httpx

    snapshot_dir.mkdir(parents=True, exist_ok=True)
    needed_counts = sorted(
        {int(ts["seed_count"]) for ts in tier_specs if int(ts["seed_count"]) > 0}
    )
    snapshots: dict[int, Path] = {}
    if not needed_counts:
        return snapshots

    cursor = 0
    async with httpx.AsyncClient(base_url=base_url, timeout=60.0) as admin:
        for count in needed_counts:
            slice_to_warm = patches[cursor:count]
            if slice_to_warm:
                t0 = time.perf_counter()
                print(
                    f"[snapshots] Pre-warming patches [{cursor}..{count}] "
                    f"({len(slice_to_warm)} new patches)...",
                    flush=True,
                )
                await _warm_patches(
                    base_url,
                    slice_to_warm,
                    concurrency=concurrency,
                    warm_frames=True,
                )
                elapsed_warm = time.perf_counter() - t0
                print(
                    f"[snapshots] Reached {count} cached patches in {elapsed_warm:.1f}s.",
                    flush=True,
                )
            snap_file = snapshot_dir / f"tier_seed_{count}.db"
            unlink_db_group(snap_file)
            resp = await admin.post(
                "/internal/bench-save-snapshot",
                json={"snapshot_path": str(snap_file)},
            )
            resp.raise_for_status()
            snapshots[count] = snap_file
            cursor = count
    return snapshots


async def _prepare_cell_cache_state(
    base_url: str,
    tier_spec: dict[str, Any],
    patches: list[dict[str, Any]],
    snapshots: dict[int, Path],
    *,
    no_prewarm: bool,
) -> int:
    """Restore the target SQLite snapshot and warm RAM LRU when testing RAM-resident tiers."""
    import httpx

    async with httpx.AsyncClient(base_url=base_url, timeout=60.0) as admin:
        if no_prewarm:
            (await admin.post("/internal/bench-restore-snapshot", json={})).raise_for_status()
            return 0

        seed_count = int(tier_spec["seed_count"])
        snap = snapshots.get(seed_count)
        (
            await admin.post(
                "/internal/bench-restore-snapshot",
                json={"snapshot_path": str(snap) if snap else None},
            )
        ).raise_for_status()

    # Warm in-process _MemoryLruCache from the restored SQLite DB (~0.2-0.5s, zero cold co-adds)
    scope = str(tier_spec["scope"])
    seed_count = int(tier_spec["seed_count"])
    ram_warm_slice = (
        patches[:seed_count]
        if scope == "ram"
        else patches[: min(seed_count, max(12, seed_count // 4))]
    )
    await _warm_patches(base_url, ram_warm_slice, concurrency=16, warm_frames=True)
    return seed_count


def _compute_littles_law_metrics(
    requests_per_sec: float,
    mean_latency_ms: float,
    total_wire_mb: float,
    total_requests: int,
    *,
    think_time_req_s: float = DEFAULT_THINK_TIME_REQ_S,
    reqs_per_session: float = DEFAULT_REQS_PER_HUMAN_SESSION,
) -> dict[str, float]:
    """Derive human concurrency & arrival ceilings from closed-loop throughput (Little's Law)."""
    mean_r_s = max(0.0, float(mean_latency_ms) / 1000.0)
    est_concurrent_humans = requests_per_sec * (mean_r_s + think_time_req_s)
    sessions_per_min = (requests_per_sec * 60.0) / max(1.0, reqs_per_session)
    wire_mb_per_req = total_wire_mb / max(1, total_requests)
    wire_mb_per_session = wire_mb_per_req * reqs_per_session
    return {
        "assumed_inter_request_think_s": round(think_time_req_s, 2),
        "assumed_reqs_per_session": round(reqs_per_session, 1),
        "sustainable_concurrent_humans": round(est_concurrent_humans, 1),
        "sustainable_arrivals_per_min": round(sessions_per_min, 1),
        "est_wire_mb_per_session": round(wire_mb_per_session, 2),
    }


def _compute_fly_ceiling_table(wire_mb_per_session: float) -> list[dict[str, Any]]:
    """Compute Fly.io $5/month compute + outbound egress ceilings from measured wire egress."""
    egress_usd_per_gb = 0.02
    vol_usd_mo = 0.30  # 2GB NVMe volume @ $0.15/GB-mo
    avail_usd = 5.00 - vol_usd_mo
    configs = [
        ("shared-cpu-2x · 2GB RAM + 2GB Vol", 0.0194),
        ("shared-cpu-4x · 4GB RAM + 2GB Vol", 0.0388),
        ("performance-2x · 4GB RAM + 2GB Vol", 0.0861),
    ]
    rows: list[dict[str, Any]] = []
    egress_gb_20cpm = (wire_mb_per_session * 1200.0) / 1024.0
    for label, compute_hr in configs:
        demo_hrs = avail_usd / compute_hr
        cost_0pct = compute_hr + egress_gb_20cpm * egress_usd_per_gb
        cost_80pct = compute_hr + egress_gb_20cpm * 0.20 * egress_usd_per_gb
        hrs_0 = avail_usd / cost_0pct
        hrs_80 = avail_usd / cost_80pct
        rows.append(
            {
                "label": label,
                "compute_usd_hr": compute_hr,
                "demo_hrs_mo": round(demo_hrs, 1),
                "peak_20cpm_cold_hrs": round(hrs_0, 1),
                "peak_20cpm_cold_sessions": int(hrs_0 * 1200),
                "peak_20cpm_80pct_cache_hrs": round(hrs_80, 1),
                "peak_20cpm_80pct_cache_sessions": int(hrs_80 * 1200),
            }
        )
    return rows


async def run_stage(
    stage_spec: dict[str, Any],
    base_url: str,
    patches: list[dict[str, Any]],
    seeded_count: int,
    archetypes: list[dict[str, Any]],
    action_buckets: dict[str, list[dict[str, Any]]],
    sampler: ProcTelemetrySampler,
    *,
    users_per_stage: int,
    seed: int,
) -> dict[str, Any]:
    """Execute one Concurrency x Saturation cell and return HTTP, cache, and function metrics."""
    import httpx

    concurrency = int(stage_spec["concurrency"])
    pct = int(stage_spec["dataset_pct"])
    tier_label = str(stage_spec["tier_label"])
    pool_size = max(10, min(len(patches), int(stage_spec["pool_size"])))
    active_pool = patches[:pool_size]
    frontier_start_idx = min(seeded_count, max(0, pool_size - 1))
    frontier_deck = list(patches[seeded_count:pool_size]) if seeded_count < pool_size else []
    deck_rng = random.Random(seed * 10_000 + int(stage_spec["stage"]) * 31 + pct)
    deck_rng.shuffle(frontier_deck)

    weights = [a["weight"] for a in archetypes]
    records: list[dict[str, Any]] = []
    flow_latencies_ms: dict[str, list[float]] = defaultdict(list)
    flow_counts: dict[str, int] = defaultdict(int)
    actions_executed = 0

    user_queue: asyncio.Queue[int] = asyncio.Queue()
    for uid in range(users_per_stage):
        user_queue.put_nowait(uid)

    async with httpx.AsyncClient(
        base_url=base_url,
        timeout=httpx.Timeout(120.0, connect=10.0),
        headers={"Accept-Encoding": "gzip"},
        limits=httpx.Limits(
            max_connections=max(64, concurrency * 8),
            max_keepalive_connections=max(32, concurrency * 4),
        ),
    ) as client:
        before_cache = (
            await client.get("/internal/bench-cache-stats", params={"reset_fn_samples": "true"})
        ).json()
        sampler.reset_samples()
        t0 = time.perf_counter()

        async def _worker() -> None:
            nonlocal actions_executed
            while True:
                try:
                    uid = user_queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                urng = random.Random(
                    seed * 100_000 + int(stage_spec["stage"]) * 1000 + pct * 7 + uid
                )
                arch = urng.choices(archetypes, weights=weights, k=1)[0]
                ut0 = time.perf_counter()
                done = await _execute_user_journey(
                    client,
                    urng,
                    arch,
                    active_pool,
                    frontier_start_idx,
                    frontier_deck,
                    action_buckets,
                    records,
                    user_id=uid,
                )
                flow_latencies_ms[arch["name"]].append((time.perf_counter() - ut0) * 1000.0)
                flow_counts[arch["name"]] += 1
                actions_executed += done

        await asyncio.gather(*(_worker() for _ in range(concurrency)))
        elapsed_s = time.perf_counter() - t0
        after_cache = (await client.get("/internal/bench-cache-stats")).json()

    proc_samples = sampler.snapshot()
    endpoint_summary = summarize_endpoints(records, include_extended=False)
    fn_delta = compute_function_stats_delta(
        before_cache.get("function_stats", {}),
        after_cache.get("function_stats", {}),
    )

    all_lats = [r["ms"] for r in records]
    all_p50, all_p95, all_p99 = percentiles(all_lats, (50.0, 95.0, 99.0))
    cpu_vals = [s["cpu_pct_total"] for s in proc_samples]
    rss_vals = [s["rss_mb"] for s in proc_samples]
    hwm_vals = [s["hwm_mb"] for s in proc_samples]
    io_r_mb = (
        (proc_samples[-1]["io_read_bytes"] - proc_samples[0]["io_read_bytes"]) / (1024 * 1024)
        if len(proc_samples) >= 2
        else 0.0
    )
    io_w_mb = (
        (proc_samples[-1]["io_write_bytes"] - proc_samples[0]["io_write_bytes"]) / (1024 * 1024)
        if len(proc_samples) >= 2
        else 0.0
    )
    total_wire_mb = sum(r["wire_bytes"] for r in records) / (1024 * 1024)
    req_per_s = len(records) / max(0.001, elapsed_s)

    delta_tiers = {
        k: after_cache["tier_outcomes"].get(k, 0) - before_cache["tier_outcomes"].get(k, 0)
        for k in sorted(set(before_cache["tier_outcomes"]) | set(after_cache["tier_outcomes"]))
    }

    flow_summary = {
        fname: {
            "users": flow_counts[fname],
            "mean_journey_ms": round(statistics.mean(lats), 1),
            "p95_journey_ms": round(percentiles(lats, (95.0,))[0], 1),
        }
        for fname, lats in sorted(flow_latencies_ms.items())
    }

    p_cnt = max(1, int(after_cache["sqlite_tables"]["sky_patches_count"]))
    avg_patch_mb = round(
        after_cache["sqlite_tables"]["sky_patches_bytes"] / (1024 * 1024 * p_cnt), 3
    )
    littles = _compute_littles_law_metrics(
        requests_per_sec=req_per_s,
        mean_latency_ms=statistics.mean(all_lats) if all_lats else 0.0,
        total_wire_mb=total_wire_mb,
        total_requests=len(records),
    )

    return {
        "stage": stage_spec["stage"],
        "tier": stage_spec["tier"],
        "tier_label": tier_label,
        "concurrency": concurrency,
        "saturation_pct": pct,
        "active_patch_pool": pool_size,
        "seeded_patches_start": seeded_count,
        "users_completed": users_per_stage,
        "elapsed_s": round(elapsed_s, 2),
        "total_http_requests": len(records),
        "total_actions_executed": actions_executed,
        "throughput": {
            "requests_per_sec": round(req_per_s, 2),
            "actions_per_sec": round(actions_executed / max(0.001, elapsed_s), 2),
            "users_per_sec": round(users_per_stage / max(0.001, elapsed_s), 2),
            "egress_mbps": round((total_wire_mb * 8.0) / max(0.001, elapsed_s), 2),
        },
        "littles_law_human_capacity": littles,
        "overall_http_latency_ms": {
            "mean_ms": round(statistics.mean(all_lats), 2) if all_lats else 0.0,
            "p50_ms": round(all_p50, 2),
            "p95_ms": round(all_p95, 2),
            "p99_ms": round(all_p99, 2),
            "max_ms": round(max(all_lats), 2) if all_lats else 0.0,
            "total_errors": sum(1 for r in records if r["status"] >= 400),
        },
        "resources": {
            "avg_cpu_1vcpu_pct": round(statistics.mean(cpu_vals), 1) if cpu_vals else 0.0,
            "peak_cpu_1vcpu_pct": round(max(cpu_vals), 1) if cpu_vals else 0.0,
            "peak_rss_mb": round(max(rss_vals), 1) if rss_vals else 0.0,
            "peak_hwm_mb": round(max(hwm_vals), 1) if hwm_vals else 0.0,
            "io_read_mb": round(max(0.0, io_r_mb), 2),
            "io_write_mb": round(max(0.0, io_w_mb), 2),
            "db_disk_mb_end": proc_samples[-1]["db_disk_mb"] if proc_samples else 0.0,
        },
        "caches": {
            "mem_lru_used_mb": round(after_cache["mem_lru_current_bytes"] / (1024 * 1024), 2),
            "mem_lru_evictions_delta": after_cache["mem_lru_evictions"]
            - before_cache["mem_lru_evictions"],
            "sqlite_patches_resident": after_cache["sqlite_tables"]["sky_patches_count"],
            "sqlite_logical_mb": round(
                after_cache["sqlite_tables"]["sky_patches_bytes"] / (1024 * 1024), 2
            ),
            "avg_sqlite_mb_per_patch": avg_patch_mb,
            "sqlite_evictions_delta": after_cache["sqlite_evictions"]
            - before_cache["sqlite_evictions"],
            "cold_coadds_delta": after_cache["cold_coadd_calls"] - before_cache["cold_coadd_calls"],
            "cold_spectra_delta": after_cache["cold_spectrum_calls"]
            - before_cache["cold_spectrum_calls"],
            "tier_outcomes_delta": delta_tiers,
        },
        "function_breakdown": fn_delta,
        "endpoints": endpoint_summary,
        "user_flows": flow_summary,
    }


def _aggregate_overall_functions(stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    totals: dict[str, dict[str, float]] = defaultdict(
        lambda: {"calls": 0.0, "errors": 0.0, "wall_ms": 0.0, "cpu_ms": 0.0}
    )
    grand_cpu = 0.0
    for st in stages:
        for fname, fm in st.get("function_breakdown", {}).items():
            b = totals[fname]
            b["calls"] += float(fm["calls"])
            b["errors"] += float(fm["errors"])
            b["wall_ms"] += float(fm["total_wall_ms"])
            b["cpu_ms"] += float(fm["total_cpu_ms"])
            grand_cpu += float(fm["total_cpu_ms"])
    rows: list[dict[str, Any]] = []
    for fname, b in sorted(totals.items(), key=lambda kv: -kv[1]["cpu_ms"]):
        calls = max(1, int(b["calls"]))
        rows.append(
            {
                "function": fname,
                "calls": int(b["calls"]),
                "errors": int(b["errors"]),
                "total_cpu_s": round(b["cpu_ms"] / 1000.0, 2),
                "mean_cpu_ms": round(b["cpu_ms"] / calls, 2),
                "cpu_share_pct": round((b["cpu_ms"] / grand_cpu) * 100.0, 1)
                if grand_cpu > 0.0
                else 0.0,
                "total_wall_s": round(b["wall_ms"] / 1000.0, 2),
                "mean_wall_ms": round(b["wall_ms"] / calls, 2),
            }
        )
    return rows


def build_stress_report(payload: dict[str, Any]) -> str:
    """Format the 5x5 matrix, function CPU attribution, and Little's Law report."""
    cfg = payload["config"]
    stages = payload["stages"]
    concurrencies = cfg.get("concurrencies", [])
    tiers = cfg.get("tiers", [])
    ram_ratio = round(cfg["in_memory_cache_mb"] / max(1, cfg["sqlite_max_cache_mb"]), 3)
    io_reserved = max(1, cfg["vcpus"] - cfg["coadd_workers"])

    matrix_hdr = (
        "| Concurrency | Tier | Pool | Reqs | Throughput (`req/s` · `act/s`) "
        "| Mean / p50 / p95 / p99 (ms) | Errors | Avg / Peak CPU | Peak RSS "
        "| RAM Used (`Evicts`) | SQLite (`Logical MB` · `Evicts`) |"
    )
    tier_hdr = (
        "| Stage | Tier | RAM LRU Hits | SQLite Hits | Cold Misses "
        "| RAM % / SQLite % / Combined Hit % | Cold Coadds | Cold Spectra |"
    )
    fn_hdr = (
        "| Backend Function / Stage | Calls | Errors | Total Thread CPU (s) "
        "| Mean CPU / Call (ms) | Share of Tracked CPU (%) "
        "| Total Wall Time (s) | Mean Wall / Call (ms) |"
    )
    ll_hdr = (
        "| Stage | Tier | Measured `req/s` | Mean / p95 Latency (ms) "
        "| Sustainable Concurrent Humans (`N`) | Max Arrival Rate (`sessions/min`) "
        "| Wire Egress (`MB/session`) |"
    )
    fly_hdr = (
        "| Fly.io Machine Tier | Compute (`$/hr`) | Warm Demo Uptime (`hrs/mo`) "
        "| 20 Conn/Min Peak @ 0% Client Cache (`hrs` · `sessions`) "
        "| 20 Conn/Min Peak @ 80% Client Cache (`hrs` · `sessions`) |"
    )
    ep_hdr = "| Endpoint | Count | Errors | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) |"

    lines = [
        f"# {len(concurrencies)}×{len(tiers)} Production-Fidelity Stress & Resource Report",
        "",
        (
            f"- **Generated:** `{payload.get('generated_at_utc', 'unknown')}` "
            f"(commit `{payload.get('git_commit', 'unknown')}`)"
        ),
        (
            f"- **Target Configuration:** `{cfg['vcpus']}` vCPUs "
            f"(`{cfg['coadd_workers']}` coadd workers + `{io_reserved}` I/O+asyncio core(s)), "
            f"`{cfg['in_memory_cache_mb']} MB` RAM LRU, `{cfg['sqlite_max_cache_mb']} MB` "
            f"SQLite Cap (`RAM:SQLite = {ram_ratio}:1`)"
        ),
        (
            f"- **Upstream Simulation:** Airgapped HTTP/1.1 Loopback Replay "
            f"(`{cfg['upstream_latency_ms']} ms` artificial network RTT; real 6-HDU SPHEREx "
            "`TAN-SIP` MEF FITS, WISE `.fits/.gz`, SkyView `.fits`, and Gaia/SIMBAD TAP JSON)"
        ),
        (
            f"- **Dataset & Load:** `{cfg['dataset_patches']}` unique patches, "
            f"`{cfg['users_per_tier']}` users/cell (`0` client sleeps, tier snapshots pre-built)"
        ),
        "",
        "## 1. Complete Concurrency × Saturation Matrix",
        "",
        matrix_hdr,
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in stages:
        ol = s["overall_http_latency_ms"]
        tp = s["throughput"]
        rs = s["resources"]
        cc = s["caches"]
        tlabel = s["tier_label"]
        sq_mb = cc["sqlite_logical_mb"]
        mem_u = cc["mem_lru_used_mb"]
        mem_ev = cc["mem_lru_evictions_delta"]
        lines.append(
            f"| **C={s['concurrency']}** | **{tlabel}** | {s['active_patch_pool']} | "
            f"{s['total_http_requests']} | {tp['requests_per_sec']} · {tp['actions_per_sec']} | "
            f"**{ol['mean_ms']}** / {ol['p50_ms']} / {ol['p95_ms']} / {ol['p99_ms']} | "
            f"{ol['total_errors']} | {rs['avg_cpu_1vcpu_pct']}% / {rs['peak_cpu_1vcpu_pct']}% | "
            f"{rs['peak_rss_mb']} MB | {mem_u} MB ({mem_ev}) | "
            f"{cc['sqlite_patches_resident']} ({sq_mb} MB · {cc['sqlite_evictions_delta']}) |"
        )

    lines.extend(
        [
            "",
            "## 2. Cache Tier Hit-Rate & Cold Archival Synthesis Breakdown",
            "",
            tier_hdr,
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for s in stages:
        to = s["caches"].get("tier_outcomes_delta", {})
        ram_h = sum(v for k, v in to.items() if k.endswith(":in_memory_lru"))
        sql_h = sum(v for k, v in to.items() if k.endswith(":sqlite_disk"))
        miss = sum(v for k, v in to.items() if k.endswith(":miss"))
        tot = max(1, ram_h + sql_h + miss)
        lines.append(
            f"| C={s['concurrency']} | `{s['tier_label']}` | {ram_h} | {sql_h} | {miss} | "
            f"{ram_h * 100.0 / tot:.1f}% / {sql_h * 100.0 / tot:.1f}% / "
            f"**{(ram_h + sql_h) * 100.0 / tot:.1f}%** | "
            f"{s['caches']['cold_coadds_delta']} | {s['caches']['cold_spectra_delta']} |"
        )

    agg_fns = payload.get("overall_function_attribution", [])
    if agg_fns:
        lines.extend(
            [
                "",
                "## 3. Cumulative Per-Function CPU & Wall-Time Attribution Across All Stages",
                "",
                fn_hdr,
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for fn in agg_fns:
            lines.append(
                f"| `{fn['function']}` | {fn['calls']} | {fn['errors']} | "
                f"**{fn['total_cpu_s']}s** | {fn['mean_cpu_ms']} ms | "
                f"**{fn['cpu_share_pct']}%** | {fn['total_wall_s']}s | {fn['mean_wall_ms']} ms |"
            )

    lines.extend(
        [
            "",
            "## 4. Little's Law Real-World Human Concurrency & Arrival Ceilings",
            "",
            (
                "Using Little's Law "
                "($N_{\\text{humans}} = X_{\\text{req/s}} \\cdot (\\bar{R} + Z)$)"
                f" at an interactive human think interval of `Z = {DEFAULT_THINK_TIME_REQ_S}s` "
                f"between HTTP requests (~`{int(DEFAULT_REQS_PER_HUMAN_SESSION)}` requests "
                "over a ~`90s` session):"
            ),
            "",
            ll_hdr,
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for s in stages:
        ll = s["littles_law_human_capacity"]
        ol = s["overall_http_latency_ms"]
        nh = ll["sustainable_concurrent_humans"]
        am = ll["sustainable_arrivals_per_min"]
        wm = ll["est_wire_mb_per_session"]
        lines.append(
            f"| C={s['concurrency']} | `{s['tier_label']}` | "
            f"{s['throughput']['requests_per_sec']} | {ol['mean_ms']} / {ol['p95_ms']} ms | "
            f"**{nh} users** | **{am} conn/min** | {wm} MB |"
        )

    fly_rows = payload.get("fly_five_dollar_ceiling", [])
    if fly_rows:
        lines.extend(
            [
                "",
                "## 5. Fly.io $5/Month Sustainability Ceiling (Compute + 2GB Vol + Egress)",
                "",
                fly_hdr,
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for fr in fly_rows:
            c_h = fr["peak_20cpm_cold_hrs"]
            c_s = fr["peak_20cpm_cold_sessions"]
            w_h = fr["peak_20cpm_80pct_cache_hrs"]
            w_s = fr["peak_20cpm_80pct_cache_sessions"]
            lines.append(
                f"| **{fr['label']}** | ${fr['compute_usd_hr']:.4f}/hr | "
                f"**{fr['demo_hrs_mo']} hrs** | {c_h} hrs ({c_s:,}) | **{w_h} hrs** ({w_s:,}) |"
            )

    last_tier = str(tiers[-1]) if tiers else "db_125"
    lines.extend(["", f"## 6. Endpoint Latency Breakdown at Max Saturation (`{last_tier}`)", ""])
    for s in [st for st in stages if st["tier_label"] == last_tier]:
        lines.extend(
            [
                f"### `C={s['concurrency']}` @ `{s['tier_label']}`",
                "",
                ep_hdr,
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for ep, em in sorted(s.get("endpoints", {}).items(), key=lambda kv: -kv[1]["mean_ms"]):
            lines.append(
                f"| `{ep}` | {em['count']} | {em['errors']} | **{em['mean_ms']}** | "
                f"{em['p50_ms']} | {em['p95_ms']} | {em['p99_ms']} | {em['max_ms']} |"
            )
        lines.append("")

    if payload.get("isolated_resource_profile") is not None:
        lines.extend(
            [
                "## 7. Linked Isolated Per-Function `VmHWM` RAM Profile",
                "",
                (
                    "See `benchmarks/results/resource_profile_report.md` for clean "
                    "fresh-subprocess C+Python peak RSS deltas across individual functions "
                    "and `1..N` concurrent co-adds."
                ),
                "",
            ]
        )

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="5x5 Production-Fidelity Stress & Resource Attribution Suite"
    )
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=18090)
    parser.add_argument("--replay-url", type=str, default="")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument(
        "--backend-dir",
        type=Path,
        default=None,
        help="Backend directory under test (defaults to STAR_HUNTERS_BACKEND_DIR or repo backend/)",
    )
    parser.add_argument("--vcpus", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--coadd-workers", type=int, default=0, help="0 = dynamic core formula")
    parser.add_argument("--in-memory-mb", type=int, default=192)
    parser.add_argument("--sqlite-max-mb", type=int, default=512)
    parser.add_argument("--mb-per-patch", type=float, default=2.66)
    parser.add_argument(
        "--ram-ratio",
        type=float,
        default=0.0,
        help="If >0, set in-memory-mb = sqlite-max-mb * ram-ratio",
    )
    parser.add_argument(
        "--upstream-latency-ms",
        type=float,
        default=0.0,
        help="Simulated upstream RTT in ms on loopback HTTP (default: 0.0 for hardware limits)",
    )
    parser.add_argument("--auto-clamp", action="store_true")
    parser.add_argument(
        "--users-per-tier",
        type=int,
        default=24,
        help="Spawned zero-sleep users per (Concurrency x Tier) cell (default: 24)",
    )
    parser.add_argument("--stages", type=str, default="")
    parser.add_argument("--tiers", type=str, default="")
    parser.add_argument("--no-prewarm", action="store_true")
    parser.add_argument(
        "--with-profile",
        action="store_true",
        help="Also run profile_resources.py isolated VmHWM profiler before the 5x5 matrix",
    )
    parser.add_argument("--probe-resources", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    ensure_runtime_dirs()
    backend_dir = resolve_backend_dir(args.backend_dir)

    if args.probe_resources:
        print(json.dumps(probe_host_resources(args.db), indent=2), flush=True)
        return 0

    if args.serve:
        run_stress_server(
            port=args.port,
            replay_url=args.replay_url,
            db_path=args.db,
            backend_dir=backend_dir,
            vcpus=args.vcpus,
            coadd_workers=args.coadd_workers,
            in_memory_mb=args.in_memory_mb,
            sqlite_max_mb=args.sqlite_max_mb,
        )
        return 0

    if not (args.dataset_dir / "sky_patches_catalog.json").exists():
        raise FileNotFoundError(
            f"Dataset missing in {args.dataset_dir}. Run generate_stress_dataset.py first."
        )

    isolated_profile: dict[str, Any] | None = None
    if args.with_profile and not args.smoke_test:
        from profile_resources import run_resource_profile

        isolated_profile = run_resource_profile(
            dataset_dir=args.dataset_dir,
            backend_dir=backend_dir,
            iterations=3,
        )

    host_probe = probe_host_resources(args.db)
    avail_ram_mb = int(host_probe["avail_ram_mb"])
    free_disk_mb = float(host_probe["effective_free_disk_mb"])
    sqlite_max_mb = args.sqlite_max_mb
    in_memory_mb = (
        max(32, int(round(sqlite_max_mb * args.ram_ratio)))
        if args.ram_ratio > 0.0
        else args.in_memory_mb
    )
    if args.smoke_test:
        in_memory_mb = 24
        sqlite_max_mb = 48
    elif args.auto_clamp:
        in_memory_mb = min(in_memory_mb, int(host_probe["max_safe_in_memory_mb"]))
        sqlite_max_mb = min(sqlite_max_mb, int(host_probe["max_safe_sqlite_mb"]))

    total_host_cpus = int(host_probe["cpu_cores_available"])
    vcpus = min(args.vcpus, total_host_cpus)
    coadd_workers = (
        args.coadd_workers if args.coadd_workers > 0 else compute_dynamic_coadd_workers(vcpus)
    )
    backend_cpus = select_physical_first_cpus(vcpus)
    spare_cpus = [c for c in range(total_host_cpus) if c not in set(backend_cpus)]

    raw_patches = json.loads(
        (args.dataset_dir / "sky_patches_catalog.json").read_text(encoding="utf-8")
    )
    patches = [
        {
            "ra": p["ra"],
            "dec": p["dec"],
            "label": p["label"],
            "grid_key": p["grid_key"],
            "regime": p["regime"],
            "mission_profile": p.get("mission_profile", "spherex_multi"),
        }
        for p in raw_patches
    ]
    del raw_patches

    action_lib = json.loads((args.dataset_dir / "action_library.json").read_text(encoding="utf-8"))
    archetypes = action_lib["archetypes"]
    action_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for act in action_lib["actions"]:
        action_buckets[act["endpoint"]].append(act)

    if args.smoke_test:
        concurrencies = [2, 4]
        raw_tiers = ["ram_75", "db_125"]
        users_per_tier = 2
    else:
        concurrencies = (
            [int(x.strip()) for x in args.stages.split(",") if x.strip()]
            if args.stages
            else list(DEFAULT_CONCURRENCIES)
        )
        raw_tiers = (
            [x.strip() for x in args.tiers.split(",") if x.strip()]
            if args.tiers
            else list(DEFAULT_SATURATION_TIERS)
        )
        users_per_tier = max(1, int(args.users_per_tier))

    tier_specs = [
        _parse_tier_spec(
            t, in_memory_mb, sqlite_max_mb, len(patches), mb_per_patch=args.mb_per_patch
        )
        for t in raw_tiers
    ]
    tiers = [ts["label"] for ts in tier_specs]

    stages_cfg: list[dict[str, Any]] = []
    for c_idx, conc in enumerate(concurrencies, start=1):
        for t_idx, tspec in enumerate(tier_specs, start=1):
            stages_cfg.append(
                {
                    "stage": c_idx,
                    "tier": t_idx,
                    "tier_spec": tspec,
                    "tier_label": tspec["label"],
                    "concurrency": conc,
                    "dataset_pct": tspec["pct"],
                    "pool_size": tspec["pool_size"],
                }
            )

    log_path = RESULTS_DIR / "stress_server.log"
    replay_log_path = RESULTS_DIR / "stress_replay_server.log"
    snapshot_dir = DATA_DIR / "tier_snapshots"
    replay_port = pick_free_port(18091)
    server_proc: subprocess.Popen[str] | None = None
    log_fh: Any = None
    sampler: ProcTelemetrySampler | None = None

    def _stop_server() -> None:
        nonlocal server_proc, log_fh, sampler
        if sampler is not None:
            sampler.stop()
            sampler = None
        if server_proc is not None:
            if server_proc.poll() is None:
                server_proc.terminate()
                try:
                    server_proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server_proc.kill()
            server_proc = None
        if log_fh is not None:
            log_fh.close()
            log_fh = None

    def _cleanup_snapshots(snaps: dict[int, Path]) -> None:
        for sp in snaps.values():
            unlink_db_group(sp)

    snapshots: dict[int, Path] = {}
    with ReplayServerProcess(
        port=replay_port,
        dataset_dir=args.dataset_dir,
        backend_dir=backend_dir,
        log_path=replay_log_path,
        latency_ms=args.upstream_latency_ms,
        pinned_cpus=spare_cpus or None,
    ) as replay_srv:
        try:
            unlink_db_group(args.db)
            port = pick_free_port(18090)
            base_url = f"http://127.0.0.1:{port}"
            log_fh = log_path.open("w", encoding="utf-8")
            server_proc = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--serve",
                    "--port",
                    str(port),
                    "--replay-url",
                    replay_srv.base_url,
                    "--db",
                    str(args.db),
                    "--backend-dir",
                    str(backend_dir),
                    "--vcpus",
                    str(vcpus),
                    "--coadd-workers",
                    str(coadd_workers),
                    "--in-memory-mb",
                    str(in_memory_mb),
                    "--sqlite-max-mb",
                    str(sqlite_max_mb),
                ],
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                text=True,
            )

            ready = False
            for _ in range(200):
                if server_proc.poll() is not None:
                    log_fh.flush()
                    tail = log_path.read_text(encoding="utf-8")[-2000:]
                    raise RuntimeError(f"Stress server exited early:\n{tail}")
                try:
                    with urllib.request.urlopen(
                        f"{base_url}/internal/bench-cache-stats", timeout=2
                    ) as r:
                        if r.status == 200:
                            ready = True
                            break
                except Exception:
                    time.sleep(0.12)
            if not ready:
                raise RuntimeError("Timed out waiting for stress server startup")

            sampler = ProcTelemetrySampler(server_proc.pid, args.db)
            sampler.start()

            async def _execute_matrix() -> list[dict[str, Any]]:
                nonlocal snapshots
                if not args.no_prewarm:
                    snapshots = await _build_tier_snapshots_once(
                        base_url=base_url,
                        patches=patches,
                        tier_specs=tier_specs,
                        snapshot_dir=snapshot_dir,
                        concurrency=max(4, coadd_workers * 2),
                    )

                stage_results: list[dict[str, Any]] = []
                for st_spec in stages_cfg:
                    seeded = await _prepare_cell_cache_state(
                        base_url=base_url,
                        tier_spec=st_spec["tier_spec"],
                        patches=patches,
                        snapshots=snapshots,
                        no_prewarm=args.no_prewarm,
                    )
                    print(
                        f"[stress] Stage {st_spec['stage']}.{st_spec['tier']} "
                        f"C={st_spec['concurrency']} @ {st_spec['tier_label']} "
                        f"(seeded={seeded}/{st_spec['pool_size']}, users={users_per_tier})...",
                        flush=True,
                    )
                    assert sampler is not None
                    res = await run_stage(
                        st_spec,
                        base_url=base_url,
                        patches=patches,
                        seeded_count=seeded,
                        archetypes=archetypes,
                        action_buckets=action_buckets,
                        sampler=sampler,
                        users_per_stage=users_per_tier,
                        seed=args.seed,
                    )
                    ol = res["overall_http_latency_ms"]
                    cc = res["caches"]
                    ll = res["littles_law_human_capacity"]
                    print(
                        f"[stress] Done C={st_spec['concurrency']} @ {st_spec['tier_label']} "
                        f"in {res['elapsed_s']}s | req/s={res['throughput']['requests_per_sec']} | "
                        f"mean={ol['mean_ms']}ms | p95={ol['p95_ms']}ms | "
                        f"humans~{ll['sustainable_concurrent_humans']} | "
                        f"coadds={cc['cold_coadds_delta']} | "
                        f"ram_ev={cc['mem_lru_evictions_delta']} | "
                        f"db_ev={cc['sqlite_evictions_delta']}",
                        flush=True,
                    )
                    stage_results.append(res)
                return stage_results

            t_suite = time.perf_counter()
            stage_results = asyncio.run(_execute_matrix())
            suite_elapsed_s = round(time.perf_counter() - t_suite, 2)
            replay_stats = replay_srv.fetch_stats()
            _stop_server()

            overall_fns = _aggregate_overall_functions(stage_results)
            median_wire_session = (
                statistics.median(
                    [
                        s["littles_law_human_capacity"]["est_wire_mb_per_session"]
                        for s in stage_results
                    ]
                )
                if stage_results
                else 5.5
            )

            stamp = utc_timestamp_slug()
            payload: dict[str, Any] = {
                "generated_at_utc": utc_iso_now(),
                "git_commit": get_git_commit_short(),
                "config": {
                    "vcpus": vcpus,
                    "coadd_workers": coadd_workers,
                    "in_memory_cache_mb": in_memory_mb,
                    "sqlite_max_cache_mb": sqlite_max_mb,
                    "ram_ratio": args.ram_ratio,
                    "upstream_latency_ms": args.upstream_latency_ms,
                    "no_prewarm": args.no_prewarm,
                    "dataset_patches": len(patches),
                    "concurrencies": concurrencies,
                    "tiers": tiers,
                    "users_per_tier": users_per_tier,
                    "suite_elapsed_s": suite_elapsed_s,
                    "host_avail_ram_mb_at_start": avail_ram_mb,
                    "host_free_disk_mb_at_start": round(free_disk_mb, 1),
                },
                "upstream_replay_counters": replay_stats,
                "overall_function_attribution": overall_fns,
                "fly_five_dollar_ceiling": _compute_fly_ceiling_table(median_wire_session),
                "isolated_resource_profile": isolated_profile,
                "stages": stage_results,
            }

            if not args.smoke_test:
                RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                REPORT_PATH.write_text(build_stress_report(payload), encoding="utf-8")
                archive_dir = archive_dated_results([RESULTS_PATH, REPORT_PATH], stamp=stamp)
                print(
                    f"[stress] Completed in {suite_elapsed_s}s. "
                    f"Saved {RESULTS_PATH} and {REPORT_PATH} (archived to {archive_dir})",
                    flush=True,
                )
            else:
                unlink_db_group(args.db)
                print(
                    f"[stress] Smoke test passed cleanly in {suite_elapsed_s}s "
                    f"(replay={replay_stats}).",
                    flush=True,
                )
            return 0
        finally:
            _stop_server()
            _cleanup_snapshots(snapshots)


if __name__ == "__main__":
    raise SystemExit(main())
