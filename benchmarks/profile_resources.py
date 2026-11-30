#!/usr/bin/env python3
"""Isolated per-function & concurrent-coadd RAM (VmHWM / RSS) and CPU profiler.

Spawns a fresh, clean Python child process for each backend pipeline stage (and for
1..N concurrent co-add workers) against the airgapped loopback HTTP replay server.
Running each target in its own fresh process eliminates glibc malloc-arena cross-talk
so C/NumPy/Astropy/SciPy/zlib transient RSS peaks (``VmHWM`` + 2ms ``/proc/self/status``
sampling) and ``tracemalloc`` Python heap peaks are measured without interference.

Outputs:
- ``benchmarks/results/resource_profile.json``
- ``benchmarks/results/resource_profile_report.md``
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import gc
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
from pathlib import Path
from typing import Any

from lib.host import compute_dynamic_coadd_workers, pick_free_port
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
from lib.upstream_replay import ReplayServerProcess, install_loopback_upstream_redirect

DEFAULT_DATASET_DIR = DATA_DIR / "stress_dataset"
PROFILE_JSON_PATH = RESULTS_DIR / "resource_profile.json"
PROFILE_MD_PATH = RESULTS_DIR / "resource_profile_report.md"

ISOLATED_CASES: tuple[tuple[str, str], ...] = (
    ("baseline_idle_service", "Idle StarHuntersBackendService + FastAPI baseline"),
    ("irsa_sia_and_18_mef_ingest", "ingest_spherex_cutouts (SIA + 18x 6-HDU MEF HTTP + ZODI)"),
    ("fits_mef_clean_18x_inmem", "process_spherex_fits x18 raw MEFs in-memory (no HTTP)"),
    ("spherex_wcs_coadd_3pass", "coadd_spherex_epochs (18 rotated TAN-SIP -> 3x 6x256x256)"),
    ("wise_fallback_reproject", "fetch_wise_fallback (IBE CSV + W1/W2 .fits/.gz + reproject)"),
    ("skyview_fallback_reproject", "fetch_skyview_fallback (DSS2 Red/IR .fits + reproject)"),
    ("spectrum_102ch_forced", "get_forced_spectrum (6 MEFs -> 102-band aperture photometry)"),
    ("catalog_pipeline_gaia_simbad", "resolve_patch_objects (SIMBAD + Gaia TAP JSON + PM)"),
    ("synthetic_fallback_frames", "generate_synthetic_epoch_frames (2x 6x256x256 synthetic)"),
    ("sqlite_put_sky_patch", "SpatialSqliteCache.put_sky_patch (gzip + SQLite WAL write)"),
    ("sqlite_get_frame_f16_gzip", "get_frame_bytes (SQLite -> decompress -> float16 -> gzip)"),
    ("end_to_end_cold_patch_1x", "Full get_sky_patch_async cold miss (1 worker end-to-end)"),
)


def _read_self_rss_hwm_mb() -> tuple[float, float]:
    rss_kb = 0.0
    hwm_kb = 0.0
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss_kb = float(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm_kb = float(line.split()[1])
    except OSError:
        pass
    return rss_kb / 1024.0, hwm_kb / 1024.0


def _try_reset_kernel_hwm() -> bool:
    """Attempt to reset kernel VmHWM to current VmRSS via /proc/self/clear_refs."""
    try:
        Path("/proc/self/clear_refs").write_text("5\n", encoding="utf-8")
        return True
    except OSError:
        return False


def _measure_block(fn: Any, *, iterations: int = 1) -> dict[str, Any]:
    """Run ``fn`` in the current clean child process and capture exact RAM/CPU deltas."""
    gc.collect()
    rss_before, hwm_before = _read_self_rss_hwm_mb()
    hwm_reset_ok = _try_reset_kernel_hwm()
    if hwm_reset_ok:
        rss_before, hwm_before = _read_self_rss_hwm_mb()

    peak_sampled_rss = rss_before
    stop_evt = threading.Event()

    def _fast_rss_poller() -> None:
        nonlocal peak_sampled_rss
        while not stop_evt.wait(0.002):
            cur_rss, _ = _read_self_rss_hwm_mb()
            if cur_rss > peak_sampled_rss:
                peak_sampled_rss = cur_rss

    poller = threading.Thread(target=_fast_rss_poller, daemon=True)
    poller.start()

    tracemalloc.start()
    w0 = time.perf_counter()
    c0 = time.process_time()
    try:
        for i in range(iterations):
            fn(i)
    finally:
        wall_ms = (time.perf_counter() - w0) * 1000.0
        cpu_ms = (time.process_time() - c0) * 1000.0
        _, py_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        stop_evt.set()
        poller.join(timeout=1.0)

    rss_immediately_after, hwm_after = _read_self_rss_hwm_mb()
    gc.collect()
    rss_after_gc, _ = _read_self_rss_hwm_mb()

    observed_peak_rss = max(
        peak_sampled_rss,
        rss_immediately_after,
        hwm_after if hwm_reset_ok or hwm_after > hwm_before else peak_sampled_rss,
    )
    peak_delta_mb = max(0.0, observed_peak_rss - rss_before)
    retained_delta_mb = max(0.0, rss_after_gc - rss_before)

    return {
        "iterations": iterations,
        "baseline_rss_mb": round(rss_before, 2),
        "peak_rss_mb": round(observed_peak_rss, 2),
        "peak_rss_delta_mb": round(peak_delta_mb, 2),
        "retained_rss_delta_mb": round(retained_delta_mb, 2),
        "tracemalloc_peak_mb": round(py_peak_bytes / (1024.0 * 1024.0), 2),
        "wall_ms_total": round(wall_ms, 2),
        "wall_ms_per_iter": round(wall_ms / max(1, iterations), 2),
        "cpu_ms_total": round(cpu_ms, 2),
        "cpu_ms_per_iter": round(cpu_ms / max(1, iterations), 2),
        "hwm_reset_supported": hwm_reset_ok,
    }


def _run_child_case(
    case_id: str,
    replay_url: str,
    dataset_dir: Path,
    backend_dir: Path,
    concurrency: int,
    iterations: int,
) -> dict[str, Any]:
    """Execute one isolated profiling target inside a dedicated child process."""
    sys.path.insert(0, str(backend_dir))
    os.environ["ENABLE_ARCHIVAL_DATA"] = "true"
    os.environ["COLD_MISS_RATE_LIMIT_PER_IP_PER_MIN"] = "0"
    os.environ["LOG_LEVEL"] = "ERROR"

    install_loopback_upstream_redirect(replay_url)

    from app.main import create_app
    from app.services.backend_service import StarHuntersBackendService
    from app.services.skyview_fallback import fetch_skyview_fallback
    from app.services.spatial_cache import SpatialSqliteCache, compute_grid_key
    from app.services.spherex_coadd import build_target_wcs_header, coadd_spherex_epochs
    from app.services.spherex_fits import process_spherex_fits
    from app.services.spherex_ingest import (
        download_cutout,
        ingest_spherex_cutouts,
        query_observations_sia,
    )
    from app.services.synthetic_patch import (
        build_sky_patch_manifest_payload,
        generate_synthetic_epoch_frames,
    )
    from app.services.wise_fallback import fetch_wise_fallback

    patches = json.loads((dataset_dir / "sky_patches_catalog.json").read_text(encoding="utf-8"))
    spherex_patches = [p for p in patches if p.get("mission_profile") == "spherex_multi"] or patches
    p0 = spherex_patches[0]
    ra0, dec0 = float(p0["ra"]), float(p0["dec"])

    with tempfile.TemporaryDirectory(prefix="sh_prof_") as tmpdir:
        db_file = Path(tmpdir) / "prof.db"

        if case_id == "baseline_idle_service":
            cache = SpatialSqliteCache(db_path=str(db_file), max_memory_bytes=0)
            svc = StarHuntersBackendService(cache=cache, enable_archival_data=True)
            _app = create_app(svc)
            res = _measure_block(lambda _i: None, iterations=1)
            cache.close()
            return res

        if case_id == "irsa_sia_and_18_mef_ingest":
            return _measure_block(
                lambda i: ingest_spherex_cutouts(
                    ra=float(spherex_patches[i % len(spherex_patches)]["ra"]),
                    dec=float(spherex_patches[i % len(spherex_patches)]["dec"]),
                    fov_arcmin=5.0,
                    allow_synthetic_fallback=False,
                ),
                iterations=iterations,
            )

        if case_id == "fits_mef_clean_18x_inmem":
            obs = query_observations_sia(ra=ra0, dec=dec0, fov_arcmin=5.0)[:18]
            raw_blobs = [
                (o.bandpass, o.uri, download_cutout(o.uri, ra=ra0, dec=dec0, fov_arcmin=5.0))
                for o in obs
            ]
            return _measure_block(
                lambda _i: [
                    process_spherex_fits(blob, bandpass=bp, uri=u, source_name="irsa")
                    for bp, u, blob in raw_blobs
                ],
                iterations=iterations,
            )

        if case_id == "spherex_wcs_coadd_3pass":
            cutouts = ingest_spherex_cutouts(
                ra=ra0, dec=dec0, fov_arcmin=5.0, allow_synthetic_fallback=False
            )
            return _measure_block(
                lambda _i: coadd_spherex_epochs(cutouts, ra0, dec0, 5.0 / 60.0),
                iterations=iterations,
            )

        if case_id == "wise_fallback_reproject":
            hdr = build_target_wcs_header(ra0, dec0, 5.0 / 60.0)
            return _measure_block(
                lambda _i: fetch_wise_fallback(
                    ra=ra0, dec=dec0, fov_arcmin=5.0, target_wcs_header=hdr
                ),
                iterations=iterations,
            )

        if case_id == "skyview_fallback_reproject":
            hdr = build_target_wcs_header(ra0, dec0, 5.0 / 60.0)
            return _measure_block(
                lambda _i: fetch_skyview_fallback(
                    ra=ra0, dec=dec0, fov_arcmin=5.0, target_wcs_header=hdr
                ),
                iterations=iterations,
            )

        if case_id == "spectrum_102ch_forced":
            cache = SpatialSqliteCache(db_path=str(db_file), max_memory_bytes=0)
            svc = StarHuntersBackendService(cache=cache, enable_archival_data=True)
            try:
                return _measure_block(
                    lambda i: svc.get_forced_spectrum(
                        ra=float(spherex_patches[i % len(spherex_patches)]["ra"]),
                        dec=float(spherex_patches[i % len(spherex_patches)]["dec"]),
                        label="prof",
                    ),
                    iterations=iterations,
                )
            finally:
                cache.close()

        if case_id == "catalog_pipeline_gaia_simbad":
            cache = SpatialSqliteCache(db_path=str(db_file), max_memory_bytes=0)
            svc = StarHuntersBackendService(cache=cache, enable_archival_data=True)
            base_m = build_sky_patch_manifest_payload(ra=ra0, dec=dec0, fov_arcmin=5.0)
            wcs_d = base_m["wcs"]
            ep_d = base_m["epochs"]

            async def _run_cat(idx: int) -> None:
                pt = spherex_patches[idx % len(spherex_patches)]
                await svc.catalog_pipeline.resolve_patch_objects(
                    float(pt["ra"]),
                    float(pt["dec"]),
                    5.0,
                    wcs_d,
                    ep_d,
                    allow_live=True,
                )

            try:
                return _measure_block(lambda i: asyncio.run(_run_cat(i)), iterations=iterations)
            finally:
                cache.close()

        if case_id == "synthetic_fallback_frames":
            base_m = build_sky_patch_manifest_payload(ra=ra0, dec=dec0, fov_arcmin=5.0)
            return _measure_block(
                lambda _i: generate_synthetic_epoch_frames(slug=None, manifest=base_m),
                iterations=iterations,
            )

        if case_id == "sqlite_put_sky_patch":
            # Use max_memory_bytes=0 so retained RSS isn't conflated with _MemoryLruCache storage
            cache = SpatialSqliteCache(db_path=str(db_file), max_memory_bytes=0)
            base_m = build_sky_patch_manifest_payload(ra=ra0, dec=dec0, fov_arcmin=5.0)
            frames = generate_synthetic_epoch_frames(slug=None, manifest=base_m)
            try:

                def _put_one(idx: int) -> None:
                    pt = spherex_patches[idx % len(spherex_patches)]
                    gk, rq, dq = compute_grid_key(float(pt["ra"]), float(pt["dec"]), 5.0)
                    cache.put_sky_patch(gk, rq, dq, 5.0, base_m, frames)

                return _measure_block(_put_one, iterations=iterations)
            finally:
                cache.close()

        if case_id == "sqlite_get_frame_f16_gzip":
            cache = SpatialSqliteCache(db_path=str(db_file), max_memory_bytes=0)
            svc = StarHuntersBackendService(cache=cache, enable_archival_data=False)
            base_m = build_sky_patch_manifest_payload(ra=ra0, dec=dec0, fov_arcmin=5.0)
            frames = generate_synthetic_epoch_frames(slug=None, manifest=base_m)
            gk, rq, dq = compute_grid_key(ra0, dec0, 5.0)
            cache.put_sky_patch(gk, rq, dq, 5.0, base_m, frames)
            fname = next(k for k in frames if not k.endswith("_flags.bin"))
            try:
                return _measure_block(
                    lambda _i: svc.get_frame_bytes(
                        grid_key=gk, filename=fname, precision="float16", accept_gzip=True
                    ),
                    iterations=max(iterations, 5),
                )
            finally:
                cache.close()

        if case_id == "end_to_end_cold_patch_1x":
            os.environ["ARCHIVAL_MAX_CONCURRENT_COADDS"] = "1"
            cache = SpatialSqliteCache(db_path=str(db_file), max_memory_bytes=0)
            svc = StarHuntersBackendService(cache=cache, enable_archival_data=True)

            async def _e2e_one(idx: int) -> None:
                pt = spherex_patches[idx % len(spherex_patches)]
                await svc.get_sky_patch_async(
                    ra=float(pt["ra"]), dec=float(pt["dec"]), fov=5.0, live_catalogs=True
                )

            try:
                return _measure_block(lambda i: asyncio.run(_e2e_one(i)), iterations=iterations)
            finally:
                cache.close()

        if case_id == "concurrent_coadd_scaling":
            k = max(1, int(concurrency))

            def _run_k_parallel(_idx: int) -> None:
                def _job(j: int) -> Any:
                    pt = spherex_patches[j % len(spherex_patches)]
                    r, d = float(pt["ra"]), float(pt["dec"])
                    cuts = ingest_spherex_cutouts(
                        ra=r, dec=d, fov_arcmin=5.0, allow_synthetic_fallback=False
                    )
                    return coadd_spherex_epochs(cuts, r, d, 5.0 / 60.0)

                with concurrent.futures.ThreadPoolExecutor(max_workers=k) as pool:
                    futs = [pool.submit(_job, j) for j in range(k)]
                    for f in futs:
                        f.result()

            res = _measure_block(_run_k_parallel, iterations=1)
            res["concurrent_workers"] = k
            res["marginal_peak_rss_per_worker_mb"] = round(res["peak_rss_delta_mb"] / k, 2)
            return res

    raise ValueError(f"Unknown case_id: {case_id}")


def build_profile_markdown(payload: dict[str, Any]) -> str:
    """Render isolated per-function and concurrent co-add scaling results as Markdown."""
    cfg = payload["config"]
    funcs = payload["isolated_functions"]
    scaling = payload["concurrent_coadd_scaling"]

    fn_hdr = (
        "| Stage / Function | Description | Baseline RSS (MB) | Peak RSS Delta (MB) "
        "| Retained RSS Delta (MB) | Python Heap Peak (MB) | CPU / Call (ms) | Wall / Call (ms) |"
    )
    sc_hdr = (
        "| Concurrent Co-add Workers (`k`) | Baseline RSS (MB) | Peak Process RSS (MB) "
        "| Total Peak RSS Delta (MB) | Marginal Peak RSS / Worker (MB) "
        "| Batch CPU Time (ms) | Batch Wall Time (ms) |"
    )
    lines = [
        "# Isolated Per-Function & Concurrent Co-add Resource Profile",
        "",
        (
            f"- **Generated:** `{payload.get('generated_at_utc', 'unknown')}` "
            f"(commit `{payload.get('git_commit', 'unknown')}`)"
        ),
        f"- **Host Cores:** `{cfg['host_vcpus']}` (`max_coadds = {cfg['default_coadd_workers']}`)",
        f"- **Dataset:** `{cfg['dataset_dir']}` (`iterations = {cfg['iterations']}` per stage)",
        "- **Methodology:** Each row runs inside a **fresh isolated Python subprocess** against",
        "  the airgapped loopback HTTP/1.1 replay server (zero Caltech traffic, zero",
        "  `_MemoryLruCache` retention bias, kernel `VmHWM` reset + 2ms `/proc/self/status`",
        "  polling + `tracemalloc`).",
        "",
        "## 1. Per-Function Physical RAM (`VmHWM` / `VmRSS`), Python Heap, CPU & Wall Time",
        "",
        fn_hdr,
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in funcs:
        m = row["metrics"]
        lines.append(
            f"| `{row['case_id']}` | {row['description']} | {m['baseline_rss_mb']} | "
            f"**+{m['peak_rss_delta_mb']}** | +{m['retained_rss_delta_mb']} | "
            f"{m['tracemalloc_peak_mb']} | **{m['cpu_ms_per_iter']}** | {m['wall_ms_per_iter']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Concurrent Co-add Worker RAM Scaling (`1..N` Simultaneous Workers)",
            "",
            sc_hdr,
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for s in scaling:
        mw = s["marginal_peak_rss_per_worker_mb"]
        lines.append(
            f"| **{s['concurrent_workers']}** | {s['baseline_rss_mb']} | **{s['peak_rss_mb']}** | "
            f"**+{s['peak_rss_delta_mb']}** | **+{mw} MB/worker** | "
            f"{s['cpu_ms_total']} | {s['wall_ms_total']} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_resource_profile(
    *,
    dataset_dir: Path,
    backend_dir: Path,
    iterations: int = 3,
    max_workers_sweep: int | None = None,
) -> dict[str, Any]:
    """Orchestrate isolated subprocess measurements across all stages and worker counts."""
    ensure_runtime_dirs()
    if not (dataset_dir / "sky_patches_catalog.json").exists():
        raise FileNotFoundError(
            f"Dataset missing in {dataset_dir}. Run generate_stress_dataset.py first."
        )

    host_cpus = os.cpu_count() or 4
    default_coadds = compute_dynamic_coadd_workers(host_cpus)
    top_k = max_workers_sweep or max(4, default_coadds)
    worker_counts = sorted({1, 2, min(4, top_k), default_coadds, top_k})

    replay_port = pick_free_port(18095)
    replay_log = RESULTS_DIR / "replay_profile_server.log"

    def _spawn_probe(case_id: str, conc: int = 1, iters: int = iterations) -> dict[str, Any]:
        out = subprocess.check_output(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--child-case",
                case_id,
                "--replay-url",
                f"http://127.0.0.1:{replay_port}",
                "--dataset-dir",
                str(dataset_dir),
                "--backend-dir",
                str(backend_dir),
                "--concurrency",
                str(conc),
                "--iterations",
                str(iters),
            ],
            text=True,
        )
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        return dict(json.loads(lines[-1]))

    with ReplayServerProcess(
        port=replay_port,
        dataset_dir=dataset_dir,
        backend_dir=backend_dir,
        log_path=replay_log,
        latency_ms=0.0,
    ):
        isolated_results: list[dict[str, Any]] = []
        for cid, desc in ISOLATED_CASES:
            iters = 1 if cid == "baseline_idle_service" else iterations
            print(f"[profile] Measuring {cid} (iters={iters})...", flush=True)
            metrics = _spawn_probe(cid, conc=1, iters=iters)
            isolated_results.append({"case_id": cid, "description": desc, "metrics": metrics})

        scaling_results: list[dict[str, Any]] = []
        for k in worker_counts:
            print(f"[profile] Measuring concurrent co-add scaling (workers={k})...", flush=True)
            s_metrics = _spawn_probe("concurrent_coadd_scaling", conc=k, iters=1)
            scaling_results.append(s_metrics)

    stamp = utc_timestamp_slug()
    payload = {
        "generated_at_utc": utc_iso_now(),
        "git_commit": get_git_commit_short(),
        "config": {
            "host_vcpus": host_cpus,
            "default_coadd_workers": default_coadds,
            "iterations": iterations,
            "dataset_dir": str(dataset_dir),
        },
        "isolated_functions": isolated_results,
        "concurrent_coadd_scaling": scaling_results,
    }
    PROFILE_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    PROFILE_MD_PATH.write_text(build_profile_markdown(payload), encoding="utf-8")
    archive_dir = archive_dated_results([PROFILE_JSON_PATH, PROFILE_MD_PATH], stamp=stamp)
    print(
        f"[profile] Saved {PROFILE_JSON_PATH} and {PROFILE_MD_PATH} (archived to {archive_dir})",
        flush=True,
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated per-function RAM & CPU profiler")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--backend-dir", type=Path, default=None)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--max-workers", type=int, default=0)
    # Internal child-process flags
    parser.add_argument("--child-case", type=str, default="")
    parser.add_argument("--replay-url", type=str, default="")
    parser.add_argument("--concurrency", type=int, default=1)
    args = parser.parse_args()

    backend_dir = resolve_backend_dir(args.backend_dir)
    if args.child_case:
        res = _run_child_case(
            case_id=args.child_case,
            replay_url=args.replay_url,
            dataset_dir=args.dataset_dir,
            backend_dir=backend_dir,
            concurrency=args.concurrency,
            iterations=max(1, args.iterations),
        )
        print(json.dumps(res), flush=True)
        return 0

    run_resource_profile(
        dataset_dir=args.dataset_dir,
        backend_dir=backend_dir,
        iterations=max(1, args.iterations),
        max_workers_sweep=args.max_workers if args.max_workers > 0 else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
