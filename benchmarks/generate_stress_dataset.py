#!/usr/bin/env python3
"""Realistic astrophysical stress-test dataset & raw archive template generator.

Generates the synthetic benchmark dataset under ``benchmarks/data/stress_dataset/``
(configurable via ``--out-dir``):
1. ``sky_patches_catalog.json``: Unique 0.05-deg quantized sky coordinates sized to
   125% of ``--sqlite-max-mb`` (or ``--target-size-mb`` / ``--num-patches``),
   stratified across Showcase, World Capital Zeniths, Dense Galactic Plane,
   Ecliptic Solar System/MOST, and High-Latitude Extragalactic/High-PM regimes,
   with realistic mission coverage profiles (~80% multi-pass SPHEREx, ~15%
   single-pass SPHEREx + WISE fallback, ~5% NASA SkyView fallback).
2. ``cutout_templates.npz``:
   - 32 multi-epoch 6-detector ``(3, 6, H, W)`` SPHEREx MEF array templates
     (default ``80x80`` px at SPHEREx's native ``6.15"/px`` scale) with separate
     ``raw_images`` (``clean + zodi``), ``zodi_planes``, ``variances``, and 32-bit
     SPHEREx ``flags_masks`` so ``process_spherex_fits`` runs real ``IMAGE - ZODI``
     subtraction and 32-bit flag hygiene mapping.
   - 8 WISE W1/W2 intensity + uncertainty ``96x96`` templates.
   - 4 NASA SkyView DSS2 Red/IR ``128x128`` plate templates.
3. ``action_library.json``: Parameterized actions across backend endpoints and
   12 weighted user-flow archetypes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
from lib.paths import DATA_DIR, ensure_runtime_dirs, resolve_backend_dir

DEFAULT_OUT_DIR = DATA_DIR / "stress_dataset"
DEFAULT_MB_PER_PATCH = 2.66
DEFAULT_CUTOUT_PX = 80

SEARCH_TERMS = [
    "mars",
    "saturn",
    "jupiter",
    "uranus",
    "neptune",
    "ceres",
    "vesta",
    "pallas",
    "juno",
    "3i/atlas",
    "atlas",
    "barnard",
    "luhman",
    "wise",
    "proxima",
    "vega",
    "sirius",
    "betelgeuse",
    "rigel",
    "altair",
    "deneb",
    "polaris",
    "trappist",
    "andromeda",
    "orion",
    "trapezium",
    "crab",
    "m31",
    "m42",
    "m87",
    "omega",
    "centauri",
    "sagittarius",
    "cygnus",
    "pleiades",
    "whirlpool",
    "sombrero",
    "ring",
    "eagle",
    "helix",
    "rosette",
    "lagoon",
    "tarantula",
    "carina",
    "hydrae",
    "pegasi",
    "aquarii",
    "draconis",
    "scorpii",
    "tauri",
]

MOST_BODIES = ["Ceres", "Pallas", "Vesta", "Juno", "Mars", "Jupiter", "Saturn", "C/2025 N1"]


def _galactic_to_icrs_approx(l_deg: float, b_deg: float) -> tuple[float, float]:
    """Convert Galactic (l, b) to approximate ICRS (ra, dec) in degrees."""
    l_r = math.radians(l_deg)
    b_r = math.radians(b_deg)
    ra_ngp = math.radians(192.85948)
    dec_ngp = math.radians(27.12825)
    l_ncp = math.radians(122.93192)
    sin_dec = math.sin(b_r) * math.sin(dec_ngp) + math.cos(b_r) * math.cos(dec_ngp) * math.cos(
        l_ncp - l_r
    )
    dec = math.degrees(math.asin(max(-1.0, min(1.0, sin_dec))))
    y = math.cos(b_r) * math.sin(l_ncp - l_r)
    x = math.sin(b_r) * math.cos(dec_ngp) - math.cos(b_r) * math.sin(dec_ngp) * math.cos(
        l_ncp - l_r
    )
    ra = (math.degrees(math.atan2(y, x)) + math.degrees(ra_ngp)) % 360.0
    return ra, dec


def _ecliptic_to_icrs_approx(lam_deg: float, beta_deg: float) -> tuple[float, float]:
    """Convert Ecliptic (lambda, beta) to ICRS (ra, dec) using J2000 obliquity."""
    eps = math.radians(23.4392911)
    lam = math.radians(lam_deg)
    beta = math.radians(beta_deg)
    sin_dec = math.sin(beta) * math.cos(eps) + math.cos(beta) * math.sin(eps) * math.sin(lam)
    dec = math.degrees(math.asin(max(-1.0, min(1.0, sin_dec))))
    y = math.sin(lam) * math.cos(eps) - math.tan(beta) * math.sin(eps)
    x = math.cos(lam)
    ra = math.degrees(math.atan2(y, x)) % 360.0
    return ra, dec


def _load_all_capitals(cities_csv: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with cities_csv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                lat = float(row["Latitude"])
                lon = float(row["Longitude"])
            except (KeyError, TypeError, ValueError):
                continue
            rows.append(
                {
                    "country": row["Country"].strip(),
                    "city": row["Capital City"].strip(),
                    "lat": lat,
                    "lon": lon,
                }
            )
    return rows


def generate_cutout_templates(
    out_path: Path,
    num_templates: int = 32,
    cutout_px: int = DEFAULT_CUTOUT_PX,
    seed: int = 2026,
) -> None:
    """Build multi-epoch SPHEREx MEF, WISE W1/W2, and SkyView DSS2 array templates."""
    rng = np.random.default_rng(seed)
    h = max(32, int(cutout_px))
    w = h
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = np.float32((w - 1) / 2.0)
    cy = np.float32((h - 1) / 2.0)

    num_epochs = 3
    raw_images = np.zeros((num_templates, num_epochs, 6, h, w), dtype=np.float32)
    zodi_planes = np.zeros((num_templates, num_epochs, 6, h, w), dtype=np.float32)
    variances = np.zeros((num_templates, num_epochs, 6, h, w), dtype=np.float32)
    flags_masks = np.zeros((num_templates, num_epochs, 6, h, w), dtype=np.uint32)
    det_offsets = np.arange(6, dtype=np.float32) - np.float32(2.5)

    # Central target PSF ensures forced aperture photometry at (CRVAL1, CRVAL2) always has SNR
    center_r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    center_psf = (1.0 + center_r2 / np.float32(2.8)) ** np.float32(-2.5)

    for tid in range(num_templates):
        regime = tid % 4  # 0=galactic dense, 1=ecliptic zodi, 2=extragalactic dipole, 3=showcase
        n_stars = 32 if regime == 0 else (16 if regime == 1 else (12 if regime == 2 else 20))

        sx_arr = rng.uniform(6.0, w - 7.0, size=n_stars).astype(np.float32)
        sy_arr = rng.uniform(6.0, h - 7.0, size=n_stars).astype(np.float32)
        peak_arr = rng.lognormal(mean=1.4, sigma=0.75, size=n_stars).astype(np.float32)
        alpha_arr = rng.uniform(1.6, 2.5, size=n_stars).astype(np.float32)
        cslope_arr = rng.uniform(-0.18, 0.28, size=n_stars).astype(np.float32)

        r2_stars = (xx[None, :, :] - sx_arr[:, None, None]) ** 2 + (
            yy[None, :, :] - sy_arr[:, None, None]
        ) ** 2
        moffat_profiles = (1.0 + r2_stars / (alpha_arr[:, None, None] ** 2)) ** np.float32(-2.5)
        fluxes_by_det = peak_arr[:, None] * np.maximum(
            0.25, 1.0 + cslope_arr[:, None] * det_offsets[None, :]
        )
        star_cubes = np.tensordot(
            fluxes_by_det.astype(np.float32), moffat_profiles, axes=([0], [0])
        )

        mover_x0 = float(rng.uniform(w * 0.28, w * 0.65))
        mover_y0 = float(rng.uniform(h * 0.28, h * 0.65))
        dx = float(rng.choice([-1.0, 1.0]) * rng.uniform(2.5, 5.5))
        dy = float(rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 4.5))
        mover_flux = float(rng.uniform(7.0, 18.0))
        target_flux = float(rng.uniform(9.0, 22.0))

        for ep in range(num_epochs):
            mx = mover_x0 + dx * ep
            my = mover_y0 + dy * ep
            mr2 = (xx - mx) ** 2 + (yy - my) ** 2
            mover_psf = (1.0 + mr2 / np.float32(3.2)) ** np.float32(-2.5)
            zodi_tilt = (
                np.float32(0.18 + 0.09 * ep)
                + np.float32(0.0012) * (xx - cx)
                + np.float32(0.0016) * (yy - cy)
            )
            for det in range(6):
                zodi = (
                    zodi_tilt * np.float32(0.8 + 0.35 * det + (0.5 if regime == 1 else 0.0))
                ).astype(np.float32)
                clean = rng.normal(0.03 + 0.01 * det, 0.015 + 0.003 * det, size=(h, w)).astype(
                    np.float32
                )
                clean += star_cubes[det]
                sed_factor = 0.6 + 0.22 * det if regime == 2 else (1.3 - 0.1 * det)
                clean += (np.float32(mover_flux * sed_factor) * mover_psf).astype(np.float32)
                clean += (np.float32(target_flux * (1.0 + 0.08 * det)) * center_psf).astype(
                    np.float32
                )

                raw_img = (clean + zodi).astype(np.float32)
                var = (0.003 + 0.0006 * det + 0.004 * np.clip(clean, 0.0, 60.0)).astype(np.float32)
                flg = np.zeros((h, w), dtype=np.uint32)

                # Inject realistic SPHEREx 32-bit flag bits outside the central 10px aperture
                n_cr = int(rng.integers(3, 8))
                for _ in range(n_cr):
                    cx_i = int(rng.integers(2, w - 2))
                    cy_i = int(rng.integers(2, h - 2))
                    if (cx_i - cx) ** 2 + (cy_i - cy) ** 2 > 110.0:
                        flg[cy_i, cx_i] |= np.uint32(1 << 9)  # TRANSIENT / cosmic ray
                if regime == 0:
                    outside_ap = center_r2 > 110.0
                    flg[(clean > 32.0) & outside_ap] |= np.uint32(1 << 1)  # OVERFLOW

                raw_images[tid, ep, det] = raw_img
                zodi_planes[tid, ep, det] = zodi
                variances[tid, ep, det] = var
                flags_masks[tid, ep, det] = flg

    # WISE W1/W2 96x96 templates (8 templates x 2 bands x [intensity, uncertainty])
    wh = 96
    wyy, wxx = np.mgrid[0:wh, 0:wh].astype(np.float32)
    wise_intensity = np.zeros((8, 2, wh, wh), dtype=np.float32)
    wise_uncertainty = np.zeros((8, 2, wh, wh), dtype=np.float32)
    for wt in range(8):
        stars_w = np.zeros((wh, wh), dtype=np.float32)
        for _ in range(22):
            sx = float(rng.uniform(8.0, wh - 9.0))
            sy = float(rng.uniform(8.0, wh - 9.0))
            pk = float(rng.uniform(40.0, 260.0))
            stars_w += pk * np.exp(-((wxx - sx) ** 2 + (wyy - sy) ** 2) / np.float32(5.5))
        for b_idx in range(2):
            scale = np.float32(1.0 if b_idx == 0 else 0.78)
            pedestal = np.float32(18.0 + 4.0 * b_idx)
            img_dn = (
                pedestal + stars_w * scale + rng.normal(0.0, 1.4, size=(wh, wh)).astype(np.float32)
            )
            unc_dn = np.sqrt(np.maximum(img_dn, 1.5)).astype(np.float32)
            wise_intensity[wt, b_idx] = np.maximum(img_dn, 0.5)
            wise_uncertainty[wt, b_idx] = np.maximum(unc_dn, 0.2)

    # SkyView DSS2 Red/IR 128x128 photographic plate templates
    sh = 128
    syy, sxx = np.mgrid[0:sh, 0:sh].astype(np.float32)
    skyview_plates = np.zeros((4, 2, sh, sh), dtype=np.float32)
    for st in range(4):
        plate = np.full((sh, sh), 1250.0, dtype=np.float32)
        for _ in range(28):
            sx = float(rng.uniform(10.0, sh - 11.0))
            sy = float(rng.uniform(10.0, sh - 11.0))
            pk = float(rng.uniform(350.0, 3200.0))
            plate += pk * np.exp(-((sxx - sx) ** 2 + (syy - sy) ** 2) / np.float32(6.5))
        skyview_plates[st, 0] = plate + rng.normal(0.0, 22.0, size=(sh, sh)).astype(np.float32)
        skyview_plates[st, 1] = plate * np.float32(0.92) + rng.normal(
            0.0, 25.0, size=(sh, sh)
        ).astype(np.float32)

    np.savez_compressed(
        out_path,
        cutout_px=np.int32(h),
        raw_images=raw_images,
        zodi_planes=zodi_planes,
        variances=variances,
        flags_masks=flags_masks,
        wise_intensity=wise_intensity,
        wise_uncertainty=wise_uncertainty,
        skyview_plates=skyview_plates,
    )


def _pick_mission_profile(patch_idx: int, regime: str) -> str:
    """Assign realistic archival coverage (~80% multi-SPHEREx, ~15% WISE fallback, ~5% SkyView)."""
    if regime == "showcase":
        return "spherex_multi"
    slot = patch_idx % 20
    if slot == 19:
        return "skyview_only"
    if slot in (6, 13, 18):
        return "spherex_single_wise"
    return "spherex_multi"


def generate_sky_catalog(
    backend_dir: Path,
    num_patches: int = 2000,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Build ``num_patches`` unique 0.05-deg quantized sky patches across 5 regimes."""
    sys.path.insert(0, str(backend_dir))
    from app.models.contracts import SHOWCASE_TARGETS
    from app.services.spatial_cache import compute_grid_key
    from app.services.zenith_bridge import compute_zenith_icrs

    cities_csv = backend_dir / "app" / "models" / "world_capital_cities.csv"
    rng = random.Random(seed)
    seen_keys: set[str] = set()
    patches: list[dict[str, Any]] = []

    def _add_patch(
        ra: float,
        dec: float,
        regime: str,
        *,
        label: str = "",
        city_meta: dict[str, Any] | None = None,
    ) -> bool:
        ra_n = float(ra) % 360.0
        dec_n = max(-89.5, min(89.5, float(dec)))
        gk, ra_q, dec_q = compute_grid_key(ra_n, dec_n, 5.0)
        if gk in seen_keys:
            return False
        seen_keys.add(gk)

        idx = len(patches)
        tid = idx % 32
        mission_profile = _pick_mission_profile(idx, regime)
        n_gaia = rng.randint(55, 130) if regime == "galactic_plane" else rng.randint(14, 48)
        n_simbad = rng.randint(8, 24) if regime == "galactic_plane" else rng.randint(3, 12)
        gaia_rows = [
            {
                "source_id": f"{10_000_000_000 + idx * 200 + j}",
                "ra": round((ra_q + rng.uniform(-0.038, 0.038)) % 360.0, 5),
                "dec": round(max(-89.9, min(89.9, dec_q + rng.uniform(-0.038, 0.038))), 5),
                "phot_g_mean_mag": round(rng.uniform(11.5, 17.9), 2),
                "pmra": round(rng.uniform(-35.0, 45.0), 2),
                "pmdec": round(rng.uniform(-35.0, 45.0), 2),
                "parallax": round(rng.uniform(0.4, 25.0), 2),
            }
            for j in range(n_gaia)
        ]
        simbad_rows = [
            {
                "main_id": f"2MASS J{idx:04d}{k:02d}",
                "otype": rng.choice(["Star", "PM*", "BD*", "G", "Y*O", "Mi*"]),
                "ra": round((ra_q + rng.uniform(-0.035, 0.035)) % 360.0, 5),
                "dec": round(max(-89.9, min(89.9, dec_q + rng.uniform(-0.035, 0.035))), 5),
                "pmra": round(rng.uniform(-20.0, 20.0), 2),
                "pmdec": round(rng.uniform(-20.0, 20.0), 2),
            }
            for k in range(n_simbad)
        ]

        entry: dict[str, Any] = {
            "idx": idx,
            "grid_key": gk,
            "ra": ra_q,
            "dec": dec_q,
            "regime": regime,
            "mission_profile": mission_profile,
            "label": label or f"{regime}_{idx}",
            "template_id": tid,
            "flux_scale": round(rng.uniform(0.75, 1.45), 3),
            "gaia_count": len(gaia_rows),
            "simbad_count": len(simbad_rows),
            "gaia_rows": gaia_rows,
            "simbad_rows": simbad_rows,
        }
        if city_meta is not None:
            entry["city"] = city_meta
        patches.append(entry)
        return True

    for slug, meta in SHOWCASE_TARGETS.items():
        _add_patch(float(meta["ra"]), float(meta["dec"]), "showcase", label=slug)
    extra_hot = [
        ("andromeda_core", 10.6847, 41.2687),
        ("orion_trapezium", 83.8221, -5.3911),
        ("m87_core", 187.7059, 12.3911),
        ("omega_centauri", 201.6970, -47.4795),
        ("galactic_center", 266.4168, -29.0078),
        ("vega_field", 279.2347, 38.7837),
        ("cygnus_x", 310.3580, 45.2800),
        ("pegasus_deep", 344.4127, 20.7688),
    ]
    for slug, ra, dec in extra_hot:
        _add_patch(ra, dec, "showcase", label=slug)

    for cap in _load_all_capitals(cities_csv):
        if len(patches) >= num_patches:
            break
        z = compute_zenith_icrs(lat=cap["lat"], lon=cap["lon"], iso_time="2026-11-21T12:00:00Z")
        _add_patch(
            float(z["zenith_icrs"]["ra"]),
            float(z["zenith_icrs"]["dec"]),
            "capital_zenith",
            label=cap["city"],
            city_meta=cap,
        )

    regimes = ["galactic_plane", "ecliptic_solar", "extragalactic_high_pm"]
    attempts = 0
    while len(patches) < num_patches and attempts < num_patches * 50:
        attempts += 1
        regime = regimes[len(patches) % 3]
        if regime == "galactic_plane":
            ra, dec = _galactic_to_icrs_approx(rng.uniform(0.0, 360.0), rng.uniform(-14.0, 14.0))
        elif regime == "ecliptic_solar":
            ra, dec = _ecliptic_to_icrs_approx(rng.uniform(0.0, 360.0), rng.uniform(-11.0, 11.0))
        else:
            ra = rng.uniform(0.0, 360.0)
            dec = rng.choice([-1.0, 1.0]) * rng.uniform(25.0, 82.0)
        _add_patch(ra, dec, regime)

    return patches[:num_patches]


def generate_action_library(patches: list[dict[str, Any]]) -> dict[str, Any]:
    """Curate parameterized actions across 12 weighted user-flow archetypes."""
    actions: list[dict[str, Any]] = []

    def _add(aid: str, kind: str, endpoint: str, params: dict[str, Any]) -> None:
        actions.append({"id": aid, "kind": kind, "endpoint": endpoint, "params": params})

    for idx, term in enumerate(SEARCH_TERMS):
        for lim in (5, 12, 30):
            _add(
                f"search_{idx}_{lim}",
                "http",
                "/api/v1/catalogs/search",
                {"q": term, "limit": lim},
            )

    city_patches = [p for p in patches if "city" in p]
    for idx, cp in enumerate(city_patches[:140]):
        c = cp["city"]
        _add(
            f"e2s_city_{idx}",
            "http",
            "/api/v1/earth-to-sky",
            {"lat": c["lat"], "lon": c["lon"], "iso_time": "2026-11-21T12:00:00Z"},
        )
    for idx in range(20):
        _add(
            f"e2s_fallback_{idx}",
            "http",
            "/api/v1/earth-to-sky",
            {"iso_time": f"2026-11-21T{(idx % 24):02d}:00:00Z"},
        )

    for idx in range(90):
        _add(
            f"infov_{idx}",
            "http",
            "/api/v1/solar-system/in-fov",
            {
                "ra": round((idx * 17.3) % 360.0, 3),
                "dec": round(-65.0 + (idx % 14) * 10.0, 3),
                "fov": (5.0, 15.0, 35.0, 60.0)[idx % 4],
            },
        )

    showcase = [p for p in patches if p["regime"] == "showcase"]
    for idx, sp in enumerate(showcase[:20]):
        _add(
            f"obj_epochs_{idx}",
            "http",
            "/api/v1/catalogs/object-epochs",
            {
                "object_id": f"showcase:{sp['label']}",
                "label": sp["label"],
                "target_slug": sp["label"],
                "ra": sp["ra"],
                "dec": sp["dec"],
            },
        )
    for idx in range(40):
        _add(
            f"most_{idx}",
            "http",
            "/api/v1/solar-system/most",
            {"obj_name": MOST_BODIES[idx % len(MOST_BODIES)]},
        )

    for idx in range(60):
        _add(
            f"frame_variant_{idx}",
            "frame_mode",
            "/api/v1/frames",
            {
                "pass_index": (idx % 2) + 1,
                "precision": "float32" if idx % 5 == 0 else "float16",
                "accept_gzip": idx % 7 != 0,
                "fetch_flags": idx % 2 == 0,
            },
        )

    # Calibrated action budgets (~24-42 HTTP requests per user journey) keep 5x5 runs fast
    # (~3-5 min total) while preserving full endpoint mix and statistical stability.
    archetype_specs = [
        ("zenith_to_blinker", 22, 22, 34, "common"),
        ("search_blinker_spectra", 18, 24, 38, "common"),
        ("showcase_comparator", 15, 22, 36, "common"),
        ("capital_city_hopper", 12, 22, 34, "common"),
        ("solar_system_most_tracker", 8, 24, 36, "common"),
        ("deep_cold_sky_sweep", 8, 26, 40, "medium"),
        ("spectroscopy_lab_intensive", 5, 26, 40, "medium"),
        ("legacy_float32_identity", 4, 22, 34, "stress"),
        ("thundering_herd_coalescer", 3, 24, 38, "stress"),
        ("rapid_globe_frustum_thrasher", 2, 30, 44, "stress"),
        ("blinker_pixel_torture", 2, 28, 42, "stress"),
        ("polar_boundary_edge", 1, 22, 34, "edge"),
    ]
    archetypes = [
        {
            "name": name,
            "weight": weight,
            "min_actions": min_act,
            "max_actions": max_act,
            "tier": tier,
        }
        for name, weight, min_act, max_act, tier in archetype_specs
    ]

    return {
        "total_unique_actions": len(actions),
        "archetypes": archetypes,
        "actions": actions,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--backend-dir",
        type=Path,
        default=None,
        help="Backend directory under test (defaults to STAR_HUNTERS_BACKEND_DIR or repo backend/)",
    )
    parser.add_argument(
        "--sqlite-max-mb",
        type=int,
        default=512,
        help=(
            "Target SQLite DB cap (MB); auto-sizes to 125%% of this unless "
            "--target-size-mb or --num-patches is set (default: 512)"
        ),
    )
    parser.add_argument(
        "--target-size-mb",
        type=float,
        default=0.0,
        help="Explicit target logical SQLite dataset size in MB (0 = 125%% of --sqlite-max-mb)",
    )
    parser.add_argument(
        "--num-patches",
        type=int,
        default=0,
        help="Explicit unique sky patch count (overrides --target-size-mb and --sqlite-max-mb)",
    )
    parser.add_argument(
        "--mb-per-patch",
        type=float,
        default=DEFAULT_MB_PER_PATCH,
        help="Measured SQLite MB per float32-backed sky patch (default: 2.66)",
    )
    parser.add_argument(
        "--cutout-px",
        type=int,
        default=DEFAULT_CUTOUT_PX,
        help='SPHEREx MEF cutout pixel dimension H=W (default: 80, native 5-arcmin @ 6.15"/px)',
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    ensure_runtime_dirs()
    backend_dir = resolve_backend_dir(args.backend_dir)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    mb_per_patch = max(0.1, float(args.mb_per_patch))
    if args.num_patches > 0:
        num_patches = int(args.num_patches)
        sizing_desc = f"explicit --num-patches {num_patches}"
    elif args.target_size_mb > 0.0:
        num_patches = max(10, int(round(float(args.target_size_mb) / mb_per_patch)))
        sizing_desc = f"target-size {args.target_size_mb:.1f} MB (~{mb_per_patch:.3f} MB/patch)"
    else:
        target_mb = float(args.sqlite_max_mb) * 1.25
        num_patches = max(80, int(round(target_mb / mb_per_patch)))
        sizing_desc = f"125% of {args.sqlite_max_mb} MB SQLite cap (~{target_mb:.1f} MB)"

    print(
        f"Generating stress dataset in {out_dir} (patches={num_patches}, "
        f"cutout_px={args.cutout_px}, ~{round(num_patches * mb_per_patch, 1)} MB "
        f"logical SQLite via {sizing_desc})...",
        flush=True,
    )

    cutout_path = out_dir / "cutout_templates.npz"
    generate_cutout_templates(
        cutout_path,
        num_templates=32,
        cutout_px=args.cutout_px,
        seed=args.seed,
    )

    patches = generate_sky_catalog(backend_dir, num_patches=num_patches, seed=args.seed)
    catalog_path = out_dir / "sky_patches_catalog.json"
    catalog_path.write_text(json.dumps(patches, separators=(",", ":")), encoding="utf-8")

    action_lib = generate_action_library(patches)
    action_path = out_dir / "action_library.json"
    action_path.write_text(json.dumps(action_lib, indent=2), encoding="utf-8")

    regime_counts: dict[str, int] = {}
    mission_counts: dict[str, int] = {}
    for p in patches:
        regime_counts[p["regime"]] = regime_counts.get(p["regime"], 0) + 1
        mp = p.get("mission_profile", "spherex_multi")
        mission_counts[mp] = mission_counts.get(mp, 0) + 1

    cutout_mb = round(cutout_path.stat().st_size / (1024 * 1024), 2)
    print(
        f"Dataset ready: {len(patches)} unique sky patches (regimes={regime_counts}, "
        f"missions={mission_counts}), {args.cutout_px}x{args.cutout_px} MEF templates "
        f"({cutout_mb} MB compressed), {action_lib['total_unique_actions']} actions.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
