"""Airgapped loopback HTTP replay server for SPHEREx MEFs, WISE, SkyView, and TAP catalogs.

Serves 100% synthetic raw multi-extension FITS (``.fits`` / ``.fits.gz``), SIA CSV,
WISE IBE CSV, SIMBAD/Gaia IVOA TAP JSON, VizieR TSV, JPL Horizons JSON, and IRSA MOST
IPAC tables over real loopback HTTP/1.1 keep-alive sockets so the Star Hunters backend
executes its complete production HTTP + FITS/WCS/ZODI/TAP pipeline without ever
contacting Caltech or external servers.
"""

from __future__ import annotations

import asyncio
import gzip
import io
import json
import math
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

UPSTREAM_HOSTS = frozenset(
    {
        "irsa.ipac.caltech.edu",
        "gea.esac.esa.int",
        "gaia.ari.uni-heidelberg.de",
        "vizier.cfa.harvard.edu",
        "simbad.idia.ac.za",
        "simbad.cfa.harvard.edu",
        "skyview.gsfc.nasa.gov",
        "ssd.jpl.nasa.gov",
    }
)

_BAND_WAVELENGTH_UM = {
    1: 0.90,
    2: 1.30,
    3: 1.90,
    4: 2.85,
    5: 4.15,
    6: 4.70,
}

_EPOCH_MJDS = (60500.0, 60605.0, 60710.0)
_EPOCH_ROLL_DEG = (14.0, -23.0, 37.0)

_CIRCLE_RE = re.compile(
    r"CIRCLE\(\s*'ICRS'\s*,\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_SPHEREX_PATH_RE = re.compile(r"tid(\d+)_ep(\d+)_d(\d+)\.fits")
_WISE_PATH_RE = re.compile(r"tid(\d+)-w([12])-(int-1b\.fits|unc-1b\.fits\.gz)")


def _format_fits_float_card(keyword: str, value: float, comment: str) -> bytes:
    """Format an exact 80-byte FITS fixed-format floating-point header card."""
    head = f"{keyword:<8}= {value:20.10f}"
    tail = f" / {comment}"
    card = (head + tail)[:80].ljust(80)
    return card.encode("ascii")


def _find_crval_offsets(raw_fits: bytes) -> tuple[int, int]:
    """Locate 80-byte aligned offsets of CRVAL1 and CRVAL2 in a serialized FITS buffer."""
    off1 = raw_fits.find(b"CRVAL1  =")
    off2 = raw_fits.find(b"CRVAL2  =")
    if off1 < 0 or off2 < 0 or off1 % 80 != 0 or off2 % 80 != 0:
        raise ValueError(f"Invalid CRVAL card alignment in FITS template ({off1}, {off2})")
    return off1, off2


def patch_fits_crval(
    template: bytes,
    off1: int,
    off2: int,
    ra: float,
    dec: float,
) -> bytes:
    """Patch ``CRVAL1`` and ``CRVAL2`` in-place on a copy of ``template`` (~2 us)."""
    buf = bytearray(template)
    buf[off1 : off1 + 80] = _format_fits_float_card("CRVAL1", ra % 360.0, "Reference RA (deg)")
    buf[off2 : off2 + 80] = _format_fits_float_card(
        "CRVAL2", max(-90.0, min(90.0, dec)), "Reference Dec (deg)"
    )
    return bytes(buf)


def build_spherex_mef_template(
    raw_image: np.ndarray,
    zodi_plane: np.ndarray,
    variance: np.ndarray,
    flags_mask: np.ndarray,
    *,
    mjd_obs: float,
    detector: int,
    roll_deg: float,
) -> tuple[bytes, int, int]:
    """Serialize one 6-HDU SPHEREx Level-2 MEF FITS template with rotated TAN-SIP WCS."""
    from astropy.io import fits

    h, w = int(raw_image.shape[0]), int(raw_image.shape[1])
    bandpass = f"SPHEREx-D{detector}"
    dt_utc = datetime(1858, 11, 17, tzinfo=UTC) + timedelta(days=float(mjd_obs))
    date_obs = dt_utc.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
    scale_deg = 6.15 / 3600.0  # True SPHEREx 6.15"/px native scale
    theta = math.radians(roll_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)

    primary = fits.PrimaryHDU()
    primary.header["MJD-OBS"] = float(mjd_obs)
    primary.header["DATE-OBS"] = date_obs
    primary.header["BANDPASS"] = bandpass
    primary.header["DETECTOR"] = int(detector)
    primary.header["TELESCOP"] = "SPHEREx"
    primary.header["HIERARCH NVISITROW"] = 4
    primary.header["HIERARCH L2 N_NONLINEAR"] = 12

    img_hdu = fits.ImageHDU(np.asarray(raw_image, dtype=">f4"), name="IMAGE")
    ih = img_hdu.header
    ih["WCSAXES"] = 2
    ih["CTYPE1"] = "RA---TAN-SIP"
    ih["CTYPE2"] = "DEC--TAN-SIP"
    ih["CUNIT1"] = "deg"
    ih["CUNIT2"] = "deg"
    ih["CRPIX1"] = (w + 1.0) / 2.0
    ih["CRPIX2"] = (h + 1.0) / 2.0
    ih["CRVAL1"] = 180.0
    ih["CRVAL2"] = 0.0
    ih["CD1_1"] = -scale_deg * cos_t
    ih["CD1_2"] = scale_deg * sin_t
    ih["CD2_1"] = scale_deg * sin_t
    ih["CD2_2"] = scale_deg * cos_t
    ih["A_ORDER"] = 2
    ih["A_2_0"] = 1.2e-5
    ih["A_1_1"] = -8.0e-6
    ih["A_0_2"] = 6.5e-6
    ih["B_ORDER"] = 2
    ih["B_2_0"] = -7.0e-6
    ih["B_1_1"] = 7.5e-6
    ih["B_0_2"] = 1.1e-5
    ih["MJD-OBS"] = float(mjd_obs)
    ih["DATE-OBS"] = date_obs
    ih["BANDPASS"] = bandpass
    ih["DETECTOR"] = int(detector)
    ih["BUNIT"] = "MJy/sr"
    ih["HIERARCH NVISITROW"] = 4
    ih["HIERARCH L2 N_NONLINEAR"] = 12

    flg_hdu = fits.ImageHDU(np.asarray(flags_mask, dtype=np.uint32).astype(">i4"), name="FLAGS")
    var_hdu = fits.ImageHDU(np.asarray(variance, dtype=">f4"), name="VARIANCE")
    zod_hdu = fits.ImageHDU(np.asarray(zodi_plane, dtype=">f4"), name="ZODI")

    wave_hdu = fits.ImageHDU(np.zeros((1, 1), dtype=">f4"), name="WCS-WAVE")
    wave_hdu.header["WAVELEN"] = _BAND_WAVELENGTH_UM[detector]

    hdul = fits.HDUList([primary, img_hdu, flg_hdu, var_hdu, zod_hdu, wave_hdu])
    buf = io.BytesIO()
    hdul.writeto(buf, output_verify="silentfix")
    raw = buf.getvalue()
    off1, off2 = _find_crval_offsets(raw)
    return raw, off1, off2


def build_2d_tan_fits_template(
    image: np.ndarray,
    *,
    pixel_scale_arcsec: float,
    bunit: str | None = None,
    magzp: float | None = None,
) -> tuple[bytes, int, int]:
    """Serialize a 2D TAN FITS cutout template (used for WISE W1/W2 and SkyView plates)."""
    from astropy.io import fits

    h, w = int(image.shape[0]), int(image.shape[1])
    scale_deg = float(pixel_scale_arcsec) / 3600.0
    hdu = fits.PrimaryHDU(np.asarray(image, dtype=">f4"))
    hdr = hdu.header
    hdr["WCSAXES"] = 2
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CUNIT1"] = "deg"
    hdr["CUNIT2"] = "deg"
    hdr["CRPIX1"] = (w + 1.0) / 2.0
    hdr["CRPIX2"] = (h + 1.0) / 2.0
    hdr["CRVAL1"] = 180.0
    hdr["CRVAL2"] = 0.0
    hdr["CDELT1"] = -scale_deg
    hdr["CDELT2"] = scale_deg
    if bunit is not None:
        hdr["BUNIT"] = bunit
    if magzp is not None:
        hdr["MAGZP"] = float(magzp)

    buf = io.BytesIO()
    hdu.writeto(buf, output_verify="silentfix")
    raw = buf.getvalue()
    off1, off2 = _find_crval_offsets(raw)
    return raw, off1, off2


class ReplayCorpus:
    """In-memory pre-serialized raw FITS, SIA/WISE CSV, and IVOA TAP JSON corpus."""

    def __init__(self, dataset_dir: Path, backend_dir: Path) -> None:
        if str(backend_dir) not in sys.path:
            sys.path.insert(0, str(backend_dir))
        from app.services.spatial_cache import compute_grid_key

        self._compute_grid_key = compute_grid_key
        catalog_path = dataset_dir / "sky_patches_catalog.json"
        patches = json.loads(catalog_path.read_text(encoding="utf-8"))

        self.patch_meta: dict[str, tuple[int, str]] = {}
        self.gaia_tap_bytes: dict[str, bytes] = {}
        self.simbad_tap_bytes: dict[str, bytes] = {}

        gaia_meta = [
            {"name": "source_id"},
            {"name": "ra"},
            {"name": "dec"},
            {"name": "pmra"},
            {"name": "pmdec"},
            {"name": "parallax"},
            {"name": "phot_g_mean_mag"},
        ]
        simbad_meta = [
            {"name": "main_id"},
            {"name": "otype"},
            {"name": "ra"},
            {"name": "dec"},
            {"name": "pmra"},
            {"name": "pmdec"},
        ]

        for p in patches:
            gk = str(p["grid_key"])
            tid = int(p.get("template_id", 0))
            mprof = str(p.get("mission_profile", "spherex_multi"))
            self.patch_meta[gk] = (tid, mprof)

            g_rows = [
                [
                    r.get("source_id", "1"),
                    r.get("ra", p["ra"]),
                    r.get("dec", p["dec"]),
                    r.get("pmra", 0.0),
                    r.get("pmdec", 0.0),
                    r.get("parallax", 2.0),
                    r.get("phot_g_mean_mag", 15.0),
                ]
                for r in p.get("gaia_rows", [])
            ]
            s_rows = [
                [
                    r.get("main_id", "Star"),
                    r.get("otype", "Star"),
                    r.get("ra", p["ra"]),
                    r.get("dec", p["dec"]),
                    r.get("pmra", 0.0),
                    r.get("pmdec", 0.0),
                ]
                for r in p.get("simbad_rows", [])
            ]
            self.gaia_tap_bytes[gk] = json.dumps(
                {"metadata": gaia_meta, "data": g_rows}, separators=(",", ":")
            ).encode("utf-8")
            self.simbad_tap_bytes[gk] = json.dumps(
                {"metadata": simbad_meta, "data": s_rows}, separators=(",", ":")
            ).encode("utf-8")

        self.empty_gaia_bytes = json.dumps({"metadata": gaia_meta, "data": []}).encode("utf-8")
        self.empty_simbad_bytes = json.dumps({"metadata": simbad_meta, "data": []}).encode("utf-8")

        with np.load(dataset_dir / "cutout_templates.npz") as npz:
            if "raw_images" in npz:
                raw_imgs = npz["raw_images"]
                zodis = npz["zodi_planes"]
            else:
                clean = npz["clean_images"]
                zodis = np.full_like(clean, 0.25, dtype=np.float32)
                raw_imgs = clean + zodis
            vars_arr = npz["variances"]
            flgs_arr = npz["flags_masks"]
            wise_int = (
                npz["wise_intensity"]
                if "wise_intensity" in npz
                else np.full((8, 2, 96, 96), 25.0, dtype=np.float32)
            )
            wise_unc = (
                npz["wise_uncertainty"]
                if "wise_uncertainty" in npz
                else np.full((8, 2, 96, 96), 3.0, dtype=np.float32)
            )
            sky_plates = (
                npz["skyview_plates"]
                if "skyview_plates" in npz
                else np.full((4, 2, 128, 128), 1200.0, dtype=np.float32)
            )

        self.num_templates = int(raw_imgs.shape[0])
        self.num_epochs = int(raw_imgs.shape[1])
        self.spherex_mefs: dict[tuple[int, int, int], tuple[bytes, int, int]] = {}
        for tid in range(self.num_templates):
            for ep in range(self.num_epochs):
                mjd = _EPOCH_MJDS[ep % len(_EPOCH_MJDS)]
                roll = _EPOCH_ROLL_DEG[ep % len(_EPOCH_ROLL_DEG)] + (tid % 5) * 1.5
                for det in range(1, 7):
                    self.spherex_mefs[(tid, ep, det)] = build_spherex_mef_template(
                        raw_imgs[tid, ep, det - 1],
                        zodis[tid, ep, det - 1],
                        vars_arr[tid, ep, det - 1],
                        flgs_arr[tid, ep, det - 1],
                        mjd_obs=mjd,
                        detector=det,
                        roll_deg=roll,
                    )

        self.wise_int_fits: dict[tuple[int, int], tuple[bytes, int, int]] = {}
        self.wise_unc_fits: dict[tuple[int, int], tuple[bytes, int, int]] = {}
        self.num_wise = int(wise_int.shape[0])
        for wt in range(self.num_wise):
            for band in (1, 2):
                self.wise_int_fits[(wt, band)] = build_2d_tan_fits_template(
                    wise_int[wt, band - 1],
                    pixel_scale_arcsec=4.5,
                    bunit="DN",
                    magzp=20.5,
                )
                self.wise_unc_fits[(wt, band)] = build_2d_tan_fits_template(
                    wise_unc[wt, band - 1],
                    pixel_scale_arcsec=4.5,
                    bunit="DN",
                )

        self.skyview_fits: dict[tuple[int, int], tuple[bytes, int, int]] = {}
        self.num_skyview = int(sky_plates.shape[0])
        for st in range(self.num_skyview):
            for s_idx in (0, 1):
                self.skyview_fits[(st, s_idx)] = build_2d_tan_fits_template(
                    sky_plates[st, s_idx],
                    pixel_scale_arcsec=3.0,
                )

        self.most_ipac_bytes = (
            b"|   mjd_obs    |    ra_obj    |   dec_obj    |               uri                |\n"
            b"|    double    |    double    |    double    |               char               |\n"
            b"|     days     |     deg      |     deg      |                                  |\n"
            b"|     null     |     null     |     null     |               null               |\n"
            b"  60500.25000    150.125000     12.050000     level2_2025W20_most_ep1.fits\n"
            b"  60682.75000    150.425000     12.180000     level2_2025W46_most_ep2.fits\n"
        )

        self.horizons_json_bytes = json.dumps(
            {
                "signature": {"version": "1.2", "source": "NASA/JPL Horizons Replay"},
                "result": (
                    "$$SOE\n"
                    " 2026-Nov-20 00:00, , , 150.12000, 12.04000, 8.42, 0.12,\n"
                    " 2026-Nov-21 00:00, , , 150.35000, 12.11000, 8.40, 0.12,\n"
                    " 2026-Nov-22 00:00, , , 150.58000, 12.18000, 8.39, 0.12,\n"
                    "$$EOE\n"
                ),
            }
        ).encode("utf-8")

    def resolve_patch_info(self, ra: float, dec: float) -> tuple[str, int, str]:
        """Map ``(ra, dec)`` to ``(grid_key, template_id, mission_profile)``."""
        gk, _, _ = self._compute_grid_key(ra % 360.0, max(-89.9, min(89.9, dec)), 5.0)
        info = self.patch_meta.get(gk)
        if info is not None:
            return gk, info[0] % self.num_templates, info[1]
        tid = int(abs(round(ra * 10 + dec * 10))) % self.num_templates
        return gk, tid, "spherex_multi"


def create_replay_asgi_app(
    corpus: ReplayCorpus,
    *,
    latency_ms: float = 0.0,
) -> Any:
    """Create a lightweight Starlette ASGI app serving all upstream astronomy endpoints."""
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import Response
    from starlette.routing import Route

    delay_s = max(0.0, float(latency_ms) / 1000.0)
    counters = {
        "requests_total": 0,
        "spherex_sia": 0,
        "spherex_mef": 0,
        "wise_search": 0,
        "wise_fits": 0,
        "skyview_fits": 0,
        "simbad_tap": 0,
        "gaia_tap": 0,
        "most": 0,
        "horizons": 0,
    }

    def _parse_center_param(raw_center: str) -> tuple[float, float]:
        cleaned = raw_center.replace("deg", "").replace("d", "").strip()
        parts = cleaned.split(",")
        if len(parts) >= 2:
            try:
                return float(parts[0]), float(parts[1])
            except ValueError:
                pass
        return 180.0, 0.0

    async def handle_replay(request: Request) -> Response:
        if delay_s > 0.0:
            await asyncio.sleep(delay_s)

        counters["requests_total"] += 1
        path = request.url.path
        qp = request.query_params

        if path == "/__replay_health":
            return Response(
                json.dumps({"status": "ok", "counters": counters}),
                media_type="application/json",
            )

        # 1. SPHEREx SIA discovery CSV
        if path.endswith("/SIA"):
            counters["spherex_sia"] += 1
            pos = qp.get("POS", "")
            parts = pos.split()
            ra = float(parts[1]) if len(parts) >= 3 else 180.0
            dec = float(parts[2]) if len(parts) >= 3 else 0.0
            _, tid, mprof = corpus.resolve_patch_info(ra, dec)

            lines = ["access_url,energy_bandpassname,t_min"]
            if mprof != "skyview_only":
                n_ep = 1 if mprof == "spherex_single_wise" else min(3, corpus.num_epochs)
                base_host = f"{request.url.scheme}://{request.url.netloc}"
                for ep in range(n_ep):
                    mjd = _EPOCH_MJDS[ep]
                    for det in range(1, 7):
                        url = (
                            f"{base_host}/irsa.ipac.caltech.edu/ibe/data/spherex/"
                            f"tid{tid}_ep{ep}_d{det}.fits"
                        )
                        lines.append(f"{url},SPHEREx-D{det},{mjd:.5f}")
            return Response(("\n".join(lines) + "\n").encode("utf-8"), media_type="text/csv")

        # 2. SPHEREx 6-HDU MEF FITS cutout
        if "/ibe/data/spherex/" in path:
            counters["spherex_mef"] += 1
            m = _SPHEREX_PATH_RE.search(path)
            tid = int(m.group(1)) % corpus.num_templates if m else 0
            ep = int(m.group(2)) % corpus.num_epochs if m else 0
            det = max(1, min(6, int(m.group(3)))) if m else 1
            ra, dec = _parse_center_param(qp.get("center", "180.0,0.0"))
            tpl_bytes, off1, off2 = corpus.spherex_mefs[(tid, ep, det)]
            body = patch_fits_crval(tpl_bytes, off1, off2, ra, dec)
            return Response(body, media_type="application/fits")

        # 3. WISE IBE inventory search CSV
        if "/ibe/search/wise/" in path:
            counters["wise_search"] += 1
            ra, dec = _parse_center_param(qp.get("POS", "180.0,0.0"))
            _, tid, mprof = corpus.resolve_patch_info(ra, dec)
            if mprof == "skyview_only":
                return Response(b"scan_id,frame_num,band,mjd_obs\n", media_type="text/csv")
            wt = tid % corpus.num_wise
            scan_id = f"tid{wt:02d}a"
            mjd = 60420.5 if "neowiser" in path else 55350.25
            csv_body = (
                "scan_id,frame_num,band,mjd_obs\n"
                f"{scan_id},1,1,{mjd:.5f}\n"
                f"{scan_id},1,2,{mjd:.5f}\n"
            )
            return Response(csv_body.encode("utf-8"), media_type="text/csv")

        # 4. WISE intensity (.fits) and uncertainty (.fits.gz) cutouts
        if "/ibe/data/wise/" in path:
            counters["wise_fits"] += 1
            ra, dec = _parse_center_param(qp.get("center", "180.0,0.0"))
            m_w = _WISE_PATH_RE.search(path)
            if m_w:
                wt = int(m_w.group(1)) % corpus.num_wise
                band = int(m_w.group(2))
                is_unc = m_w.group(3).endswith(".gz")
            else:
                wt = 0
                band = 2 if "-w2-" in path else 1
                is_unc = path.endswith(".gz")
            if is_unc:
                tpl_b, o1, o2 = corpus.wise_unc_fits[(wt, band)]
                patched = patch_fits_crval(tpl_b, o1, o2, ra, dec)
                return Response(
                    gzip.compress(patched, compresslevel=1),
                    media_type="application/gzip",
                )
            tpl_b, o1, o2 = corpus.wise_int_fits[(wt, band)]
            return Response(patch_fits_crval(tpl_b, o1, o2, ra, dec), media_type="application/fits")

        # 5. NASA SkyView DSS2 Red/IR FITS plates
        if "/cgi-bin/images" in path:
            counters["skyview_fits"] += 1
            ra, dec = _parse_center_param(qp.get("Position", "180.0,0.0"))
            survey = qp.get("Survey", "dss2_red").lower()
            _, tid, _ = corpus.resolve_patch_info(ra, dec)
            st = tid % corpus.num_skyview
            s_idx = 1 if "ir" in survey else 0
            tpl_b, o1, o2 = corpus.skyview_fits[(st, s_idx)]
            return Response(patch_fits_crval(tpl_b, o1, o2, ra, dec), media_type="application/fits")

        # 6. SIMBAD TAP JSON
        if "sim-tap/sync" in path:
            counters["simbad_tap"] += 1
            mc = _CIRCLE_RE.search(qp.get("query", ""))
            if mc:
                gk, _, _ = corpus.resolve_patch_info(float(mc.group(1)), float(mc.group(2)))
                payload = corpus.simbad_tap_bytes.get(gk, corpus.empty_simbad_bytes)
            else:
                payload = corpus.empty_simbad_bytes
            return Response(payload, media_type="application/json")

        # 7. Gaia DR3 TAP JSON
        if "tap/sync" in path or "tap-server/tap/sync" in path:
            counters["gaia_tap"] += 1
            mc = _CIRCLE_RE.search(qp.get("query", ""))
            if mc:
                gk, _, _ = corpus.resolve_patch_info(float(mc.group(1)), float(mc.group(2)))
                payload = corpus.gaia_tap_bytes.get(gk, corpus.empty_gaia_bytes)
            else:
                payload = corpus.empty_gaia_bytes
            return Response(payload, media_type="application/json")

        # 8. IRSA MOST IPAC Brief table
        if "MOST/nph-most" in path:
            counters["most"] += 1
            return Response(corpus.most_ipac_bytes, media_type="text/plain")

        # 9. JPL Horizons observer ephemeris JSON
        if "horizons.api" in path:
            counters["horizons"] += 1
            return Response(corpus.horizons_json_bytes, media_type="application/json")

        return Response(b"Not Found", status_code=404)

    return Starlette(
        routes=[
            Route("/{full_path:path}", handle_replay, methods=["GET", "POST"]),
        ]
    )


def rewrite_upstream_url(url: str, replay_base_url: str) -> str:
    """Rewrite an external astronomy archive URL onto ``replay_base_url``; block unknowns."""
    parsed = urllib.parse.urlsplit(str(url))
    host = (parsed.hostname or "").lower()
    if host in ("127.0.0.1", "localhost", ""):
        return str(url)
    if host in UPSTREAM_HOSTS:
        base = replay_base_url.rstrip("/")
        suffix = urllib.parse.urlunsplit(("", "", parsed.path, parsed.query, parsed.fragment))
        if not suffix.startswith("/"):
            suffix = "/" + suffix
        return f"{base}/{host}{suffix}"
    raise RuntimeError(
        f"Airgapped benchmark guard blocked unexpected external HTTP host '{host}' ({url})"
    )


def install_loopback_upstream_redirect(replay_base_url: str) -> None:
    """Redirect ``requests`` and ``httpx`` upstream archive calls to ``replay_base_url``.

    Keeps the production backend code 100% unmodified while guaranteeing zero external
    network calls leave ``127.0.0.1``.
    """
    import httpx
    import requests
    from astropy.utils import iers

    iers.conf.auto_download = False

    if getattr(requests.Session.request, "_star_hunters_replay_patched", False):
        return

    orig_req_session = requests.Session.request

    def _patched_requests_request(
        self: Any, method: str, url: str, *args: Any, **kwargs: Any
    ) -> Any:
        rewritten = rewrite_upstream_url(str(url), replay_base_url)
        return orig_req_session(self, method, rewritten, *args, **kwargs)

    _patched_requests_request._star_hunters_replay_patched = True  # type: ignore[attr-defined]
    requests.Session.request = _patched_requests_request  # type: ignore[method-assign]

    orig_httpx_send = httpx.AsyncClient.send

    async def _patched_httpx_send(
        self: Any, request: httpx.Request, *args: Any, **kwargs: Any
    ) -> Any:
        orig_url = str(request.url)
        rewritten = rewrite_upstream_url(orig_url, replay_base_url)
        if rewritten != orig_url:
            clean_headers = [
                (k, v) for k, v in request.headers.multi_items() if k.lower() != "host"
            ]
            request = httpx.Request(
                method=request.method,
                url=rewritten,
                headers=clean_headers,
                stream=request.stream,
                extensions=request.extensions,
            )
        return await orig_httpx_send(self, request, *args, **kwargs)

    httpx.AsyncClient.send = _patched_httpx_send  # type: ignore[method-assign]

    orig_sync_send = httpx.Client.send

    def _patched_sync_send(self: Any, request: httpx.Request, *args: Any, **kwargs: Any) -> Any:
        orig_url = str(request.url)
        rewritten = rewrite_upstream_url(orig_url, replay_base_url)
        if rewritten != orig_url:
            clean_headers = [
                (k, v) for k, v in request.headers.multi_items() if k.lower() != "host"
            ]
            request = httpx.Request(
                method=request.method,
                url=rewritten,
                headers=clean_headers,
                stream=request.stream,
                extensions=request.extensions,
            )
        return orig_sync_send(self, request, *args, **kwargs)

    httpx.Client.send = _patched_sync_send  # type: ignore[method-assign]


def run_replay_server_blocking(
    *,
    port: int,
    dataset_dir: Path,
    backend_dir: Path,
    latency_ms: float = 0.0,
) -> None:
    """Run the Starlette + Uvicorn HTTP/1.1 keep-alive replay server in the current process."""
    import uvicorn

    corpus = ReplayCorpus(dataset_dir=dataset_dir, backend_dir=backend_dir)
    app = create_replay_asgi_app(corpus, latency_ms=latency_ms)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


class ReplayServerProcess:
    """Context-managed separate OS process hosting the loopback upstream replay server."""

    def __init__(
        self,
        *,
        port: int,
        dataset_dir: Path,
        backend_dir: Path,
        log_path: Path,
        latency_ms: float = 0.0,
        pinned_cpus: list[int] | None = None,
    ) -> None:
        self.port = port
        self.dataset_dir = dataset_dir
        self.backend_dir = backend_dir
        self.log_path = log_path
        self.latency_ms = latency_ms
        self.pinned_cpus = pinned_cpus
        self.base_url = f"http://127.0.0.1:{port}"
        self._proc: subprocess.Popen[str] | None = None
        self._log_fh: Any = None

    def start(self) -> str:
        """Spawn the replay server subprocess and block until ``/__replay_health`` responds."""
        self._log_fh = self.log_path.open("w", encoding="utf-8")
        cmd = [
            sys.executable,
            "-c",
            (
                "import os, sys; "
                f"sys.path.insert(0, {str(Path(__file__).resolve().parent.parent)!r}); "
                + (
                    f"os.sched_setaffinity(0, set({self.pinned_cpus!r})) "
                    "if hasattr(os, 'sched_setaffinity') else None; "
                    if self.pinned_cpus
                    else ""
                )
                + "from pathlib import Path; "
                "from lib.upstream_replay import run_replay_server_blocking; "
                f"run_replay_server_blocking(port={self.port}, "
                f"dataset_dir=Path({str(self.dataset_dir)!r}), "
                f"backend_dir=Path({str(self.backend_dir)!r}), "
                f"latency_ms={float(self.latency_ms)})"
            ),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
        health_url = f"{self.base_url}/__replay_health"
        for _ in range(200):
            if self._proc.poll() is not None:
                self._log_fh.flush()
                tail = self.log_path.read_text(encoding="utf-8")[-2000:]
                raise RuntimeError(f"Replay server exited early:\n{tail}")
            try:
                with urllib.request.urlopen(health_url, timeout=1.5) as resp:
                    if resp.status == 200:
                        return self.base_url
            except Exception:
                time.sleep(0.1)
        self.stop()
        raise RuntimeError("Timed out waiting for loopback upstream replay server startup")

    def fetch_stats(self) -> dict[str, Any]:
        """Return request counters recorded by the replay server."""
        try:
            with urllib.request.urlopen(f"{self.base_url}/__replay_health", timeout=2.0) as resp:
                return dict(json.loads(resp.read().decode("utf-8")).get("counters", {}))
        except Exception:
            return {}

    def stop(self) -> None:
        """Terminate the replay server subprocess cleanly."""
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None

    def __enter__(self) -> ReplayServerProcess:
        self.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.stop()
