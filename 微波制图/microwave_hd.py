#!/usr/bin/env python3
"""Native 10/37/89/91 GHz brightness maps and high-frequency gridding diagnostics."""

import argparse
import json
import math
import os
import re
import sys
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageDraw, ImageFont

from microwave_inputs import (INSTRUMENTS, LOW_BANDS, as_text, concat_scenes, instrument_for,
                              matches_frequency, needed_channels, read_scene, sensor_key)
from mw_archive import bounds, fetch_overpass, iso, list_overpasses, load_track, track_center
from pps_nrt import CACHE
from mw_specs import is_preset, parse_specs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zhuifeng_common import font

EARTH_KM = 6371.0088
TANGENT_FWHM_KM = 3.0
NORMAL_FWHM_KM = 5.0


@dataclass
class Swath:
    x: np.ndarray
    y: np.ndarray
    tb: np.ndarray
    horn: str
    tb_h: np.ndarray | None = None  # 37COLOR stores V in tb and the paired H here.


@dataclass
class Grid:
    axis: np.ndarray
    brightness: np.ndarray
    coverage: np.ndarray
    nearest: np.ndarray
    display: np.ndarray


def local_xy(lat, lon, center_lat, center_lon):
    """Project onto a spherical azimuthal equidistant plane, in km."""
    phi, phi0 = np.deg2rad(lat), math.radians(center_lat)
    lam = np.deg2rad(np.remainder(lon - center_lon + 180, 360) - 180)
    east = np.cos(phi) * np.sin(lam)
    north = math.cos(phi0) * np.sin(phi) - math.sin(phi0) * np.cos(phi) * np.cos(lam)
    up = math.sin(phi0) * np.sin(phi) + math.cos(phi0) * np.cos(phi) * np.cos(lam)
    horizontal = np.hypot(east, north)
    angle = np.arctan2(horizontal, up)
    scale = np.divide(angle, horizontal, out=np.ones_like(angle), where=horizontal > 1e-12)
    scale = np.where(angle < math.pi - 1e-9, scale, np.nan)
    return EARTH_KM * east * scale, EARTH_KM * north * scale


def tangent(x, y, max_gap=12):
    """Centered differences along each horn's native scan, one-sided at edges."""
    left = np.maximum(np.arange(x.shape[1]) - 1, 0)
    right = np.minimum(np.arange(x.shape[1]) + 1, x.shape[1] - 1)
    dx, dy = x[:, right] - x[:, left], y[:, right] - y[:, left]
    # Keep one-sided differences in scan order across missing geolocations or large jumps.
    current = slice(None)
    for start, end in ((left, current), (current, right)):
        rx, ry = x[:, end] - x[:, start], y[:, end] - y[:, start]
        r = np.hypot(rx, ry)
        replace = ((~np.isfinite(dx) | ~np.isfinite(dy)) | (np.hypot(dx, dy) > 2 * max_gap)) & (r > 0) & (r <= max_gap)
        dx, dy = np.where(replace, rx, dx), np.where(replace, ry, dy)
    length = np.hypot(dx, dy)
    valid = (length > 0) & (length <= 2 * max_gap)
    tx = np.divide(dx, length, out=np.full_like(dx, np.nan), where=valid)
    ty = np.divide(dy, length, out=np.full_like(dy, np.nan), where=valid)
    return tx, ty


def regrid(swaths, width_km, step_km, nearest_radius=6.0, instrument=None):
    along_km, across_km = instrument.footprint if instrument else (TANGENT_FWHM_KM, NORMAL_FWHM_KM)
    tangent_gap = max(12, instrument.sample_gap) if instrument else 12
    count = int(round(width_km / step_km))
    if not 20 <= count <= 1400:
        raise ValueError("Choose a width and step giving 20–1400 output cells per side.")
    axis = (np.arange(count) - (count - 1) / 2) * step_km
    min_center, max_center = axis[0], axis[-1]
    weighted = np.zeros(count * count)
    weights = np.zeros(count * count)
    coverage = np.zeros(count * count, dtype=np.int32)
    estimated_sum = np.zeros(count * count)
    estimated_weight = np.zeros(count * count)
    extents = [np.zeros(count * count) for _ in range(4)]
    nearest_distance = np.full(count * count, np.inf)
    nearest_sample = np.full(count * count, -1, dtype=np.int32)

    extension = 2.4
    buffer_km = max(nearest_radius, extension * max(along_km, across_km) / 2)
    reach = math.ceil(buffer_km / step_km) + 1
    offset_y, offset_x = np.mgrid[-reach:reach+1, -reach:reach+1]
    offset_x, offset_y = offset_x.ravel(), offset_y.ravel()
    chunk_size = max(1, min(2048, 600_000 // offset_x.size))
    sample_values = []
    sample_offset = 0

    for swath in swaths:
        tx, ty = tangent(swath.x, swath.y, tangent_gap)
        inside = (np.isfinite(swath.tb) & np.isfinite(swath.x) & np.isfinite(swath.y)
                  & (swath.x >= min_center - buffer_km) & (swath.x <= max_center + buffer_km)
                  & (swath.y >= min_center - buffer_km) & (swath.y <= max_center + buffer_km))
        sx, sy, bt = swath.x[inside], swath.y[inside], swath.tb[inside]
        tx, ty = tx[inside], ty[inside]
        sample_values.append(bt)
        for start in range(0, len(bt), chunk_size):
            stop = min(start + chunk_size, len(bt))
            cut = slice(start, stop)
            base_x = np.rint((sx[cut] - min_center) / step_km).astype(int)
            base_y = np.rint((sy[cut] - min_center) / step_km).astype(int)
            gx = base_x[:, None] + offset_x
            gy = base_y[:, None] + offset_y
            on_grid = (gx >= 0) & (gy >= 0) & (gx < count) & (gy < count)
            dx = min_center + gx * step_km - sx[cut, None]
            dy = min_center + gy * step_km - sy[cut, None]
            pixel = gy * count + gx
            along = dx * tx[cut, None] + dy * ty[cut, None]
            normal = -dx * ty[cut, None] + dy * tx[cut, None]
            q = (2 * along / along_km)**2 + (2 * normal / across_km)**2
            support = on_grid & (q <= 1.0)
            rows, _ = np.nonzero(support)
            footprint_weight = np.exp(-math.log(2.0) * q[support])
            k = pixel[support]
            np.add.at(coverage, k, 1)
            np.add.at(weights, k, footprint_weight)
            np.add.at(weighted, k, footprint_weight * bt[start + rows])

            candidates = on_grid & (q <= extension**2)
            k = pixel[candidates]
            rows, _ = np.nonzero(candidates)
            kernel = np.exp(-math.log(2.0) * q[candidates])
            np.add.at(estimated_weight, k, kernel)
            np.add.at(estimated_sum, k, kernel * bt[start + rows])
            for side, delta in zip(extents, (dx, -dx, dy, -dy), strict=True):
                np.maximum.at(side, k, delta[candidates])

            dist2 = dx**2 + dy**2
            in_radius = on_grid & (dist2 <= nearest_radius**2)
            rows, _ = np.nonzero(in_radius)
            k, distances = pixel[in_radius], dist2[in_radius]
            # Order by grid index, then distance, so each cell has one update.
            order = np.lexsort((distances, k))
            sorted_k = k[order]
            first = order[np.r_[True, sorted_k[1:] != sorted_k[:-1]]] if order.size else order
            stronger = first[distances[first] < nearest_distance[k[first]]]
            nearest_distance[k[stronger]] = distances[stronger]
            nearest_sample[k[stronger]] = sample_offset + start + rows[stronger]
        sample_offset += len(bt)

    footprint = np.divide(weighted, weights, out=np.full_like(weighted, np.nan), where=weights > 0)
    # Require nearby observations on both sides of each axis before filling
    # display-only cells. This is a local screening heuristic, not a hull test.
    bracketed = np.logical_and.reduce([side >= 0.35 for side in extents])
    small_gap = (coverage == 0) & bracketed & (estimated_weight > 0)
    display = footprint.copy()
    np.divide(estimated_sum, estimated_weight, out=display, where=small_gap)
    nearest = np.full_like(weighted, np.nan)
    has_neighbor = nearest_sample >= 0
    nearest[has_neighbor] = np.concatenate(sample_values)[nearest_sample[has_neighbor]]
    return Grid(axis, footprint.reshape(count, count), coverage.reshape(count, count),
                nearest.reshape(count, count), display.reshape(count, count))


def channel_bt(fields, channel, pct_theta):
    if channel == "PCT":
        return (1 + pct_theta) * fields["V"] - pct_theta * fields["H"]
    return fields[channel]


def horn_coordinates_and_brightness(fields, horn, channel, pct_theta):
    lat, lon = fields["lat"], fields["lon"]
    if channel == "COLOR":
        if fields["H"].shape != fields["V"].shape:
            raise ValueError("37COLOR 的 V、H 亮温必须共用同一扫描网格。")
        paired = np.isfinite(fields["V"]) & np.isfinite(fields["H"])
        tb = np.where(paired, fields["V"], np.nan)
    else:
        tb = channel_bt(fields, channel, pct_theta)
    min_samples = 1 if channel == "COLOR" else 2
    if lat.ndim != 2 or lat.shape[1] < min_samples or lon.shape != lat.shape or tb.shape != lat.shape:
        raise ValueError(f"Horn {horn}: latitude, longitude and brightness must share (scan, sample) shape.")
    geo_valid = (abs(lat) <= 90) & (lon >= -180) & (lon <= 360)
    if "valid" in fields:
        if fields["valid"].shape != lat.shape:
            raise ValueError(f"Horn {horn}: the valid mask must match (scan, sample).")
        tb = np.where(fields["valid"], tb, np.nan)
    return np.where(geo_valid, lat, np.nan), np.where(geo_valid, lon, np.nan), tb


def scan_midpoint(horns):
    for lat, lon, tb in horns.values():
        valid = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(tb)
        rows = np.flatnonzero(valid.any(axis=1))
        if not rows.size:
            continue
        row = rows[np.argmin(abs(rows - (lat.shape[0] - 1) / 2))]
        cols = np.flatnonzero(valid[row])
        col = cols[np.argmin(abs(cols - (lat.shape[1] - 1) / 2))]
        longitude = lon[row, col]
        return float(lat[row, col]), float(longitude - 360 if longitude > 180 else longitude)
    raise ValueError("No usable observations to center the map on.")


def project_scene(horns, stored_center, center, channel, pct_theta, *, keep_scan_gaps=False):
    observed = {horn: horn_coordinates_and_brightness(fields, horn, channel, pct_theta)
                for horn, fields in horns.items()}
    if center is not None:
        source = "manual"
    elif stored_center is not None:
        center, source = stored_center, "file_metadata"
    else:
        center, source = scan_midpoint(observed), "scan_midpoint"
    swaths = []
    for horn, (lat, lon, tb) in observed.items():
        # Keep complete scans for along-scan tangents. Even the largest map
        # (1400 km square) fits within 15 degrees of latitude at any longitude.
        rows = (np.abs(lat-center[0]) <= 15).any(axis=1)
        if (keep_scan_gaps or channel == "COLOR") and rows.any():
            # Retain missing rows between scans so their neighbors remain separated.
            indices = np.flatnonzero(rows)
            rows = slice(indices[0], indices[-1]+1)
        values = tb[rows]
        horizontal = None
        if channel == "COLOR":
            horizontal = np.where(np.isfinite(values), horns[horn]["H"][rows], np.nan)
        swaths.append(Swath(*local_xy(lat[rows], lon[rows], *center), values, horn, horizontal))
    return swaths, center, source


def simulated_truth(x, y):
    radius = np.hypot(x + 7, y - 3)
    azimuth = np.arctan2(y - 3, x + 7)
    wall_radius = 25 + 2.7 * np.cos(azimuth - 0.6) + 1.2 * np.sin(2 * azimuth)
    wall_depth = 75 + 16 * np.sin(azimuth - 0.9) + 12 * np.cos(2 * azimuth + 0.5)
    wall = wall_depth * np.exp(-0.5 * ((radius - wall_radius) / 3.2)**2)
    spiral = np.exp(-0.5 * ((radius - 62 - 8 * np.sin(azimuth - radius / 24)) / 5.6)**2)
    outer = (27 + 12 * np.cos(azimuth + 0.4)) * spiral
    cell = 54 * np.exp(-0.5 * (((x - 53) / 6)**2 + ((y + 21) / 10)**2))
    return 263 - wall - outer - cell + 1.8 * np.sin(x / 15) * np.cos(y / 18)


def simulate():
    """Make A/B scan arcs and compute actual beam averages with quadrature."""
    rng = np.random.default_rng(7)
    nodes, weights = np.polynomial.hermite.hermgauss(5)
    horn_swaths = []
    for horn, delay, offset in [("A", 0.0, 0.0), ("B", 4.35, 2.15)]:
        x, scan_y = np.meshgrid(np.arange(-128, 129, 4.9) + offset,
                                np.arange(-155, 160, 9.6) + delay)
        y = scan_y + 0.0019 * x**2 + 0.08 * x
        tx, ty = tangent(x, y)
        tb = np.zeros_like(x)
        for i, along in enumerate(nodes * TANGENT_FWHM_KM / (2 * math.sqrt(math.log(2)))):
            for j, normal in enumerate(nodes * NORMAL_FWHM_KM / (2 * math.sqrt(math.log(2)))):
                tb += weights[i] * weights[j] / math.pi * simulated_truth(
                    x + along * tx - normal * ty, y + along * ty + normal * tx)
        tb += rng.normal(0, 0.7, tb.shape)
        # Deliberate shared loss across an eyewall segment plus a B-only gap.
        tb[((x > 10) & (x < 33) & (y > 5) & (y < 21))] = np.nan
        if horn == "B":
            tb[(x < -47) & (scan_y > -52) & (scan_y < -33)] = np.nan
        horn_swaths.append(Swath(x, y, tb, horn))
    return horn_swaths


PALETTE = [(131, 41, 73), (220, 72, 68), (251, 167, 86), (249, 224, 138),
           (120, 210, 186), (52, 125, 160), (27, 59, 94), (19, 34, 57)]
MISSING = (12, 20, 32)
INK, SECONDARY, FRAME = "#17212a", "#425365", "#303d47"
DISCLAIMER = "Unofficial objective diagnostic · For research & enthusiast use only"


def palette_grid(values, low, high):
    normal = np.clip((np.nan_to_num(values, nan=high) - low) / (high - low), 0, 1)
    anchors = np.linspace(0, 1, len(PALETTE))
    rgb = np.stack([np.interp(normal, anchors, np.array(PALETTE)[:, i]) for i in range(3)], axis=-1)
    return np.where(np.isfinite(values)[..., None], rgb, MISSING).astype(np.uint8)


def render(panels, axis, path, title, subtitle, unit_label, scale, chinese):
    size = 510
    left, top, gap = 65, 190, 34
    step_x, step_y = size + gap, size + 94
    width, height = 2 * left + 2 * size + gap, top + 2 * step_y + 116
    canvas = Image.new("RGB", (width, height), "#ffffff")
    draw = ImageDraw.Draw(canvas)
    draw.text((left, 51), title, font=font(42, True), fill=INK, anchor="lm")
    subfont = font(23)
    while subfont.getlength(subtitle) > width - 2*left and subfont.size > 12:
        subfont = font(subfont.size - 1)
    draw.text((left, 103), subtitle, font=subfont, fill=SECONDARY, anchor="lm")
    draw.line((left, 133, width-left, 133), FRAME)
    low, high = scale
    for index, (label, detail, values) in enumerate(panels):
        x, y = left + (index % 2) * step_x, top + (index // 2) * step_y
        draw.text((x, y-26), label, fill=INK, font=font(26, True), anchor="lm")
        if values.dtype.kind in "iu":
            colors = np.array([MISSING, (250, 184, 103), (81, 190, 169)])
            rgb = colors[values].astype(np.uint8)
        else:
            rgb = palette_grid(values, low, high)
        image = Image.fromarray(rgb[::-1]).resize((size, size), Image.Resampling.NEAREST)
        canvas.paste(image, (x, y))
        draw.rectangle((x, y, x+size, y+size), outline=FRAME, width=1)
        bar_km = 50 if axis[-1] * 2 >= 125 else 20
        bar_pixels = bar_km * size / ((axis[-1] - axis[0]) * len(axis) / (len(axis)-1))
        draw.line((x+18, y+size-23, x+18+bar_pixels, y+size-23), fill="white", width=3)
        draw.text((x+18, y+size-48), f"{bar_km} km", font=font(17), fill="white",
                  stroke_width=2, stroke_fill=INK)
        draw.text((x, y+size+21), detail, font=font(19), fill=SECONDARY, anchor="lm")

    legend_y = top + 2 * step_y - 6
    legend = palette_grid(np.repeat(np.linspace(low, high, 760)[None, :], 16, axis=0), low, high)
    canvas.paste(Image.fromarray(legend), (left, legend_y))
    draw.rectangle((left, legend_y, left+759, legend_y+16), outline=FRAME)
    for value in np.linspace(low, high, 6):
        x = left + (value - low) / (high - low) * 759
        draw.line((x, legend_y+16, x, legend_y+22), fill=FRAME, width=1)
        draw.text((x, legend_y+27), f"{value:.0f}", font=font(17), fill=INK, anchor="mt")
    draw.text((left+785, legend_y+8), unit_label, font=font(19), fill=INK, anchor="lm")
    draw.text((left, legend_y+58),
              "暗色空区表示该面板未赋值。显示网格比足迹细，不能视作仪器分辨率。" if chinese
              else "Dark gaps are unassigned. Grid spacing is finer than the instrument footprint.",
              font=font(17), fill=SECONDARY)
    draw.text((width/2, height-17), DISCLAIMER, font=font(13), fill=SECONDARY, anchor="mm")
    canvas.save(path)


NATIVE_RANGE = (100, 320)
LOW_RANGES = {10: (100, 315), 37: (125, 300)}
LOW_TICKS = {10: (100, 125, 150, 175, 200, 225, 250, 275, 300),
             37: (125, 150, 180, 200, 220, 240, 260, 280, 300)}
LOW_PALETTES = {
    10: (
        (100, (0, 0, 168)), (115, (0, 0, 168)), (159.99, (0, 210, 253)),
        (160, (1, 202, 0)), (184.99, (127, 224, 0)), (185, (255, 253, 0)),
        (202.99, (255, 240, 0)), (203, (254, 2, 1)), (234.99, (166, 92, 22)),
        (235, (171, 105, 211)), (265, (252, 252, 252)), (290, (135, 152, 182)),
        (315, (5, 21, 55)),
    ),
    37: (
        (125, (253, 254, 232)), (150, (205, 139, 190)), (180, (147, 1, 144)),
        (195, (7, 124, 255)), (210, (56, 182, 254)), (220, (117, 249, 249)),
        (230, (116, 255, 136)), (240, (255, 253, 118)), (260, (253, 125, 2)),
        (279.99, (128, 4, 4)), (280, (195, 195, 195)), (300, (0, 0, 0)),
    ),
}
EXPOSED_RANGE = (220, 285)
# Resolve warm ocean and rain-band contrast near the blue end of the PCT scale.
EXPOSED_PALETTE = (
    (220, (27, 39, 85)), (245, (36, 97, 161)), (260, (42, 174, 189)),
    (270, (160, 224, 174)), (275, (255, 226, 121)), (280, (241, 113, 57)),
    (285, (149, 29, 67)),
)
# Approximate the Milton reference colorbar. Closely spaced anchors preserve its hard breaks.
NATIVE_PALETTE = (
    (100, (7, 24, 65)), (125, (119, 132, 155)), (150, (250, 249, 253)),
    (160, (221, 199, 243)), (179.99, (164, 101, 222)),
    (180, (152, 93, 26)), (200, (211, 45, 12)), (211.99, (254, 8, 4)),
    (212, (232, 194, 0)), (227.99, (245, 241, 0)),
    (228, (138, 226, 0)), (252.99, (20, 178, 0)),
    (253, (1, 209, 236)), (270, (3, 98, 205)), (280, (15, 16, 184)),
    (320, (8, 10, 118)),
)


def native_colors(values, scale, palette=NATIVE_PALETTE):
    anchors, colors = zip(*palette)
    values = np.clip(values, *scale)
    return np.stack([np.interp(values, anchors, channel) for channel in zip(*colors)],
                    axis=-1).round().astype(np.uint8)


COLOR37_STATES = ((220, 165), (278, 270), (262, 255), (220, 215))


def color37_rgb(v, h):
    """NRL 37 GHz Color, with the fixed 37 GHz PCT coefficient."""
    v, h = np.asarray(v, dtype=float), np.asarray(h, dtype=float)
    pct = 2.18 * v - 1.18 * h
    rgb = np.stack(((280 - pct) / 20, (v - 160) / 140, (h - 180) / 130), axis=-1)
    return np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def color37_track(position):
    """Interpolate V and H from ocean (0) to deep convection (3)."""
    return tuple(np.interp(position, range(4), values) for values in zip(*COLOR37_STATES))


def native_extent(width, size=None):
    """Return map spans in km. A scalar width always specifies the horizontal span."""
    aspect = 1.0 if size is None or np.isscalar(size) else size[1] / size[0]
    if np.isscalar(width):
        return width, width * aspect
    width_x, width_y = width
    if size is not None and not math.isclose(width_y, width_x * aspect):
        raise ValueError("Native map spans must give equal km per pixel on both axes.")
    return width_x, width_y


def native_samples(swath, width, spacing_matched, instrument=None, size=None):
    """Use each native scan's tangent and keep its own brightness and geometry."""
    width_x, width_y = native_extent(width, size)
    gap = instrument.sample_gap if instrument else 7.5
    along_km, across_km = instrument.footprint if instrument else (TANGENT_FWHM_KM, NORMAL_FWHM_KM)
    tx, ty = tangent(swath.x, swath.y, max(12, gap))
    half_width = along_km / 2
    left = np.full_like(swath.x, half_width)
    right = left.copy()
    if spacing_matched:
        dx, dy = np.diff(swath.x, axis=1), np.diff(swath.y, axis=1)
        distance = np.hypot(dx, dy)
        neighbors = np.isfinite(swath.tb[:, :-1]) & np.isfinite(swath.tb[:, 1:])
        adjacent = neighbors & (distance > 0) & (distance <= gap)
        cx = np.divide(dx, distance, out=np.zeros_like(distance), where=adjacent)
        cy = np.divide(dy, distance, out=np.zeros_like(distance), where=adjacent)
        tx0, tx1 = tx[:, :-1], tx[:, 1:]
        ty0, ty1 = ty[:, :-1], ty[:, 1:]
        turn = np.maximum.reduce((abs(tx0 * ty1 - ty0 * tx1),
                                  abs(tx0 * cy - ty0 * cx), abs(tx1 * cy - ty1 * cx)))
        # Overlap the outside of bends so beam distance decides the shared edge.
        extra = np.where(adjacent & (turn > 1e-6), (across_km / 2) * turn * 1.25 + 0.05 * distance, 0.0)
        shared = np.where(adjacent, distance / 2 + extra, half_width)
        left[:, 1:] = shared
        right[:, :-1] = shared
    margin = max(5, math.hypot(max(half_width, gap / 2) if spacing_matched else half_width, across_km / 2))
    visible = ((abs(swath.x) <= width_x / 2 + margin) & (abs(swath.y) <= width_y / 2 + margin)
               & np.isfinite(swath.tb) & np.isfinite(tx) & np.isfinite(ty))
    return np.column_stack([field[visible] for field in
                            (swath.x, swath.y, tx, ty, swath.tb, left, right)])


def draw_native_blocks(samples, width, size, instrument=None):
    """Assign an overlapping pixel to the nearest footprint in beam coordinates."""
    plot_w, plot_h = (size, size) if np.isscalar(size) else size
    width_x, width_y = native_extent(width, size)
    owner = np.full((plot_h, plot_w), -1, dtype=np.int32)
    distance = np.full(owner.shape, np.inf, dtype=np.float32)
    step = width_x / plot_w
    cols = -width_x / 2 + (np.arange(plot_w) + 0.5) * step
    rows = -width_y / 2 + (np.arange(plot_h) + 0.5) * step
    along_km, across_km = instrument.footprint if instrument else (TANGENT_FWHM_KM, NORMAL_FWHM_KM)
    half_length = across_km / 2

    for idx, (x, y, tx, ty, _tb, left, right) in enumerate(samples):
        radius = math.hypot(max(left, right), half_length)
        a, b = np.searchsorted(cols, (x - radius, x + radius))
        c, d = np.searchsorted(rows, (-y - radius, -y + radius))
        dx, dy = cols[None, a:b] - x, -rows[c:d, None] - y
        along = dx * tx + dy * ty
        across = -dx * ty + dy * tx
        q = (along / (along_km / 2)) ** 2 + (across / half_length) ** 2
        section = distance[c:d, a:b]
        better = (along >= -left) & (along < right) & (abs(across) <= half_length) & (q < section)
        section[better] = q[better]
        owner[c:d, a:b][better] = idx
    return owner


def sample_spacing(swaths, max_gap):
    """Median native steps along both axes, using valid pairs for 37COLOR."""
    steps = []
    for axis in (1, 0):
        distances = []
        for s in swaths:
            step = np.hypot(np.diff(s.x, axis=axis), np.diff(s.y, axis=axis))
            if s.tb_h is not None:
                valid = np.isfinite(s.tb) & np.isfinite(s.tb_h)
                step = step[(valid[:, 1:] & valid[:, :-1]) if axis else (valid[1:] & valid[:-1])]
            distances.append(step.ravel())
        distances = np.concatenate(distances)
        valid = distances[(distances > 0) & (distances <= max_gap)]
        steps.append(float(np.median(valid)) if valid.size else None)
    along, across = steps
    if not (along or across):
        raise ValueError("缺少相邻有效定位点，无法估算低频网格间距。")
    return along or across, across or along


def scan_cells(swath, extent, max_gap=30.0):
    """Return visible centers, TB and four corners from the two native scan axes."""
    x, y, tb = swath.x, swath.y, swath.tb
    valid = np.isfinite(tb)
    if swath.tb_h is not None:
        valid &= np.isfinite(swath.tb_h)
    rows, cols = np.nonzero((abs(x) <= extent[0]/2 + max_gap)
                            & (abs(y) <= extent[1]/2 + max_gap) & valid)
    centers = np.column_stack((x[rows, cols], y[rows, cols]))

    def offset(dr, dc):
        i = np.clip(rows + dr, 0, x.shape[0]-1)
        j = np.clip(cols + dc, 0, x.shape[1]-1)
        return np.column_stack((x[i, j], y[i, j])) - centers

    def adjacent(delta):
        length = np.hypot(*delta.T)
        return (length > 0) & (length <= max_gap)

    def sides(dr, dc):
        # At edges extrapolate from the other side, never across a scan break.
        before, after = offset(-dr, -dc), offset(dr, dc)
        a, b = adjacent(before), adjacent(after)
        before = np.where(a[:, None], before, np.where(b[:, None], -after, 0))
        after = np.where(b[:, None], after, -before)
        return {-1: (before, a), 1: (after, b)}

    along, across = sides(0, 1), sides(1, 0)
    corners = []
    for dr, dc in ((-1, -1), (-1, 1), (1, 1), (1, -1)):
        u, has_u = along[dc]
        v, has_v = across[dr]
        # A lone scan has no row spacing. Use the perpendicular sample step.
        v = np.where((v == 0).all(axis=1)[:, None], dr*dc*np.column_stack((-u[:, 1], u[:, 0])), v)
        u = np.where((u == 0).all(axis=1)[:, None], dr*dc*np.column_stack((v[:, 1], -v[:, 0])), u)
        diagonal = offset(dr, dc)
        shared = has_u & has_v & adjacent(diagonal-u) & adjacent(diagonal-v)
        # All four neighboring cells agree on the mean of their four centers.
        diagonal = np.where(shared[:, None], diagonal, u+v)
        corners.append(centers + (u + v + diagonal)/4)
    values = tb[rows, cols]
    if swath.tb_h is not None:
        values = np.column_stack((values, swath.tb_h[rows, cols]))
    return centers, values, np.stack(corners, axis=1)


def draw_scan_cells(swaths, extent, size):
    """Rasterize native quadrilaterals, resolving overlaps by nearest center."""
    cells = [scan_cells(s, extent) for s in swaths]
    centers, values, corners = (np.concatenate(parts) for parts in zip(*cells))
    w, h = size
    step = extent[0] / w
    owner = np.full(h*w, len(values), dtype=np.int32)
    best = np.full(h*w, np.inf)
    xs = (np.arange(w) + .5 - w/2)*step
    ys = (np.arange(h) + .5 - h/2)*step
    # Slight overlap at curved and extrapolated edges avoids subpixel cracks.
    corners = centers[:, None] + 1.01*(corners - centers[:, None])
    left, bottom = corners.min(axis=1).T
    right, top = corners.max(axis=1).T
    a, b = np.searchsorted(xs, (left, right))
    c, d = np.searchsorted(ys, (-top, -bottom))
    edges = np.roll(corners, -1, axis=1) - corners
    # A fully isolated sample has four zero edges and locates just one pixel.
    isolated = (left == right) & (bottom == top)
    x, y = centers[isolated].T
    col, row = np.floor(w/2 + x/step).astype(int), np.floor(h/2 - y/step).astype(int)
    a[isolated], b[isolated] = col.clip(0, w), (col+1).clip(0, w)
    c[isolated], d[isolated] = row.clip(0, h), (row+1).clip(0, h)

    # Batch equal-sized bounding boxes, keeping the cell axis contiguous.
    shape = (d-c)*(w+1) + (b-a)
    order = np.argsort(shape)
    keys, starts = np.unique(shape[order], return_index=True)
    for key, group in zip(keys, np.split(order, starts[1:])):
        height, width = divmod(key, w+1)
        if not height or not width:
            continue
        batch = max(1, 131072 // (height*width))
        for start in range(0, len(group), batch):
            idx = group[start:start+batch]
            cols = a[idx] + np.arange(width)[None, :, None]
            rows = c[idx] + np.arange(height)[:, None, None]
            px, py = xs[cols], -ys[rows]
            # Either winding is possible on ascending and descending passes.
            positive = np.ones((height, width, len(idx)), dtype=bool)
            negative = positive.copy()
            for edge in range(4):
                dx, dy = edges[idx, edge].T
                qx, qy = corners[idx, edge].T
                cross = dx*(py-qy) - dy*(px-qx)
                positive &= cross >= 0
                negative &= cross <= 0
            inside = positive | negative
            x, y = centers[idx].T
            distance = ((px-x)**2 + (py-y)**2)[inside]
            pixel = (rows*w + cols)[inside]
            candidates = np.broadcast_to(idx, inside.shape)[inside]
            # Reducing twice preserves the first sample on exact distance ties,
            # even for overlapping horns processed in different shape groups.
            owner[pixel[distance < best[pixel]]] = len(values)
            np.minimum.at(best, pixel, distance)
            nearest = distance == best[pixel]
            np.minimum.at(owner, pixel[nearest], candidates[nearest])
    owner[owner == len(values)] = -1
    return values, owner.reshape(h, w)


def degree_label(value, longitude):
    if longitude:
        value = (value + 180) % 360 - 180
    degrees = round(abs(value), 4)
    if not degrees:
        return "0°"
    hemisphere = ("W" if value < 0 else "E") if longitude else ("S" if value < 0 else "N")
    return f"{degrees:g}°{hemisphere}"


def tick_degrees(center, span):
    intervals = np.array([0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 20, 40, 60])
    ideal = 2 * span / 6
    step = intervals[np.argmin(abs(np.log(intervals / ideal)))]
    start = math.ceil((center - span) / step - 1e-9)
    stop = math.floor((center + span) / step + 1e-9)
    return np.arange(start, stop + 1) * step


def draw_geo_grid(plot, width, center, *, color_coverage=None):
    """Draw graticules in the same projection used for the samples."""
    plot_w, plot_h = plot.size
    width_x, width_y = native_extent(width, plot.size)
    latitude, longitude = center
    lat_pad = math.degrees(width_y / (2 * EARTH_KM)) * 1.25
    lon_pad = min(179, math.degrees(width_x / (2 * EARTH_KM)) * 1.25
                  / max(0.15, math.cos(math.radians(latitude))))
    bounds_lat = np.clip([latitude - lat_pad, latitude + lat_pad], -90, 90)
    lats, lons = np.linspace(*bounds_lat, 97), np.linspace(longitude - lon_pad, longitude + lon_pad, 97)
    overlay = Image.new("RGBA", plot.size)
    grid = ImageDraw.Draw(overlay)
    ink = (222, 228, 234, 150) if color_coverage is not None else (100, 100, 100, 135)
    labels = []
    for is_lon, values in [(True, tick_degrees(longitude, lon_pad)), (False, tick_degrees(latitude, lat_pad))]:
        for value in values:
            if not is_lon and not -90 < value < 90:
                continue
            x, y = (local_xy(lats, np.full_like(lats, value), *center) if is_lon else
                    local_xy(np.full_like(lons, value), lons, *center))
            px, py = plot_w * (0.5 + x / width_x), plot_h * (0.5 - y / width_y)
            edge, along, at, limit = (py, px, plot_h - 1, plot_w) if is_lon else (px, py, 0, plot_h)
            matches = np.flatnonzero((edge[:-1] - at) * (edge[1:] - at) <= 0)
            if matches.size:
                idx = matches[0]
                if edge[idx] != edge[idx + 1]:
                    pos = along[idx] + (along[idx + 1] - along[idx]) * (at - edge[idx]) / (edge[idx + 1] - edge[idx])
                    if 7 <= pos <= limit - 7:
                        labels.append((is_lon, float(pos), degree_label(value, is_lon)))
            distance = np.r_[0, np.cumsum(np.hypot(np.diff(px), np.diff(py)))]
            # Pillow includes both endpoints and clips each dash to the overlay.
            dashes = np.arange(0, distance[-1], 10)[:, None] + [0, 5]
            for xs, ys in zip(np.interp(dashes, distance, px), np.interp(dashes, distance, py)):
                grid.line((xs[0], ys[0], xs[1], ys[1]), fill=ink)
    alpha = overlay.getchannel("A")
    if color_coverage is not None:
        alpha.paste(0, mask=Image.fromarray(~color_coverage))
    plot.paste(overlay, mask=alpha)
    return labels


def chart_font(text, size, bold=False):
    """Prefer proportional Latin glyphs for native chart text, including degrees."""
    if os.environ.get("ZHUIFENG_FONT") or not all(ord(c) < 128 or c == "°" for c in text):
        return font(size, bold)

    if sys.platform == "darwin":
        arial = "Arial Bold.ttf" if bold else "Arial.ttf"
        candidates = [("/System/Library/Fonts/Helvetica.ttc", int(bold)),
                      (f"/System/Library/Fonts/Supplemental/{arial}", 0)]
    elif sys.platform == "win32":
        folder = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        names = ("arialbd.ttf", "segoeuib.ttf") if bold else ("arial.ttf", "segoeui.ttf")
        candidates = [(str(folder / name), 0) for name in names]
    else:
        root = Path("/usr/share/fonts/truetype")
        dejavu = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        liberation = "LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf"
        candidates = [(str(root / "dejavu" / dejavu), 0), (liberation, 0)]
    for name, index in candidates:
        try:
            face = ImageFont.truetype(name, size, index=index)
            # Some Helvetica versions load but fail to measure glyphs at 7 px.
            face.getbbox(text)
            return face
        except OSError:
            continue
    return font(size, bold)


def add_native_labels(plot, owner, samples, width, colors, cutoff):
    if cutoff is None:
        return 0
    plot_w, plot_h = plot.size
    width_x, width_y = native_extent(width, plot.size)
    draw = ImageDraw.Draw(plot)
    # A box diagonal smaller than the sample spacing fits at any scan angle.
    fonts = []
    for size in range(20, 6, -1):
        face = chart_font("888", size)
        x0, y0, x1, y1 = face.getbbox("888")
        fonts.append((math.hypot(x1 - x0, y1 - y0), face))
    occupied = np.zeros(owner.shape, dtype=bool)
    count = 0
    for idx in np.argsort(samples[:, 4], kind="stable"):
        x, y, _tx, _ty, value, left, right = samples[idx]
        if value > cutoff:
            break
        px, py = int((0.5 + x / width_x) * plot_w), int((0.5 - y / width_y) * plot_h)
        if not (0 <= px < plot_w and 0 <= py < plot_h) or owner[py, px] != idx:
            continue
        spacing = 2 * max(left, right) * plot_w / width_x
        label = f"{round(value):.0f}"
        for diagonal, face in fonts:
            if diagonal > spacing and face.size > 7:
                continue
            x0, y0, x1, y1 = draw.textbbox((px, py), label, font=face, anchor="mm")
            if x0 < 1 or y0 < 1 or x1 >= plot_w or y1 >= plot_h:
                continue
            area = occupied[y0:y1, x0:x1]
            if area.any():
                continue
            luma = float(np.dot(colors[idx], (0.2126, 0.7152, 0.0722)))
            draw.text((px, py), label, font=face, anchor="mm",
                      fill="#ffffff" if luma < 65 and int(np.max(colors[idx])) < 140 else "#101014")
            area[:] = True
            count += 1
            break
    return count


def smooth_scan_tb(values, owner, sigma_px):
    """Filter brightness and coverage identically, keeping missing pixels empty."""
    covered = owner >= 0
    tb = np.zeros(owner.shape, dtype=float)
    tb[covered] = values[owner[covered]]
    radius = math.ceil(3 * sigma_px)
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma_px)**2)
    kernel /= kernel.sum()

    def blur(field):
        padded = np.pad(field, ((0, 0), (radius, radius)))
        horizontal = sliding_window_view(padded, kernel.size, axis=1) @ kernel
        padded = np.pad(horizontal, ((radius, radius), (0, 0)))
        return sliding_window_view(padded, kernel.size, axis=0) @ kernel

    np.divide(blur(tb), blur(covered.astype(float)), out=tb, where=covered)
    return tb


def color37_sigma_km(swaths):
    try:
        spacing = sample_spacing(swaths, 30.0)
    except ValueError:  # Isolated samples have no measurable spacing.
        return 4.5
    return min(12.0, max(3.5, 0.45 * max(spacing)))


def color37_pixels(values, owner, sigma_px):
    covered = owner >= 0
    if sigma_px is None:
        rgb = np.full((*owner.shape, 3), 255, dtype=np.uint8)
        rgb[covered] = color37_rgb(*values.T)[owner[covered]]
    else:
        v, h = (smooth_scan_tb(tb, owner, sigma_px)[covered] for tb in values.T)
        rgb = np.full((*owner.shape, 3), (232, 236, 242), dtype=np.uint8)
        rgb[covered] = color37_rgb(v, h)
    return rgb


def native_legend(args, palette, height):
    if args.channel == "COLOR":
        labels = ("海面", "暖雨", "层云", "深对流") if args.zh else ("Ocean", "Rain", "Strat.", "Ice")
        rows = np.rint(np.linspace(height - 1, 0, 4)).astype(int)
        positions = np.interp(np.arange(height), rows[::-1], [3, 2, 1, 0])
        legend = color37_rgb(*color37_track(positions))
        return legend, list(zip(rows, labels)), "NRL 37 GHz Color (PCT / V / H)"

    low, high = args.range
    legend = native_colors(np.linspace(high, low, height), args.range, palette)
    if args.band in LOW_BANDS and (low, high) == LOW_RANGES[args.band]:
        color_ticks = LOW_TICKS[args.band]
    elif args.exposed:
        color_ticks = [value for value, _ in palette]
    elif (low, high) == NATIVE_RANGE:
        color_ticks = np.arange(low, high, 25)
    elif 60 <= high - low <= 220:
        color_ticks = np.arange(math.ceil(low / 20) * 20, high + 0.01, 20)
    else:
        color_ticks = np.linspace(low, high, 5)
    ticks = [(round((height - 1) * (high - value) / (high - low)), f"{value:g}") for value in color_ticks]
    return legend, ticks, "Brightness Temperature (K)"


def render_native(swaths, width, center, path, annotation, args, instrument=None):
    size = (990, 860)
    plot_w, plot_h = size
    plot_x, plot_y = 88, 52
    right, bottom = plot_x + plot_w - 1, plot_y + plot_h - 1
    extent = native_extent(width, size)
    low_band = args.band in LOW_BANDS
    color = args.channel == "COLOR"
    profile = instrument or INSTRUMENTS["amsr2"]
    if color or args.panorama or (low_band and args.tile_width == "sample"):
        values, owner = draw_scan_cells(swaths, extent, size)
    else:
        samples = np.concatenate([native_samples(s, extent, args.tile_width == "sample", instrument)
                                  for s in swaths])
        owner = draw_native_blocks(samples, extent, size, instrument)
        values = samples[:, 4]
    covered = owner >= 0
    if not np.any(covered):
        raise ValueError("No usable native sample intersects this map. Check the center and swath.")
    palette = LOW_PALETTES.get(args.band, EXPOSED_PALETTE if args.exposed else NATIVE_PALETTE)
    if color:
        sigma_px = color37_sigma_km(swaths) / (extent[0] / plot_w) if args.smooth else None
        rgb = color37_pixels(values, owner, sigma_px)
    elif args.smooth:
        sigma_km = max(2.0, 0.35 * max(profile.footprint))
        tb = smooth_scan_tb(values, owner, sigma_km / (extent[0] / plot_w))
        rgb = np.full((*owner.shape, 3), (232, 236, 242), dtype=np.uint8)
        rgb[covered] = native_colors(tb[covered], args.range, palette)
    else:
        colors = native_colors(values, args.range, palette)
        rgb = np.full((*owner.shape, 3), 255, dtype=np.uint8)
        rgb[covered] = colors[owner[covered]]
    plot = Image.fromarray(rgb)
    ticks = draw_geo_grid(plot, extent, center, color_coverage=covered if color else None)
    cutoff = None if args.no_labels else args.label_max
    count = 0
    if not low_band and not args.panorama:
        count = add_native_labels(plot, owner, samples, extent, colors, cutoff)

    page = Image.new("RGB", (1200, 960), "white")
    page.paste(plot, (plot_x, plot_y))
    draw = ImageDraw.Draw(page)
    horn_pair = "".join(s.horn for s in swaths) if not low_band and profile.key in ("amsr2", "amsr3") else ""
    band = profile.band(args.channel)
    title = " ".join(filter(None, (profile.title, horn_pair, band)))
    if args.demo:
        title = "模拟眼墙  /  双极化合成" if color else "模拟眼墙  /  原始扫描色块"
        if low_band:
            title += "  " + band
    if annotation:
        title += "  " + " ".join(annotation.splitlines())
    if args.band == 10:
        title += f"  Tmax={values[owner[covered]].max():.1f}K"
    title_font = chart_font(title, 28)
    while title_font.getlength(title) > plot_w and title_font.size > 1:
        title_font = chart_font(title, title_font.size - 1)
    draw.text((plot_x + plot_w / 2, plot_y - 10), title, font=title_font, fill="black", anchor="mb")
    draw.rectangle((plot_x, plot_y, right, bottom), outline="black")
    tick_font = chart_font("0°N", 18)
    for is_lon, pos, label in ticks:
        if is_lon:
            x = plot_x + round(pos)
            draw.line((x, bottom, x, bottom + 6), fill="black")
            draw.text((x, bottom + 11), label, font=tick_font, fill="black", anchor="mt")
        else:
            y = plot_y + round(pos)
            draw.line((plot_x - 6, y, plot_x, y), fill="black")
            draw.text((plot_x - 10, y), label, font=tick_font, fill="black", anchor="rm")

    legend_x, legend_w = right + 17, 26
    legend_right = legend_x + legend_w - 1
    legend, color_ticks, axis_title = native_legend(args, palette, plot_h)
    page.paste(Image.fromarray(np.repeat(legend[:, None, :], legend_w, axis=1)), (legend_x, plot_y))
    draw.rectangle((legend_x, plot_y, legend_right, bottom), outline="black")
    if color:
        tick_font = chart_font("深对流" if args.zh else "Ocean", 15)
    for offset, label in color_ticks:
        y = plot_y + int(offset)
        draw.line((legend_right, y, legend_right + 6, y), fill="black")
        draw.text((legend_right + 10, y), label, font=tick_font, fill="black", anchor="lm")
    axis_font = chart_font(axis_title, 22)
    x0, y0, x1, y1 = axis_font.getbbox(axis_title)
    mask = Image.new("L", (x1 - x0, y1 - y0))
    ImageDraw.Draw(mask).text((-x0, -y0), axis_title, font=axis_font, fill=255)
    mask = mask.transpose(Image.Transpose.ROTATE_90)
    page.paste("black", (1181 - mask.width // 2, plot_y + (plot_h - mask.height) // 2), mask)
    page.save(path, dpi=(160, 160))
    return {"native_samples": int(np.unique(owner[covered]).size), "value_labels": count}


def exposed_core(scene, center):
    """Check observed, unsmoothed dual-pol samples at the actual plot center."""
    samples = []
    for horn in scene.horns.values():
        lat, lon = horn["lat"], horn["lon"]
        ok = (abs(lat-center[0]) <= 1.5) & (abs(lat) <= 90) & (lon >= -180) & (lon <= 360)
        ok &= horn.get("valid", True) & np.isfinite(horn["V"]) & np.isfinite(horn["H"])
        x, y = local_xy(lat[ok], lon[ok], *center)
        near = np.hypot(x, y) <= 150
        samples.append(np.array([x[near], y[near], horn["V"][ok][near], horn["H"][ok][near]]))
    x, y, v, h = np.concatenate(samples, axis=1)
    core = np.hypot(x, y) <= 50
    quadrants = 2*(x[core] >= 0) + (y[core] >= 0)
    if core.sum() < 12 or np.unique(quadrants).size < 3:
        return False
    pct = v + .818*(v-h)
    # Reject uniform scenes, warm land and deep scattering over the center.
    return bool(np.mean(v-h >= 7) >= .05 and np.ptp(np.percentile(h, [10, 90])) >= 5
                and np.mean(pct[core] < 240) < .10 and np.median(pct[core]) >= 255)


def same_orbit_pct(paths, sensor):
    """Only the high-frequency scene (including its own low_horns) can drive a fix."""
    try:
        if any(p.suffix.lower() == ".npz" for p in paths):
            # The NPZ schema has one H/V pair. It belongs to the selected display band.
            raise ValueError("单频 NPZ 未提供独立的高频通道")
        return concat_scenes([read_scene(p, "PCT", sensor, band=89) for p in paths])
    except (KeyError, ValueError) as error:
        print(f"无法读取同轨 89/91 GHz 双极化亮温，已跳过自动定心（{error}）。", file=sys.stderr)
        return None


SENSOR_TAGS = {
    "amsr2": "AMSR2",
    "amsr3": "AMSR3",
    "gmi": "GMI",
    "mwi": "MWI",
    "ssmis": "SSMIS",
    "f16": "SSMIS-F16",
    "f17": "SSMIS-F17",
    "f18": "SSMIS-F18",
}


def sanitize_storm_slug(name):
    text = re.sub(r'[\\/:*?"<>|\x00-\x1f\x7f]+', "-", (name or "").strip())
    text = re.sub(r"\s+", "-", text)
    text = re.sub(r"-+", "-", text).strip("._-")
    return "" if text in ("", ".", "..") else text


def parse_utc_timestamp(value):
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    iso = text[:-4].strip() if text.upper().endswith(" UTC") else text
    if iso.endswith("Z"):
        iso = iso[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def filename_utc_timestamp(path):
    if path is None:
        return None
    match = re.search(
        r"(?<!\d)(20\d{2}|19\d{2})[-_]?([01]\d)[-_]?([0-3]\d)[T_\s-]?S?([0-2]\d):?([0-5]\d)(?::?[0-5]\d)?(?!\d)",
        path.name,
        re.IGNORECASE,
    )
    if not match:
        return None
    try:
        return datetime(*map(int, match.groups()), tzinfo=timezone.utc)
    except ValueError:
        return None


def closest_scan_utc(scene, center):
    if scene is None or center is None:
        return None
    center_lat, center_lon = center
    best = None
    for fields in scene.horns.values():
        times = fields.get("scan_utc")
        lat, lon = fields.get("lat"), fields.get("lon")
        if times is None or lat is None or lon is None or lat.ndim < 1:
            continue
        x, y = local_xy(lat, lon, center_lat, center_lon)
        dist = np.hypot(x, y)
        mask = np.isfinite(dist) & ~np.isnat(times)[:, None] if dist.ndim == 2 else np.isfinite(dist) & ~np.isnat(times)
        if "valid" in fields and fields["valid"].shape == dist.shape:
            mask &= fields["valid"]
        for key in ("H", "V"):
            if key in fields and fields[key].shape == dist.shape:
                mask &= np.isfinite(fields[key])
        if not np.any(mask):
            continue
        masked_dist = np.where(mask, dist, np.inf)
        idx = np.unravel_index(int(np.argmin(masked_dist)), masked_dist.shape)
        row_dist = float(masked_dist[idx])
        stamp = times[idx[0]]
        if np.isnat(stamp):
            continue
        if best is None or row_dist < best[0]:
            best = (row_dist, stamp)
    if best is None:
        return None
    return parse_utc_timestamp(np.datetime_as_string(best[1], unit="m") + "Z")


def observation_utc_text(args, scene, center, nrt_overpass=None):
    if args.demo:
        return "模拟", "模拟"
    if nrt_overpass:
        dt = parse_utc_timestamp(nrt_overpass)
        return (dt.strftime("%Y%m%d_%H%MZ") if dt else ""), nrt_overpass
    dt = closest_scan_utc(scene, center) or parse_utc_timestamp(scene.time_utc if scene else None)
    if dt is None:
        dt = filename_utc_timestamp(args.input)
    if dt is None:
        return "", ""
    return dt.strftime("%Y%m%d_%H%MZ"), dt.strftime("%Y-%m-%d %H:%M UTC")


def resolve_output_path(args, instrument, time_tag):
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        return args.out
    slug = sanitize_storm_slug(args.storm_name)
    if slug and time_tag:
        folder = args.out_dir / slug / time_tag
    elif slug:
        folder = args.out_dir / slug
    else:
        folder = args.out_dir
    folder.mkdir(parents=True, exist_ok=True)
    band_pol = instrument.band(args.channel)
    sensor_tag = SENSOR_TAGS.get(instrument.key, instrument.key.upper())
    if args.layout == "comparison":
        layout_tag = "四联"
    elif args.layout == "native" and args.band not in LOW_BANDS and args.width_km >= 350:
        layout_tag = "全景"
    else:
        layout_tag = ""
    stem = "_".join(part for part in (slug, time_tag, band_pol, sensor_tag, layout_tag) if part)
    path = folder / f"{stem}.png"
    index = 2
    while path.exists():
        path = folder / f"{stem}_{index}.png"
        index += 1
    return path


def configure_chart(parser, args):
    aliases = {"10H": 10, "37H": 37, "36H": 37}
    if args.channel in aliases:
        args.band, args.channel = aliases[args.channel], "H"
    elif args.channel in ("37COLOR", "36COLOR"):
        args.band, args.channel = 37, "COLOR"
    color = args.channel == "COLOR"
    if color and args.band != 37:
        parser.error("COLOR 仅支持 37 GHz，请使用 --channel 37COLOR 或 --band 37 --channel COLOR。")
    low_band = args.band in LOW_BANDS
    args.layout = args.layout or ("comparison" if args.demo and not low_band else "native")
    native = args.layout == "native"
    if args.smooth is True and ((low_band and not color) or not native):
        parser.error("--smooth 仅支持 89/91 GHz 单幅图和 37COLOR 单幅图。")
    if low_band:
        if args.channel not in (None, "H", "COLOR"):
            parser.error("10 GHz 仅支持 H 极化，37 GHz 仅支持 H 极化或 37COLOR。")
        if args.layout == "comparison":
            parser.error("10 / 37 GHz 仅支持 native 单幅版式。")
        args.channel, args.no_labels = args.channel or "H", True
        if args.width_km is None:
            args.width_km = 600 if args.band == 10 else 500
        if color:
            args.range = None
        elif args.range is None:
            args.range = LOW_RANGES[args.band]
    online = args.nrt or bool(args.storm)
    adaptive = (not low_band and online and args.channel is None
                and args.width_km in (None, 120) and not args.smooth and args.range is None)
    args.exposed = False
    args.channel = args.channel or ("PCT" if online else "H")
    if args.width_km is None:
        args.width_km = (160 if online else 100) if native else 200
    args.panorama = (native and not low_band and not args.demo
                     and (args.smooth is True or args.width_km >= 350))
    args.smooth = (color or args.panorama) and args.smooth is not False
    if args.range is None and not color:
        args.range = NATIVE_RANGE if native else (155, 280)
    if not (math.isfinite(args.step_km) and 0.25 <= args.step_km <= 10
            and math.isfinite(args.width_km) and 20 <= args.width_km <= 1400):
        parser.error("Choose a width of 20–1400 km and a grid step of 0.25–10 km.")
    if not color and (not all(map(math.isfinite, args.range)) or args.range[0] >= args.range[1]):
        parser.error("The plot range must be finite and increasing.")
    if not all(map(math.isfinite, (args.pct_theta, args.label_max))):
        parser.error("The PCT coefficient and annotation threshold must be finite.")
    if args.center is not None and not (-90 <= args.center[0] <= 90 and -180 <= args.center[1] <= 180):
        parser.error("--center latitude must be within ±90 and longitude within ±180 degrees.")
    return adaptive


def fetch_scene(args, channel, storm_options):
    track_time = None
    result = fetch_overpass(args.center, utc=args.utc, sensor=args.sensor,
                            window_hours=args.lookback_hours, width_km=args.width_km,
                            channel=channel, cache=args.cache, band=args.band, **storm_options)
    if args.storm:
        track_time = parse_utc_timestamp(result.overpass_utc)
        if track_time is not None and track_time != parse_utc_timestamp(args.utc):
            args.center = track_center(storm_options["track"], track_time)
    if not args.label:
        args.label = "  /  ".join(filter(None, [args.storm_name, result.overpass_utc]))
    return result, track_time


def write_chart(args, scene, instrument, swaths, center, center_source, fix, source, result, observation):
    native = args.layout == "native"
    low_band = args.band in LOW_BANDS
    color = args.channel == "COLOR"
    online = result is not None
    band = instrument.band(args.channel)
    time_tag, obs_label = observation
    if not online and not args.label and args.storm_name:
        args.label = "  /  ".join(filter(None, [args.storm_name, obs_label]))
    out_path = resolve_output_path(args, instrument, time_tag)
    if center_source == "scan_midpoint" and fix is not None:
        print("整轨未检出达标热带气旋结构，已按扫描带中部出图", file=sys.stderr)
    elif center_source == "scan_midpoint":
        print("文件未带风暴中心，已按扫描带中部出图。完整轨道可用 --center 指定风暴附近。"
              if args.zh else "No storm center in the file. Using the scan midpoint. Use --center to crop.",
              file=sys.stderr)
    stats = {
        "source": "synthetic" if args.demo else source,
        "center_latlon": None if args.demo else center,
        "center_source": center_source,
        "channel": "simulated TB" if args.demo and not color else args.channel,
        "pct_theta": args.pct_theta if not args.demo and args.channel == "PCT" else None,
        "layout": args.layout,
        "smooth": args.smooth,
        "width_km": args.width_km,
        "range": args.range,
        "sensor": instrument.key,
        "product": scene.product if scene else "simulation",
        "frequency_ghz": instrument.frequency,
        "band": band,
        "nominal_footprint_km": instrument.footprint,
        "source_time_utc": scene.time_utc if scene else None,
        "output_png": str(out_path),
    }
    if fix is not None:
        stats["mw_fix"] = asdict(fix)
    if low_band:
        if (args.tile_width == "nominal" and not color) or args.grid:
            spacing = sample_spacing(swaths, instrument.sample_gap)
            stats["sample_spacing_km"] = spacing
            instrument = replace(instrument, footprint=spacing)
    if online:
        stats.update(files=[p.name for p in result.paths], overpass_utc=result.overpass_utc,
                     distance_km=result.distance_km, exposed_display=args.exposed)
    if native:
        subtitle = args.label.strip()
        if args.demo and not subtitle:
            subtitle = "合成亮温场  /  模拟过境"
        stats.update(render_native(swaths, args.width_km, center, out_path, subtitle, args, instrument))
    return stats, out_path, instrument


def npz_display_band(path):
    # A single H/V pair must never be relabelled as several frequencies.
    with np.load(path, allow_pickle=False) as data:
        if "frequency_ghz" not in data:
            return 89
        freq = float(as_text(data["frequency_ghz"]))
    for band in (89, 91, 37, 10):
        if matches_frequency(freq, band):
            return 89 if band == 91 else band
    raise ValueError(f"NPZ 频率 {freq:g} GHz 不受支持。")


def can_reuse(scene, band, channel):
    if scene is None:
        return False
    freq = scene.instrument.frequency
    return (matches_frequency(freq, band) or (band == 89 and matches_frequency(freq, 91))) and all(
        all(pol in fields for pol in needed_channels(channel)) for fields in scene.horns.values())


def print_summary(outputs, skipped):
    print(json.dumps(dict(outputs=outputs, output_pngs=[s["output_png"] for s in outputs],
                          skipped=skipped), indent=2, ensure_ascii=False))


def run_specs(args, specs, charts, anchor, storm_options):
    result = scene = fix = observation = center_source = npz_band = None
    if args.nrt or args.storm:
        primary = next(c for c in charts if c.band == anchor)
        args.band, args.width_km = anchor, primary.width_km
        if args.overpass:
            storm_options["locked_specs"] = [(c.band, c.channel, c.width_km) for c in charts]
        result, when = fetch_scene(args, "PCT" if anchor == 89 else primary.channel, storm_options)
        # Keep only overpass metadata in result, so switching bands releases the old scene.
        scene, result.scene = result.scene, None
        paths, sensor = result.paths, scene.instrument.key
        source = getattr(result, "source", "PPS NRT")
        if args.storm:
            first, last = bounds(storm_options["track"])
            center_source = "track" if first <= when <= last else "track_endpoint"
    else:
        paths, sensor, source = [args.input], args.sensor, args.input.name
        if args.input.suffix.lower() == ".npz":
            npz_band = npz_display_band(args.input)

    center = args.center
    if args.auto_center and npz_band in (None, 89):
        from mw_center import find_mw_center
        if not can_reuse(scene, 89, "PCT"):
            scene = None
            try:
                scene = concat_scenes([read_scene(p, "PCT", sensor, band=89) for p in paths])
            except (KeyError, ValueError, OSError) as error:
                print(f"无法读取同轨高频 PCT，跳过自动定心（{error}）。", file=sys.stderr)
        if scene is not None:
            fix = find_mw_center(scene, center or scene.center,
                                 overpass_utc=result.overpass_utc if result else None,
                                 files=[p.name for p in paths])
            if fix.confidence != "low":
                center, center_source = fix.center, "mw_fix"

    outputs, skipped = [], []
    for spec, chart in zip(specs, charts):
        chart.label, chart.storm_name = args.label, args.storm_name
        swaths = None
        try:
            if npz_band is not None and chart.band != npz_band:
                raise ValueError(f"单频 NPZ 仅提供 {npz_band} GHz 波段。")
            if not can_reuse(scene, chart.band, chart.channel):
                scene = None
                scene = concat_scenes([read_scene(p, chart.channel, sensor, band=chart.band) for p in paths])
            swaths, center, origin = project_scene(
                scene.horns, scene.center, center, chart.channel, chart.pct_theta,
                keep_scan_gaps=chart.band in LOW_BANDS or chart.panorama)
            center_source = center_source or origin
            if observation is None:
                observation = observation_utc_text(args, scene, center, result.overpass_utc if result else None)
            stats, _, _ = write_chart(chart, scene, scene.instrument, swaths, center, center_source,
                                      fix, source, result, observation)
            outputs.append(stats)
        except (KeyError, ValueError, OSError) as error:
            skipped.append(dict(spec=str(spec), reason=str(error)))
            print(f"[跳过 {spec}] {error}", file=sys.stderr)
        finally:
            del swaths
    print_summary(outputs, skipped)
    if not outputs:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path,
                        help="brightness temperature swath (.nc, .h5[.gz], .npz, CLASS SDR .NS)")
    parser.add_argument("--sensor", type=sensor_key, default="auto",
                        choices=["auto", *INSTRUMENTS],
                        help="detect from data or select an instrument (WSF-M is an alias of MWI)")
    parser.add_argument("--demo", action="store_true", help="simulate a known eyewall and missing scans")
    parser.add_argument("--center", nargs=2, type=float, metavar=("LAT", "LON"),
                        help="override the automatic map center")
    parser.add_argument("--width-km", type=float)
    parser.add_argument("--smooth", action=argparse.BooleanOptionalAction, default=None,
                        help="89/91 GHz 实测单幅从 350 km 起默认平滑，37COLOR 单幅默认平滑")
    parser.add_argument("--step-km", type=float, default=1.0)
    parser.add_argument("--band", type=int, choices=(89, 91, 37, 10), default=89,
                        help="默认 89/91 GHz（按仪器识别），低频单幅支持 10H、37H 和 37COLOR")
    parser.add_argument("--channel", choices=["H", "V", "PCT", "10H", "37H", "36H",
                                              "COLOR", "37COLOR", "36COLOR"])
    parser.add_argument("--list-storms", action="store_true")
    parser.add_argument("--nrt", action="store_true")
    parser.add_argument("--storm", metavar="ID_OR_TRACK", help="历史气旋编号或路径文件，配合 --utc")
    parser.add_argument("--list-overpasses", action="store_true", help="列出路径范围和 TC PRIMED 过境，缺失时列出 PPS 候选")
    parser.add_argument("--overpass", metavar="NAME", help="用清单中的 TC PRIMED 或 PPS 1C 文件名及对应 --utc 锁定单轨")
    parser.add_argument("--auto-center", action=argparse.BooleanOptionalAction, default=False,
                        help="refine a supplied center or search the swath using PCT and H")
    parser.add_argument("--utc", default="latest")
    parser.add_argument("--lookback-hours", type=float, help="latest 回看 12 小时，指定 UTC ±3 小时，--storm ±6 小时")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--storm-name")
    parser.add_argument("--pct-theta", type=float, default=0.818,
                        help="PCT=(1+theta)*V-theta*H, legacy 85 GHz coefficient by default")
    parser.add_argument("--range", nargs=2, type=float, metavar=("MIN", "MAX"))
    parser.add_argument("--layout", choices=["native", "comparison"],
                        help="single native-sample chart or four-panel gridding comparison")
    parser.add_argument("--tile-width", choices=["sample", "nominal"], default="sample",
                        help="scan-matched width or nominal instrument footprint in native layout")
    parser.add_argument("--label-max", type=float, default=225, help="maximum K to label in native layout")
    parser.add_argument("--no-labels", action="store_true", help="hide values in native layout")
    parser.add_argument("--label", default="", help="storm and observation time to show on the image")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--out", type=Path)
    output.add_argument("--out-dir", type=Path)
    parser.add_argument("--grid", type=Path, help="also save numerical results as a compressed NPZ")
    parser.add_argument("--zh", action="store_true", help="Chinese chart labels (macOS STHeiti or Noto CJK)")
    parser.add_argument("--specs", nargs="+", metavar="SPEC",
                        help="同轨多幅单图，如 89PCT:120 89H:w 37c 10H 或 all:240，须配合 --out-dir")
    parser.add_argument("--anchor-band", type=int, choices=(89, 37, 10), help="批量搜轨波段")
    parser.add_argument("--with-track", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--track-stdin", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.specs:
        if args.demo or args.list_storms or args.list_overpasses or args.grid or args.layout == "comparison":
            parser.error("--specs 不能与 --demo、--list-storms、--list-overpasses、--grid 或 --layout comparison 同用。")
        if args.out or not args.out_dir:
            parser.error("--specs 必须配合 --out-dir 使用，不能使用 --out。")
    elif args.anchor_band:
        parser.error("--anchor-band 需要 --specs。")
    if sum((args.demo, args.input is not None, args.nrt, args.list_storms, args.storm is not None)) != 1:
        parser.error("请选择一个输入文件、--demo、--nrt、--storm 或 --list-storms。")
    if (args.list_overpasses or args.overpass) and not args.storm:
        parser.error("--list-overpasses 与 --overpass 需要 --storm。")
    if args.storm is not None:
        if not args.storm or args.center is not None or (args.list_overpasses and args.overpass):
            parser.error("--storm 需要有效编号或路径，不能指定 --center 或同时列出和选择过境。")
        if not args.list_overpasses and parse_utc_timestamp(args.utc) is None:
            parser.error("--storm 需要 --utc，请填写路径时段内的 UTC 或使用 --list-overpasses 查询。")
    if args.list_storms:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "自动德法"))
        from hsd_inputs import active_storms
        print(json.dumps(active_storms(disk_only=False), ensure_ascii=False))
        return
    if args.nrt and args.center is None:
        parser.error("--nrt 需要 --center LAT LON")
    if not args.list_overpasses and not args.out and not args.out_dir:
        parser.error("出图需要 --out 或 --out-dir")
    online = args.nrt or bool(args.storm)
    if args.specs:
        if (len(args.specs) == 2 and is_preset(args.specs[0])
                and re.fullmatch(r"\+?\d+(?:\.\d*)?(?:[Ee][+-]?\d+)?", args.specs[1])):
            args.specs = [" ".join(args.specs)]
        try:
            specs, anchor = parse_specs(args.specs, online=online)
        except ValueError as error:
            parser.error(f"--specs: {error}")
        anchor = args.anchor_band or anchor
        if not any(s.band == anchor for s in specs):
            parser.error("--anchor-band 必须是 --specs 中的波段。")
        charts = []
        for spec in specs:
            chart = argparse.Namespace(**vars(args))
            chart.band, chart.channel, chart.width_km = spec.band, spec.channel, float(spec.width)
            chart.smooth = {"s": True, "p": False}.get(spec.style, args.smooth)
            configure_chart(parser, chart)
            charts.append(chart)
    else:
        adaptive = configure_chart(parser, args)
        native = args.layout == "native"
        color = args.channel == "COLOR"
        low_band = args.band in LOW_BANDS
    try:
        scene = fix = diagnostic = None
        storm_options = {}
        if args.storm:
            if args.track_stdin:
                track, number = load_track(args.storm, track=json.load(sys.stdin))
            else:
                track, number = load_track(args.storm)
            first, last = bounds(track)
            if args.list_overpasses:
                rows = list_overpasses(track, number, args.sensor, args.band, args.cache)
                listing = dict(storm=track["storm"], start=iso(first), end=iso(last), overpasses=rows)
                if args.with_track:
                    listing["track"] = track
                print(json.dumps(listing, ensure_ascii=False))
                return
            track_time = parse_utc_timestamp(args.utc)
            args.utc = iso(track_time)
            args.center = track_center(track, track_time)
            if not first <= track_time <= last:
                print("目标时刻在路径外 12 小时内，采用最近端点坐标。", file=sys.stderr)
            if args.storm_name is None:
                args.storm_name = track["storm"]
            storm_options = dict(track=track, number=number, overpass=args.overpass)
        if args.specs:
            run_specs(args, specs, charts, anchor, storm_options)
            return
        result = source = None
        if args.demo:
            instrument = instrument_for("amsr2", "auto", band=args.band)
            swaths, center, center_source = simulate(), (0, 0), "simulation"
            if color:
                # Map the synthetic cold ring onto the four illustrative V/H states.
                for swath in swaths:
                    swath.tb, swath.tb_h = color37_track((263 - swath.tb) / 25)
        else:
            read_channel = "PCT" if args.auto_center and not low_band else args.channel
            if online:
                result, track_time = fetch_scene(args, read_channel, storm_options)
                scene = result.scene
                source = getattr(result, "source", "PPS NRT")
            else:
                source = args.input.name
                scene = read_scene(args.input, read_channel, args.sensor, band=args.band)
            instrument = scene.instrument
            if args.auto_center or adaptive:
                from mw_center import find_mw_center
                guess = args.center or scene.center
                paths = result.paths if online else [args.input]
                center_scene = same_orbit_pct(paths, instrument.key) if low_band else scene
                if center_scene is not None:
                    # A locked center still needs an eyewall check, without low-band refinement.
                    diagnostic = find_mw_center(
                        center_scene if args.auto_center else replace(center_scene, low_horns=None),
                        guess, overpass_utc=result.overpass_utc if online else None,
                        files=[p.name for p in paths])
                    if args.auto_center:
                        fix = diagnostic
                del center_scene
            refined = fix is not None and fix.confidence != "low"
            plot_center = fix.center if refined else args.center
            if adaptive and diagnostic is not None and not diagnostic.ring_detected and exposed_core(scene, plot_center):
                args.exposed = True
                args.channel, args.range, args.width_km = "H", EXPOSED_RANGE, 300
            swaths, center, center_source = project_scene(
                scene.horns, scene.center, plot_center, args.channel, args.pct_theta,
                keep_scan_gaps=low_band or args.panorama)
            if refined:
                center_source = "mw_fix"
            elif args.storm:
                center_source = "track" if first <= track_time <= last else "track_endpoint"
        observation = observation_utc_text(
            args, scene, None if args.demo else center, result.overpass_utc if online else None)
        stats, out_path, instrument = write_chart(
            args, scene, instrument, swaths, center, center_source, fix, source, result, observation)
        if native and not args.grid:
            print(json.dumps(stats, indent=2, ensure_ascii=False))
            return
        instrument_label = f"{instrument.title} {stats['band']}"
        radius = max(6, instrument.footprint[1] / 2)
        both = regrid(swaths, args.width_km, args.step_km, radius, instrument)
        one = regrid(swaths[:1], args.width_km, args.step_km, radius, instrument) if len(swaths) > 1 else both
        if not np.any(both.coverage):
            raise ValueError("No usable observation footprint intersects this plot. Check the center and swath.")
        joined = "+".join(swath.horn for swath in swaths) or instrument_label
        pct_note = f"theta={args.pct_theta:g}" if args.channel == "PCT" else ""
        if args.demo:
            t_x, t_y = np.meshgrid(both.axis, both.axis)
            first = simulated_truth(t_x, t_y)
        else:
            first = both.nearest
        cover_1, cover_both = 100 * np.mean(one.coverage > 0), 100 * np.mean(both.coverage > 0)
        quality = np.where(both.coverage > 0, 2, np.isfinite(both.display)).astype(np.uint8)
        estimated = 100 * np.mean(quality == 1)
        if args.zh:
            if args.demo:
                panels = [
                    ("模拟真值", "设定有一圈完整的低亮温眼墙", first),
                    ("A+B · 最近邻", "半径 6 km，可能跨过扫描空隙", both.nearest),
                    ("A+B · 足迹加权", f"仅显示标称足迹内｜覆盖 {cover_both:.1f}%", both.brightness),
                    ("A+B · 局部补格", f"两侧都有近邻才补格｜估算 {estimated:.1f}%", both.display),
                ]
            else:
                panels = [
                    (f"{joined} · 最近邻", f"半径 {radius:g} km", first),
                    (f"{joined} · 足迹加权", f"覆盖图幅 {cover_both:.1f}%", both.brightness),
                    (f"{joined} · 局部补格", f"两侧都有近邻才补格｜估算 {estimated:.1f}%", both.display),
                    ("数据来源掩膜", "绿：足迹覆盖   橙：局部估算   暗色：留空", quality)
                ]
            title = "台风微波制图 · 足迹感知重采样"
            subtitle = (("模拟验证  /  非卫星实测" if args.demo else
                         f"{instrument_label}   {pct_note}   {args.label}") +
                        f"  /  显示网格 {args.step_km:g} km")
            unit_label = "亮温尺度（K）"
        else:
            panels = [
                ("Synthetic truth" if args.demo else f"{joined}: nearest neighbor",
                 "Prescribed continuous cold ring" if args.demo else f"Search radius: {radius:g} km", first),
                (f"{joined}: nearest neighbor" if args.demo else f"{joined}: footprints",
                 f"Search radius: {radius:g} km" if args.demo else f"Footprint coverage: {cover_both:.1f}%",
                 both.nearest if args.demo else both.brightness),
                (f"{joined}: footprints" if args.demo else f"{joined}: local filling",
                 f"Footprint coverage: {cover_both:.1f}%" if args.demo else f"Estimated: {estimated:.1f}%",
                 both.brightness if args.demo else both.display),
                (f"{joined}: local filling" if args.demo else "Support mask",
                 f"Estimated: {estimated:.1f}%" if args.demo else "Teal: footprint / orange: estimated / dark: blank",
                 both.display if args.demo else quality),
            ]
            title = "Microwave footprint gridding"
            subtitle = (("Synthetic swath / no satellite observations" if args.demo else
                         f"{instrument_label} {pct_note} {args.label}") +
                        f"  /  {args.step_km:g} km grid")
            unit_label = "Brightness temperature (K)"
        if not native:
            render(panels, both.axis, out_path, title, subtitle, unit_label, args.range, args.zh)
        stats.update({
            "grid_spacing_km": args.step_km,
            "first_horn_coverage": float(cover_1 / 100),
            "combined_coverage": float(cover_both / 100),
            "estimated_only": float(estimated / 100),
            "nearest_without_nominal_footprint": float(np.mean(np.isfinite(both.nearest) & (both.coverage == 0))),
        })
        if args.demo and not color:
            both_covered = np.isfinite(both.brightness)
            common = one.coverage > 0
            stats["combined_rmse_k_on_combined_coverage"] = float(np.sqrt(np.mean(
                (both.brightness[both_covered] - first[both_covered])**2)))
            stats["first_horn_rmse_k_on_shared_coverage"] = float(np.sqrt(np.mean(
                (one.brightness[common] - first[common])**2)))
            stats["combined_rmse_k_on_shared_coverage"] = float(np.sqrt(np.mean(
                (both.brightness[common] - first[common])**2)))
            shared = np.isfinite(both.display) & np.isfinite(both.nearest)
            stats["nearest_rmse_k_on_shared_display"] = float(np.sqrt(np.mean(
                (both.nearest[shared] - first[shared])**2)))
            stats["display_rmse_k_on_shared_display"] = float(np.sqrt(np.mean(
                (both.display[shared] - first[shared])**2)))
        if args.grid:
            arrays = dict(axis_km=both.axis, tb=both.brightness, coverage=both.coverage,
                          display_tb=both.display, quality=quality,
                          first_horn_tb=one.brightness, first_horn_coverage=one.coverage,
                          nearest_tb=both.nearest, metadata=json.dumps(stats))
            if color:
                horizontal = [replace(s, tb=s.tb_h, tb_h=None) for s in swaths]
                h_grid = regrid(horizontal, args.width_km, args.step_km, radius, instrument)
                arrays.update(tb_v=both.brightness, tb_h=h_grid.brightness)
            elif args.demo:
                arrays["truth"] = first
            np.savez_compressed(args.grid, **arrays)
        print(json.dumps(stats, indent=2, ensure_ascii=False))
    except (OSError, HTTPException, ValueError, KeyError) as error:
        if args.specs:
            print_summary([], [dict(spec=str(s), reason=str(error)) for s in specs])
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
