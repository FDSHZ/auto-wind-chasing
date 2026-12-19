"""Synthetic packed scenes and replay routing. No production cache or archive writes."""
import argparse
import bz2
from contextlib import redirect_stderr, redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dvorak_dt as dt
import dvorak_rules as rules
import grid_ir
import hsd_inputs as hsd


TIME = rules.instant("1990-08-03T06:00Z")


def classic(version):
    def words(*nums):
        return struct.pack(">"+"I"*len(nums), *nums)

    def name(value):
        return words(len(value))+value.encode()+b"\0"*(-len(value) % 4)

    def header(start):
        dims = words(10, 2)+name("lat")+words(2)+name("lon")+words(3)
        attrs = (words(12, 4)+name("units")+words(2)+name("K")+
                 name("_FillValue")+words(4, 1, 999)+name("scale_factor")+words(5, 1)+
                 struct.pack(">f", .5)+name("add_offset")+words(4, 1, 200))

        def variable(key, axes, meta, size, offset):
            return (name(key)+words(len(axes), *axes)+meta+words(4, size)
                    +struct.pack(">I" if version == 1 else ">Q", start+offset))

        return (b"CDF"+bytes([version])+words(0)+dims+
                words(12, 1)+name("time_coverage_start")+words(2)+name(TIME.isoformat())+
                words(11, 3)+variable("lat", [0], words(0, 0), 8, 0)+
                variable("lon", [1], words(0, 0), 12, 8)+
                variable("irwin_cdr", [0, 1], attrs, 24, 20))

    return header(len(header(0)))+words(1, 0, 179, 180, 181, 20, 40, 999, 0, 20, 40)


class Grids(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(dt, "PLOTS", self.root))
        self.enterContext(patch.object(rules, "RECORDS", self.root))
        self.enterContext(patch.object(hsd, "download", side_effect=AssertionError("HSD download")))
        self.enterContext(patch.object(dt.center_fix, "vis_fix", side_effect=AssertionError("vis")))
        self.enterContext(patch.object(hsd, "urlopen", side_effect=AssertionError("network")))

    def cli(self, *options):
        out = StringIO()
        with (patch.object(sys, "argv", ["dt", *map(str, options)]),
              redirect_stdout(out), redirect_stderr(StringIO())):
            dt.main()
        return json.loads(out.getvalue())

    def test_classic_and_compression(self):
        for version in (1, 2):
            for ext, pack in ((".cdf", bytes), (".nc.gz", gzip.compress), (".nc.bz2", bz2.compress)):
                path = self.root/("test"+ext)
                path.write_bytes(pack(classic(version)))
                with grid_ir.open_grid(path) as scene:
                    self.assertEqual(scene.time, TIME)
                    values = scene.sample(np.array([.5, 1., 0.]), np.array([179.5, -179., -179.5]))
                    np.testing.assert_allclose(values, [-63.15, np.nan, -58.15])

    def test_hdf_multitime_cf_and_packing(self):
        path = self.root/"scene.nc4"
        with h5py.File(path, "w") as h:
            h["latitude"] = [-1, 1]
            h["longitude"] = [0, 1, 358, 359]
            h["time"] = [0., 6.]
            h["time"].attrs["units"] = np.bytes_("hours since 1990-08-03 00:00:00 UTC")
            h["CMI"] = np.array([[[0]*4]*2, [[40, 999, 20, 30], [60, -1, 101, 50]]], dtype="i2")
            h["CMI"].attrs.update(_FillValue=999, missing_value=-1, valid_range=[0, 100],
                                  add_offset=200., scale_factor=.5, units="kelvin")
        with grid_ir.open_grid(path, TIME-rules.HOUR) as scene:
            self.assertEqual(scene.time, TIME)
            field = scene.sample(np.array([0., 1., -1., 1.]), np.array([-.5, 1, 1, -2]))
            np.testing.assert_allclose(field, [-50.65, np.nan, np.nan, np.nan])
        with grid_ir.open_grid(path) as scene:
            self.assertEqual(scene.time, TIME-6*rules.HOUR)

    def test_unpacked_float_valid_range_on_int16(self):
        # NOAA GridSat-B1 v02r01 stores valid_range in unpacked float32 Kelvin on int16 raw counts.
        raw = np.array([-31999, -7000, -1186, 8000, 20000], dtype="i2")
        attrs = dict(_FillValue=np.int16(-31999), scale_factor=np.float32(0.01),
                     add_offset=np.float32(200.0), valid_range=np.array([140.0, 375.0], dtype="f4"),
                     units=np.bytes_(b"Kelvin"))
        values = grid_ir.temperatures(raw, attrs)
        np.testing.assert_allclose(values, [np.nan, np.nan, -85.01, 6.85, np.nan], atol=1e-4)

    def test_npz_time_and_cyclic_window(self):
        path = self.root/"GRIDSAT-B1.1990.08.03.06.v02r01.npz"
        np.savez(path, lat=[-1, 1], lon=[-180, -179, 178, 179],
                 tbb=[[40, 50, 20, 30], [60, 70, 40, 50]], scale_factor=.5, add_offset=200)
        with grid_ir.open_grid(path) as scene, patch.object(scene, "read", wraps=scene.read) as read:
            self.assertEqual(scene.time, TIME)
            v = scene.sample(np.array([0., 0.]), np.array([179.5, -179.5]))
            np.testing.assert_allclose(v, [-50.65, -45.65])
            self.assertEqual(read.call_count, 2)
            for call in read.call_args_list:
                self.assertLess(call.args[1].stop-call.args[1].start, 4)

    def test_global_hyperslabs_before_unpack(self):
        path = self.root/"GRIDSAT-B1.1990.08.03.06.v02r01.nc"
        with h5py.File(path, "w") as h:
            h["lat"] = np.linspace(-70, 70, 2001)
            h["lon"] = np.arange(5143)*.07-180
            h.create_dataset("irwin_cdr", (1, 2001, 5143), dtype="i2", fillvalue=250)
        with (grid_ir.open_grid(path) as scene, patch.object(scene, "read", wraps=scene.read) as read,
              patch.object(grid_ir, "unpack", wraps=grid_ir.unpack) as unpack):
            field = scene.sample(*hsd.grid([15, 179.9], 150, .5))
            self.assertEqual(field.shape, (601, 601))
            np.testing.assert_allclose(field, -23.15)
            self.assertEqual(read.call_count, 2)
            self.assertLess(unpack.call_args.args[0].size, 10000)

    def test_curvilinear_celsius(self):
        path = self.root/"scene.h5"
        with h5py.File(path, "w") as h:
            h.attrs["time_coverage_start"] = TIME.isoformat()
            h["lat"] = [[1, 1.1], [0, .1]]
            h["lon"] = [[179, -180], [179, -180]]
            h["IRWIN"] = [[-50, -55], [-60, -65]]
            h["IRWIN"].attrs["units"] = "degrees_Celsius"
        with grid_ir.open_grid(path) as scene:
            self.assertEqual(scene.time, TIME)
            np.testing.assert_equal(scene.sample(np.array([1., .1]), np.array([179., 180.])), [-50, -65])

    def test_cli_and_drag_archive(self):
        path = self.root/"storm 19900803_0600.npz"
        np.savez(path, lat=[10, 20], lon=[-65, -55], bt=np.full((2, 2), 245.))
        report = self.cli("--local", path, "--center", 15, -60, "--vis-fix", "--storm", "Test")
        self.assertFalse(report["vis_fix"]["used"])
        self.assertIn("structure", report)
        self.assertTrue(report["png"].endswith("_IR_BD.png"))
        self.assertTrue(Path(report["png"]).read_bytes().startswith(b"\x89PNG"))
        row = rules.load_history("Test")[1][0]
        self.assertEqual(row["inputs"]["ir_channel"], "bt")
        self.assertEqual(rules.instant(row["utc"]), TIME)
        with (patch("builtins.input", side_effect=["15 -60", ""]),
              patch.object(dt, "__file__", str(self.root/"dvorak_dt.py"))):
            report = self.cli("--interactive", f'"{path}"')
        self.assertEqual(rules.instant(report["utc"]), TIME)
        self.assertAlmostEqual(report["min_c"], -28.15)

    def test_replay_selection_and_cutoff(self):
        def selected(when, lon=140, lat=10, step=6):
            points = [hsd.track_point(when+i*rules.HOUR, lat, lon, 30, "TD") for i in (0, 6)]
            return dt.replay_points(hsd.make_track("jtwc", "ID", "", points), step)
        self.assertEqual(len(selected(TIME, step=3)), 3)
        self.assertEqual(len(selected(hsd.HSD_START-6*rules.HOUR)), 2)
        self.assertEqual(len(selected(hsd.HSD_START, -60, step=3)), 3)
        self.assertEqual(len(selected(hsd.GRID_START, -60, lat=-70)), 2)
        self.assertFalse(selected(hsd.GRID_START-12*rules.HOUR))
        self.assertFalse(selected(TIME, lat=71))
        with self.assertRaisesRegex(ValueError, "3 小时"):
            selected(TIME, step=1)

    def test_grid_replay_and_cache_priority(self):
        path = self.root/"near.npz"
        np.savez(path, lat=[5, 15], lon=[135, 145], tb=np.full((2, 2), -30.),
                 time=(TIME+rules.HOUR).isoformat())
        self.assertEqual(hsd.grid_path(TIME, [10, 140], self.root), path)
        route = self.root/"route.csv"
        route.write_text(f"{TIME.isoformat()},10,140,25", encoding="utf-8")
        with patch.object(hsd, "fetch", side_effect=AssertionError("should use cache")):
            summary = self.cli("--replay", route, "--cache", self.root)
        self.assertEqual(summary["processed_frames"], 1)
        self.assertEqual(rules.instant(summary["last_frame"]["utc"]), TIME+rules.HOUR)
        mirror = self.root/"remote"
        mirror.mkdir()
        remote = mirror/"GRIDSAT-B1.2015.07.07.00.v02r01.nc"
        with h5py.File(remote, "w") as h:
            h["lat"] = [5, 15]
            h["lon"] = [-65, -55]
            h["irwin_cdr"] = np.full((2, 2), 255.)
        with patch.object(hsd, "fetch", side_effect=[OSError(), remote]) as fetch:
            self.assertEqual(hsd.grid_path(hsd.HSD_START, [10, -60], self.root), remote)
        urls = [call.args[0] for call in fetch.call_args_list]
        self.assertIn("s3.amazonaws.com/data/2015/", urls[0])
        self.assertTrue(urls[1].endswith("access/2015/GRIDSAT-B1.2015.07.07.00.v02r01.nc"))

    def test_hsd_isolation_even_on_error(self):
        for when, lon, replay in ((hsd.HSD_START, 140, "id"), (TIME, -60, None)):
            args = argparse.Namespace(center=[10, lon], replay=replay, local=None, cache=self.root)
            with (patch.object(hsd, "grid_path", side_effect=AssertionError("GridSat")),
                  patch.object(dt, "measure", side_effect=HTTPError("", 404, "missing", {}, None)) as m):
                self.assertEqual(dt.measure_replay(args, None, when), (None, None))
                self.assertEqual(m.call_count, 5)
                self.assertIsNone(args.local)
        args = argparse.Namespace(center=[10, -60], replay="id", local=None, cache=self.root)
        with patch.object(hsd, "grid_path", return_value="grid.nc"), patch.object(dt, "measure"):
            dt.measure_replay(args, None, hsd.HSD_START)
            self.assertEqual(args.local, ["grid.nc"])

    def test_operational_hsd_sampling_with_matching_grid_in_cache(self):
        when = hsd.HSD_START
        center = [15, 140]
        np.savez(self.root/"local.npz", lat=[10, 20], lon=[135, 145],
                 utc=when.isoformat(), tb=np.full((2, 2), 240.))
        args = argparse.Namespace(center=center, replay="id", local=None, cache=self.root,
                                  band=13, pattern="shear", no_auto_eye=True, search=45,
                                  output=None, storm=None)
        metadata = dict(hsd.NOMINAL, first_line=1, lines=5500, columns=5500, band_num=13,
                        gain=.001, constant=1., count_error=65535, count_outside=65534,
                        central_wavelength=10.4, c=299792458., h=6.626e-34, k=1.381e-23,
                        c0=0., c1=1., c2=0.)
        counts = np.broadcast_to(np.arange(5500, dtype=np.uint16), (5500, 5500))
        frame = (metadata, counts)
        expected = hsd.sample([frame], *hsd.grid(center, 150, .5))
        with (patch.object(hsd, "grid_path", side_effect=AssertionError("GridSat")),
              patch.object(hsd, "download", return_value=(when, ["B13.DAT"])) as download,
              patch.object(hsd, "read_hsd", return_value=frame)):
            report, field = dt.measure_replay(args, argparse.ArgumentParser(), when)
        download.assert_called_once_with(rules.stamp(when.isoformat()), 13,
                                         hsd.required_segments(*hsd.grid(center, 150, 1)), self.root)
        self.assertEqual(report["band"], 13)
        np.testing.assert_array_equal(field, expected)

    def test_local_utc_grid_mode(self):
        path = self.root/"plain.npz"
        np.savez(path, lat=[10, 20], lon=[-65, -55], bt=np.full((2, 2), 245.))
        with self.assertRaisesRegex(ValueError, "无法识别网格时间"):
            self.cli("--local", path, "--center", 15, -60)

        report = self.cli("--local", path, "--utc", "LOCAL", "--center", 15, -60)
        self.assertEqual(report["utc"], "LOCAL")
        self.assertTrue(report["png"].endswith("LOCAL_IR_BD.png"))
        self.assertTrue(Path(report["png"]).read_bytes().startswith(b"\x89PNG"))

        err = StringIO()
        with (patch.object(sys, "argv", ["dt", "--local", str(path), "--utc", "LOCAL",
                                        "--center", "15", "-60", "--storm", "Test"]),
              redirect_stdout(StringIO()), redirect_stderr(err)):
            with self.assertRaises(SystemExit):
                dt.main()
        self.assertIn("本地文件写入历史须指定 --utc", err.getvalue())

        out, err = StringIO(), StringIO()
        with (patch.object(sys, "argv", ["dt", "--local", str(path), "--utc", "LOCAL",
                                        "--center", "15", "-60", "--storm", "Test", "--auto-fix"]),
              redirect_stdout(out), redirect_stderr(err)):
            dt.main()
        self.assertIn("本地帧缺少完整 UTC，仅生成单帧图，不写入历史", err.getvalue())
        auto_report = json.loads(out.getvalue())
        self.assertEqual(auto_report["utc"], "LOCAL")
        self.assertTrue(auto_report["png"].endswith("LOCAL_IR_BD.png"))
        self.assertEqual(rules.load_history("Test")[1], [])

    def test_gridsat_cache_skips_refetch_on_local_nan(self):
        cached = self.root/"GRIDSAT-B1.1990.08.03.06.v02r01.nc"
        with h5py.File(cached, "w") as h:
            h.attrs["time_coverage_start"] = TIME.isoformat()
            h["lat"] = [10., 20.]
            h["lon"] = [-65., -55.]
            data = h.create_dataset("irwin_cdr", (2, 2), dtype="i2", data=np.full((2, 2), -31999, dtype="i2"))
            data.attrs["_FillValue"] = np.int16(-31999)
        with patch.object(hsd, "fetch", side_effect=AssertionError("should not refetch")):
            self.assertEqual(hsd.grid_path(TIME, [15, -60], self.root), cached)

        # Non-GridSat local crop with a narrow scan gap across center (all NaN within 2 nmi)
        # still matches via the 60 nmi coverage check.
        gap_crop = self.root/"gap_crop.npz"
        bt = np.array([[240., 240.], [240., 240.], [np.nan, np.nan],
                       [np.nan, np.nan], [240., 240.], [240., 240.]])
        np.savez(gap_crop, lat=[14.5, 14.7, 14.9, 15.1, 15.3, 15.5], lon=[-60.5, -59.5], bt=bt, time=TIME.isoformat())
        with patch.object(hsd, "fetch", side_effect=AssertionError("should use local crop")):
            self.assertEqual(hsd.grid_path(TIME, [15, -60], self.root), gap_crop)

        # Corrupt GridSat cache still triggers refresh=True refetch.
        gap_crop.unlink()
        cached.write_bytes(b"corrupt")
        mirror = self.root/"mirror"
        mirror.mkdir()
        fresh = mirror/cached.name
        with h5py.File(fresh, "w") as h:
            h.attrs["time_coverage_start"] = TIME.isoformat()
            h["lat"] = [10., 20.]
            h["lon"] = [-65., -55.]
            h["irwin_cdr"] = np.full((2, 2), 255.)
        with patch.object(hsd, "fetch", return_value=fresh) as fetch:
            self.assertEqual(hsd.grid_path(TIME, [15, -60], self.root), fresh)
        self.assertTrue(fetch.call_args.kwargs.get("refresh"))
