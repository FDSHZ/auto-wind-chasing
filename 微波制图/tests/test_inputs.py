import gzip
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from microwave_inputs import read_scene


LAT = np.array([[10.0, 10.1, 10.2], [10.3, 10.4, 10.5]])
LON = LAT + 110


class ReadSceneTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_npz(self):
        path = self.root / "scene.npz"
        time = "2026-01-26T02:44:00Z"
        valid = [[1, 0, 1], [1, 1, 1]]
        np.savez(path, lat_A=LAT, lon_A=LON, H_A=[[240, 241, 999], [242, 243, 244]],
                 V_A=LAT + 250, valid_A=valid, sensor="AMSR2", overpass_utc=time,
                 chart_center_latlon=[10, 240])

        scene = read_scene(path, "PCT")

        self.assertEqual((scene.product, scene.instrument.key), ("NPZ", "amsr2"))
        self.assertEqual((scene.center, scene.time_utc), ((10, -120), time))
        fields = scene.horns["A"]
        np.testing.assert_array_equal(fields["lat"], LAT)
        np.testing.assert_array_equal(fields["lon"], LON)
        np.testing.assert_array_equal(fields["H"], [[240, 241, np.nan], [242, 243, 244]])
        np.testing.assert_array_equal(fields["V"], LAT + 250)
        np.testing.assert_array_equal(fields["valid"], valid)

    def test_jaxa_amsr2_time_priority_and_pixel_quality(self):
        path = self.root / "amsr2.h5"
        keys = ("ObservationStartDateTime", "time_coverage_start", "ApproximateSceneTimeUTC")
        times = ("2026-01-26T02:24:00Z", "2026-01-26T02:25:00Z", "2026-01-26 02:44 UTC")
        flags = np.array([[0, 1, 0], [2, 0, 0]], dtype=np.uint8)
        with h5py.File(path, "w") as file:
            for key, time in zip(keys, times):
                file.attrs[key] = np.bytes_(time)
            scan = file.create_group("Scan")
            scan["Latitude of Observation Point for 89A"] = LAT
            scan["Longitude of Observation Point for 89A"] = LON
            scan["Brightness Temperature (89.0GHz-A,H)"] = np.full(LAT.shape, 24550, dtype=np.uint16)
            scan["Pixel Data Quality 89"] = flags

        for key, expected in zip((*keys, None), (*times, None)):
            with self.subTest(attribute=key):
                scene = read_scene(path, "H")
                self.assertEqual((scene.product, scene.instrument.key), ("JAXA AMSR2 L1B", "amsr2"))
                self.assertEqual(scene.time_utc, expected)
                np.testing.assert_allclose(scene.horns["A"]["H"], 245.5)
                np.testing.assert_array_equal(scene.horns["A"]["valid"], flags == 0)
            if key is not None:
                with h5py.File(path, "r+") as file:
                    del file.attrs[key]

    def test_jaxa_amsr3_integer_and_unscaled_float(self):
        path = self.root / "amsr3.h5"
        for dtype, raw in ((np.uint16, 25125), (np.float32, 251.25)):
            with self.subTest(dtype=dtype):
                with h5py.File(path, "w") as file:
                    file["Latitude_P89B"] = LAT
                    file["Longitude_P89B"] = LON
                    file["Tb_Ch89BV"] = np.full(LAT.shape, raw, dtype=dtype)

                scene = read_scene(path, "V")

                self.assertEqual((scene.product, scene.instrument.key), ("JAXA AMSR3 L1B", "amsr3"))
                np.testing.assert_allclose(scene.horns["B"]["V"], 251.25)

    def test_nasa_pps_1c_gmi_footprint_switch(self):
        path = self.root / "pps.h5"
        temperatures = np.zeros((*LAT.shape, 9))
        temperatures[..., 7] = 260
        temperatures[..., 8] = 240
        for date, footprint in (("2023-11-07T23:59:59Z", (4.4, 7.2)),
                                ("2023-11-08T00:00:00Z", (4.6, 7.7))):
            with self.subTest(time=date):
                with h5py.File(path, "w") as file:
                    file.attrs["FileHeader"] = f"InstrumentName=GMI;StartGranuleDateTime={date};"
                    scan = file.create_group("S1")
                    scan["Latitude"], scan["Longitude"], scan["Tc"] = LAT, LON, temperatures

                scene = read_scene(path, "PCT")

                self.assertEqual((scene.product, scene.instrument.key), ("NASA PPS 1C", "gmi"))
                self.assertEqual((scene.time_utc, scene.instrument.footprint), (date, footprint))
                np.testing.assert_array_equal(scene.horns[""]["V"], 260)
                np.testing.assert_array_equal(scene.horns[""]["H"], 240)

    def test_pps_v08_rt_nc(self):
        for satellite, sensor, key, group, count, freq in (
            ("GPM", "GMI", "gmi", "S1", 9, "89.0"),
            ("F18", "SSMIS", "f18", "S4", 2, "91.665"),
            ("WSFM1", "MWI", "mwi", "S6", 2, "89"),
            ("GOSATGW", "AMSR3", "amsr3", "S6", 2, "89"),
            ("GOSATGW", "AMSR3", "amsr3", "S7", 2, "89"),
        ):
            path = self.root / f"1C.{satellite}.{sensor}.V08A.RT-NC"
            time = "2026-12-14T15:19:24.604Z"
            with self.subTest(sensor=sensor), h5py.File(path, "w") as f:
                f.attrs["FileHeader"] = np.bytes_(
                    f"SatelliteName={satellite};\nInstrumentName={sensor};\nStartGranuleDateTime={time};")
                g = f.create_group(group)
                g["Latitude"], g["Longitude"] = LAT.astype("f4"), LON.astype("f4")
                data = np.full((*LAT.shape, count), 200, dtype="f4")
                data[..., -2:] = [260, 240]
                data[1, 2, -1] = -9999.9
                tb = g.create_dataset("Tc", data=data)
                tb.attrs["_FillValue"] = np.array([-9999.9], dtype="f4")
                label = f"{count-1}) {freq} GHz V-Pol\n and {count}) {freq} GHz H-Pol"
                tb.attrs["LongName"] = np.bytes_(label)
                if key != "mwi":
                    tb.attrs["long_name"] = np.bytes_(label)
                g["Quality"] = np.array([[0, -99, 1], [0, 0, 0]], dtype="i1")
                g["Quality"].attrs["_FillValue"] = np.array([-99], dtype="i1")
                clock = g.create_group("ScanTime")
                clock.create_dataset("nscan" + group[1], (0,), dtype=">f4")
                for name, value in (("Year", 2026), ("Month", 12), ("DayOfMonth", 14),
                                    ("Hour", 15), ("Minute", 19), ("Second", 24), ("MilliSecond", 604)):
                    dtype = "i2" if name in ("Year", "MilliSecond") else "i1"
                    clock[name] = np.array([value, value], dtype=dtype)
                clock["MilliSecond"][1] = -9999
                clock["MilliSecond"].attrs["_FillValue"] = np.array([-9999], dtype="i2")
            scene = read_scene(path, "PCT")
            self.assertEqual((scene.instrument.key, scene.time_utc), (key, time))
            horn = {"S6": "A", "S7": "B"}[group] if key == "amsr3" else ""
            fields = scene.horns[horn]
            np.testing.assert_array_equal(fields["V"], 260)
            np.testing.assert_array_equal(fields["H"][0], 240)
            self.assertTrue(np.isnan(fields["H"][1, 2]))
            np.testing.assert_array_equal(fields["valid"], [[1, 0, 0], [1, 1, 1]])
            self.assertEqual(fields["scan_utc"][0], np.datetime64(time[:-1]))
            self.assertTrue(np.isnat(fields["scan_utc"][1]))

    def test_noaa_tc_primed_storm_center(self):
        path = self.root / "tc_primed.nc"
        with h5py.File(path, "w") as file:
            overpass = file.create_group("overpass_metadata")
            overpass["instrument_name"], overpass["platform_name"] = b"SSMIS", b"DMSP F18"
            overpass["time"] = 1700000000
            storm = file.create_group("overpass_storm_metadata")
            storm["storm_latitude"], storm["storm_longitude"] = -9.5, 196.25
            scan = file.create_group("passive_microwave/S4")
            scan["latitude"], scan["longitude"] = LAT, LON
            scan["TB_91.665H"] = np.full(LAT.shape, 230)

        scene = read_scene(path, "H")

        self.assertEqual((scene.product, scene.instrument.key), ("NOAA TC PRIMED", "f18"))
        self.assertEqual(scene.center, (-9.5, -163.75))
        self.assertEqual(scene.time_utc, "2023-11-14T22:13:20+00:00")
        np.testing.assert_array_equal(scene.horns[""]["H"], 230)

    def test_noaa_mwi_sdr_quality_bitmask(self):
        path = self.root / "mwi.h5"
        time = "2026-01-26T02:44:00Z"
        with h5py.File(path, "w") as file:
            file.attrs["GranuleStartTime"] = time
            file["BandFrequency"], file["ChanFrequency"] = [31.4, 89.0], [31.4, 89.0, 89.0]
            file["ChanPolarization"] = [b"V", b"H", b"V"]
            file["Latitude"], file["Longitude"] = [LAT + 1, LAT], [LON + 1, LON]
            file["BrightnessTemperature"] = np.broadcast_to(np.array([210, 240, 260])[:, None, None], (3, *LAT.shape))
            file["QualityFlag"] = np.array([[[0, 0, 0], [0, 0, 0]],
                                            [[0, 1, 2], [4, 8, 9]]], dtype=np.uint8)

        scene = read_scene(path, "PCT")

        self.assertEqual((scene.product, scene.instrument.key), ("NOAA MWI SDR", "mwi"))
        self.assertEqual(scene.time_utc, time)
        fields = scene.horns[""]
        np.testing.assert_array_equal(fields["lat"], LAT)
        np.testing.assert_array_equal(fields["H"], 240)
        np.testing.assert_array_equal(fields["V"], 260)
        np.testing.assert_array_equal(fields["valid"], [[True, False, False], [False, True, False]])

    def test_noaa_class_ssmis_binary_and_gzipped_sdr(self):
        data = bytearray(1024)
        data[2:4] = b"\x01\x01"  # Big-endian, SDR file header.
        struct.pack_into(">H", data, 18, 1)  # One scan block after the 512-byte file header.
        struct.pack_into(">IIHBB", data, 512, 0x0F0F0F, 2026, 26, 0, 0)
        data[512 + 16] = 1  # One imager scan with two scenes.
        struct.pack_into(">I", data, 512 + 20, (2 * 60 + 44) * 60_000)
        data[512 + 132] = 2
        struct.pack_into(">10h", data, 512 + 360, 1025, -12050, 2, 0, 0, 0, 0, 0, -2500, -5000)
        struct.pack_into(">10h", data, 512 + 380, 1050, -12075, 4, 0, 0, 0, 0, 0, 0, -32768)

        for extension, payload in ((".NS", data), (".NS.gz", gzip.compress(data))):
            with self.subTest(extension=extension):
                path = self.root / f"NPR.SDRN.SC.synthetic{extension}"
                path.write_bytes(payload)

                scene = read_scene(path, "PCT")

                self.assertEqual((scene.product, scene.instrument.key), ("NOAA CLASS SSMIS SDR", "f18"))
                self.assertEqual(scene.time_utc, "2026-01-26T02:44:00+00:00")
                fields = scene.horns[""]
                self.assertEqual(fields["lat"].shape, (1, 180))
                np.testing.assert_allclose(fields["lat"][0, :4], [np.nan, 10.25, np.nan, 10.5])
                np.testing.assert_allclose(fields["lon"][0, :4], [np.nan, -120.5, np.nan, -120.75])
                np.testing.assert_allclose(fields["V"][0, :4], [np.nan, 248.15, np.nan, 273.15])
                np.testing.assert_allclose(fields["H"][0, :4], [np.nan, 223.15, np.nan, np.nan])
