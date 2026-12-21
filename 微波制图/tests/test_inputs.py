import gzip
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from microwave_inputs import concat_scenes, read_scene


LAT = np.array([[10.0, 10.1, 10.2], [10.3, 10.4, 10.5]])
LON = LAT + 110


class ReadSceneTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_color_npz_requires_both_polarizations(self):
        path = self.root / "pair.npz"
        arrays = dict(lat_A=LAT, lon_A=LON, V_A=LAT+220, H_A=LAT+180, frequency_ghz=36.5)
        np.savez(path, **arrays)
        fields = read_scene(path, "COLOR", band=37).horns["A"]
        for key in ("V_A", "H_A"):
            np.testing.assert_array_equal(fields[key[0]], arrays[key])
            np.savez(path, **{k: v for k, v in arrays.items() if k != key})
            with self.assertRaisesRegex(ValueError, key):
                read_scene(path, "COLOR", band=37)
        with self.assertRaisesRegex(ValueError, "仅支持 91 GHz"):
            read_scene(self.root/"test.NS", "COLOR", band=37)

    def test_color_uses_complete_pair_in_one_scan_group(self):
        path = self.root / "pair.h5"
        with h5py.File(path, "w") as f:
            f.attrs["FileHeader"] = "InstrumentName=GMI"
            g = f.create_group("S1")
            g["Latitude"], g["Longitude"] = LAT, LON
            g["Tc"] = np.broadcast_to([211., 180., 235.], (*LAT.shape, 3))
            g["Tc"].attrs["LongName"] = "1) 36.64H 2) 36.5H 3) 36.5V"
        scene = read_scene(path, "COLOR", band=37)
        self.assertEqual(scene.instrument.frequency, 36.5)
        np.testing.assert_array_equal(scene.horns[""]["V"], 235.)
        np.testing.assert_array_equal(scene.horns[""]["H"], 180.)
        with h5py.File(path, "w") as f:
            f["overpass_metadata/instrument_name"] = b"GMI"
            for pol in "VH":
                g = f.create_group("passive_microwave/S"+pol)
                g["latitude"], g["longitude"], g["TB_36.64"+pol] = LAT, LON, LAT+200
        with self.assertRaisesRegex(ValueError, "37COLOR"):
            read_scene(path, "COLOR", band=37)
        with h5py.File(path, "r+") as f:
            g = f["passive_microwave/SH"]
            g["TB_36.5V"], g["TB_36.5H"] = LAT+230, LAT+170
        fields = read_scene(path, "COLOR", band=37).horns[""]
        np.testing.assert_array_equal(fields["V"], LAT+230)
        np.testing.assert_array_equal(fields["H"], LAT+170)

    def test_color_amsr2_single_scan_and_89a_registration(self):
        path = self.root / "amsr2.h5"
        with h5py.File(path, "w") as f:
            f.attrs["CoRegistrationParameterA1"] = "36G-0.0"
            f.attrs["CoRegistrationParameterA2"] = "36G-0.0"
            for key, data in (("Latitude", LAT), ("Longitude", LON)):
                f[key+" of Observation Point for 89A"] = np.repeat(data[:1], 2, axis=1)
            f["Brightness Temperature (36.5GHz,V)"] = LAT[:1]+220
            f["Brightness Temperature (36.5GHz,H)"] = LAT[:1]+190
        fields = read_scene(path, "COLOR", band=37).horns[""]
        np.testing.assert_allclose(fields["lat"], LAT[:1])
        np.testing.assert_array_equal(fields["V"], LAT[:1]+220)
        np.testing.assert_array_equal(fields["H"], LAT[:1]+190)

    def test_low_pps_indexes_and_navigation(self):
        for sensor, band, group, index, freq in (
                ("GMI", 10, "S1", 1, 10.65), ("GMI", 37, "S1", 6, 36.64),
                ("AMSR2", 10, "S1", 1, 10.65), ("AMSR2", 37, "S4", 1, 36.5),
                ("AMSR3", 37, "S5", 1, 36.5), ("SSMIS", 37, "S2", 1, 37.0)):
            with self.subTest(sensor=sensor, band=band):
                path = self.root / "low.h5"
                with h5py.File(path, "w") as f:
                    f.attrs["FileHeader"] = f"InstrumentName={sensor};SatelliteName=F16;"
                    g = f.create_group(group)
                    g["Latitude"], g["Longitude"] = LAT, LON
                    g["Tc"] = np.broadcast_to(np.arange(9)+200., (*LAT.shape, 9))
                    g["Quality"] = [[0, -1, 1], [118, 2, 3]]
                scene = read_scene(path, "H", band=band)
                self.assertEqual(scene.instrument.frequency, freq)
                np.testing.assert_array_equal(scene.horns[""]["H"], 200+index)
                np.testing.assert_array_equal(scene.horns[""]["valid"], [[True, False, True], [True, False, False]])
                if sensor == "SSMIS":
                    with self.assertRaisesRegex(ValueError, "SSMIS 无 10 GHz 通道，请改选 37 或 91 GHz"):
                        read_scene(path, "H", band=10)

    def test_low_pps_declared_channels_override_indexes(self):
        path = self.root / "low.h5"
        with h5py.File(path, "w") as f:
            f.attrs["FileHeader"] = "InstrumentName=AMSR3;"
            g = f.create_group("S5")
            g["Latitude"], g["Longitude"] = LAT, LON
            g["Tc"] = np.broadcast_to([225., 235., 245.], (*LAT.shape, 3))
            g["Tc"].attrs["LongName"] = "1) 10.7 GHz H-Pol 2) 36.5 GHz V-Pol 3) 36.5 GHz H-Pol"
        for band, label, value in ((10, "10.7H", 225), (37, "37H", 245)):
            scene = read_scene(path, "H", band=band)
            self.assertEqual(scene.instrument.band("H"), label)
            np.testing.assert_array_equal(scene.horns[""]["H"], value)

    def test_low_jaxa_amsr2_registration_and_explicit_position(self):
        path = self.root / "low.h5"
        with h5py.File(path, "w") as f:
            f.attrs["CoRegistrationParameterA1"] = "10G-1.0,36G-0.0"
            f.attrs["CoRegistrationParameterA2"] = "10G-0.0,36G-0.0"
            f["Latitude of Observation Point for 89A"] = np.repeat(LAT, 2, axis=1)
            f["Longitude of Observation Point for 89A"] = np.repeat(LON, 2, axis=1)
            f["Longitude of Observation Point for 89A"][:, 1::2] = LON+.05
            f["Brightness Temperature (10.7GHz,H)"] = np.full(LAT.shape, 17500, dtype="u2")
            f["Brightness Temperature (36.5GHz,H)"] = LAT+211
            f["Pixel Data Quality 6 to 36"] = [[0, 1, 0], [0, 0, 0]]
        for band, lon, tb in ((10, LON+.05, 175.), (37, LON, LAT+211)):
            scene = read_scene(path, "H", band=band)
            fields = scene.horns[""]
            np.testing.assert_allclose(fields["lon"], lon)
            np.testing.assert_allclose(fields["H"], tb)
            self.assertFalse(fields["valid"][0, 1])
        with h5py.File(path, "w") as f:
            f["Latitude of Observation Point for 10.65"] = LAT
            f["Longitude of Observation Point for 10.65"] = LON
            f["Brightness Temperature (10.65GHz,H)"] = LAT+160
        scene = read_scene(path, "H", band=10)
        self.assertEqual(scene.instrument.band("H"), "10.65H")
        np.testing.assert_array_equal(scene.horns[""]["lat"], LAT)

    def test_low_jaxa_amsr3_quality(self):
        path = self.root / "low.h5"
        with h5py.File(path, "w") as f:
            for code in (10, 36):
                f[f"Latitude_P{code}"], f[f"Longitude_P{code}"] = LAT+code, LON
                f[f"Tb_Ch{code}H"] = LAT+160+code
                f[f"Tb_Ch{code}H_Quality"] = [[0, 1, 0], [0, 0, 0]]
        for band, code in ((10, 10), (37, 36)):
            fields = read_scene(path, "H", band=band).horns[""]
            np.testing.assert_array_equal(fields["lat"], LAT+code)
            np.testing.assert_array_equal(fields["H"], LAT+160+code)
            self.assertFalse(fields["valid"][0, 1])

    def test_low_tc_primed_and_mwi(self):
        path = self.root / "low.nc"
        with h5py.File(path, "w") as f:
            f["overpass_metadata/instrument_name"] = b"GMI"
            for i, freq in enumerate((10.65, 36.64)):
                g = f.create_group(f"passive_microwave/S{i}")
                g["latitude"], g["longitude"], g[f"TB_{freq}H"] = LAT+i, LON, LAT+180+i
        for i, band in enumerate((10, 37)):
            fields = read_scene(path, "H", band=band).horns[""]
            np.testing.assert_array_equal(fields["lat"], LAT+i)
            np.testing.assert_array_equal(fields["H"], LAT+180+i)
        with h5py.File(path, "w") as f:
            f["BandFrequency"], f["ChanFrequency"] = [10.65, 36.5], [36.64, 10.7, 10.7]
            f["ChanPolarization"] = [b"H", b"V", b"H"]
            f["Latitude"], f["Longitude"] = [LAT, LAT+1], [LON, LON+1]
            f["BrightnessTemperature"] = [LAT+201, LAT+220, LAT+200]
            f["QualityFlag"] = np.array([[[0, 1, 0], [0, 0, 0]]]*2, dtype="u1")
        for i, band in enumerate((10, 37)):
            scene = read_scene(path, "H", band=band)
            fields = scene.horns[""]
            self.assertEqual(scene.instrument.band("H"), ("10.7H", "37H")[i])
            np.testing.assert_array_equal(fields["H"], LAT+200+i)
            np.testing.assert_array_equal(fields["lat"], LAT+i)
            self.assertFalse(fields["valid"][0, 1])

    def test_low_amsr3_and_mwi_multi_frequency_selection(self):
        path = self.root / "amsr3_pps.h5"
        with h5py.File(path, "w") as f:
            f.attrs["FileHeader"] = "InstrumentName=AMSR3;"
            for gname, label, base in (
                    ("S1", "1) 10.25 GHz V-Pol 2) 10.25 GHz H-Pol", 110.),
                    ("S2", "1) 10.65 GHz V-Pol 2) 10.65 GHz H-Pol", 210.)):
                g = f.create_group(gname)
                g["Latitude"], g["Longitude"] = LAT, LON
                g["Tc"] = np.broadcast_to([base, base+1], (*LAT.shape, 2))
                g["Tc"].attrs["LongName"] = label
        scene = read_scene(path, "H", band=10)
        self.assertEqual(scene.instrument.frequency, 10.65)
        self.assertEqual(scene.instrument.band("H"), "10.65H")
        np.testing.assert_array_equal(scene.horns[""]["H"], 211.)

        # Without LongName, AMSR3 band=10 falls back to S2 index 1 (H).
        with h5py.File(path, "w") as f:
            f.attrs["FileHeader"] = "InstrumentName=AMSR3;"
            for gname, base in (("S1", 110.), ("S2", 220.)):
                g = f.create_group(gname)
                g["Latitude"], g["Longitude"] = LAT, LON
                g["Tc"] = np.broadcast_to([base, base+1], (*LAT.shape, 2))
        scene = read_scene(path, "H", band=10)
        self.assertEqual(scene.instrument.frequency, 10.65)
        self.assertEqual(scene.instrument.band("H"), "10.65H")
        np.testing.assert_array_equal(scene.horns[""]["H"], 221.)

        # WSF-M1 MWI PPS 1C with S4=36.75 GHz and S5=37.3 GHz selects S4 (closest to 36.75).
        mwi_pps = self.root / "mwi_pps.h5"
        with h5py.File(mwi_pps, "w") as f:
            f.attrs["FileHeader"] = "InstrumentName=MWI;SatelliteName=WSF-M1;"
            for gname, freq, base in (("S4", 36.75, 240.), ("S5", 37.3, 260.)):
                g = f.create_group(gname)
                g["Latitude"], g["Longitude"] = LAT, LON
                g["Tc"] = np.broadcast_to([base, base+1], (*LAT.shape, 2))
                g["Tc"].attrs["LongName"] = f"1) {freq} GHz V-Pol 2) {freq} GHz H-Pol"
        scene = read_scene(mwi_pps, "H", band=37)
        self.assertEqual(scene.instrument.frequency, 36.75)
        self.assertEqual(scene.instrument.band("H"), "37H")
        np.testing.assert_array_equal(scene.horns[""]["H"], 241.)

        # Two identical-frequency 36.75 GHz scan groups still fail loudly.
        with h5py.File(mwi_pps, "w") as f:
            f.attrs["FileHeader"] = "InstrumentName=MWI;SatelliteName=WSF-M1;"
            for gname in ("S4", "S5"):
                g = f.create_group(gname)
                g["Latitude"], g["Longitude"] = LAT, LON
                g["Tc"] = np.broadcast_to([240., 241.], (*LAT.shape, 2))
                g["Tc"].attrs["LongName"] = "1) 36.75 GHz V-Pol 2) 36.75 GHz H-Pol"
        with self.assertRaisesRegex(ValueError, "多个符合条件的扫描组"):
            read_scene(mwi_pps, "H", band=37)

        # Real-like NOAA MWI SDR with 10.85, 36.75, 37.3, 89.0 GHz.
        mwi_sdr = self.root / "mwi_sdr.h5"
        with h5py.File(mwi_sdr, "w") as f:
            f["BandFrequency"] = [10.85, 36.75, 37.3, 89.0]
            f["ChanFrequency"] = [10.85, 10.85, 36.75, 36.75, 37.3, 37.3, 89.0, 89.0]
            f["ChanPolarization"] = [b"V", b"H", b"V", b"H", b"V", b"H", b"V", b"H"]
            f["Latitude"] = [LAT, LAT+1, LAT+2, LAT+3]
            f["Longitude"] = [LON, LON+1, LON+2, LON+3]
            f["BrightnessTemperature"] = [LAT+100+i for i in range(8)]
            f["QualityFlag"] = np.zeros((4, *LAT.shape), dtype="u1")
        s10 = read_scene(mwi_sdr, "H", band=10)
        self.assertEqual(s10.instrument.frequency, 10.85)
        self.assertEqual(s10.instrument.band("H"), "10.85H")
        np.testing.assert_array_equal(s10.horns[""]["H"], LAT+101)
        np.testing.assert_array_equal(s10.horns[""]["lat"], LAT)
        s37 = read_scene(mwi_sdr, "H", band=37)
        self.assertEqual(s37.instrument.frequency, 36.75)
        self.assertEqual(s37.instrument.band("H"), "37H")
        np.testing.assert_array_equal(s37.horns[""]["H"], LAT+103)
        np.testing.assert_array_equal(s37.horns[""]["lat"], LAT+1)
        pair = read_scene(mwi_sdr, "COLOR", band=37).horns[""]
        np.testing.assert_array_equal(pair["lat"], LAT+1)
        np.testing.assert_array_equal(pair["V"], LAT+102)
        np.testing.assert_array_equal(pair["H"], LAT+103)

        # Tied minimum frequency delta in MWI SDR raises ValueError.
        with h5py.File(mwi_sdr, "w") as f:
            f["BandFrequency"] = [36.65, 36.85]
            f["ChanFrequency"] = [36.65, 36.85]
            f["ChanPolarization"] = [b"H", b"H"]
            f["Latitude"] = [LAT, LAT+1]
            f["Longitude"] = [LON, LON+1]
            f["BrightnessTemperature"] = [LAT+200, LAT+201]
        with self.assertRaisesRegex(ValueError, "缺少唯一的"):
            read_scene(mwi_sdr, "H", band=37)

        # TC PRIMED containing both TB_10.25H and TB_10.65H ignores 10.25H and reads 10.65H.
        primed = self.root / "primed.nc"
        with h5py.File(primed, "w") as f:
            f["overpass_metadata/instrument_name"] = b"AMSR3"
            g0 = f.create_group("passive_microwave/S1")
            g0["latitude"], g0["longitude"], g0["TB_10.25H"] = LAT, LON, LAT+150
            g1 = f.create_group("passive_microwave/S2")
            g1["latitude"], g1["longitude"], g1["TB_10.65H"] = LAT+1, LON, LAT+190
        scene = read_scene(primed, "H", band=10)
        self.assertEqual(scene.instrument.frequency, 10.65)
        self.assertEqual(scene.instrument.band("H"), "10.65H")
        np.testing.assert_array_equal(scene.horns[""]["H"], LAT+190)
        np.testing.assert_array_equal(scene.horns[""]["lat"], LAT+1)

    def test_class_rejects_low_before_decoding(self):
        for band in (10, 37):
            for name in ("test.NS", "test.NS.gz"):
                with self.assertRaisesRegex(ValueError, "PPS 1C 或 TC PRIMED"):
                    read_scene(self.root/name, "H", band=band)

    def test_npz(self):
        path = self.root / "scene.npz"
        time = "2026-01-26T02:44:00Z"
        valid = [[1, 0, 1], [1, 1, 1]]
        np.savez(path, lat_A=LAT, lon_A=LON, H_A=[[240, 241, 999], [242, 243, 244]],
                 V_A=LAT + 250, valid_A=valid, sensor="AMSR2", overpass_utc=time,
                 chart_center_latlon=[10, 240])

        scene = read_scene(path, "PCT")

        self.assertEqual((scene.product, scene.instrument.key), ("NPZ", "amsr2"))
        self.assertIsNone(scene.low_horns)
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
                self.assertIsNone(scene.low_horns)
                self.assertEqual((scene.time_utc, scene.instrument.footprint), (date, footprint))
                np.testing.assert_array_equal(scene.horns[""]["V"], 260)
                np.testing.assert_array_equal(scene.horns[""]["H"], 240)

    def test_pps_low_pair_and_join(self):
        for sensor, main, low, freq in (("AMSR2", "S5", "S4", "36.5"),
                                         ("AMSR3", "S6", "S5", "36.5"),
                                         ("SSMIS", "S4", "S2", "37.0"),
                                         ("GMI", "S1", "S1", "36.64")):
            with self.subTest(sensor=sensor):
                path = self.root / f"{sensor}.h5"
                with h5py.File(path, "w") as f:
                    f.attrs["FileHeader"] = f"InstrumentName={sensor};SatelliteName=F18;"
                    g = f.create_group(main)
                    g["Latitude"], g["Longitude"] = LAT, LON
                    if low != main:
                        g["Tc"] = np.broadcast_to([260., 240.], (*LAT.shape, 2))
                        g = f.create_group(low)
                        g["Latitude"], g["Longitude"] = LAT+1, LON+1
                    values = [180., 235.] if main != low else [180., 235., 260., 240.]
                    g["Tc"] = np.broadcast_to(values, (*LAT.shape, len(values)))
                    label = f"1) {freq} GHz H-Pol and 2) {freq} GHz\n V-Pol"
                    if main == low:
                        label += " 3) 89 GHz V-Pol 4) 89 GHz H-Pol"
                    g["Tc"].attrs["LongName"] = label
                    g["Quality"] = [[0, 3, 1], [117, 0, 0]]
                    clock = g.create_group("ScanTime")
                    for name, value in zip(("Year", "Month", "DayOfMonth", "Hour", "Minute", "Second"),
                                           (2026, 12, 15, 15, 5, 31)):
                        clock[name] = [value, value]
                for channel in ("H", "V"):
                    self.assertIsNone(read_scene(path, channel).low_horns)
                scene = read_scene(path, "PCT")
                fields = scene.low_horns[""]
                np.testing.assert_array_equal(fields["lat"], LAT if low == main else LAT+1)
                np.testing.assert_array_equal(fields["H"], 180.)
                np.testing.assert_array_equal(fields["V"], 235.)
                np.testing.assert_array_equal(fields["valid"], [[True, False, True], [True, True, True]])
                self.assertEqual(fields["scan_utc"][1], np.datetime64("2026-12-15T15:05:31"))
                self.assertEqual(next(iter(scene.horns.values()))["H"][0, 0], 240.)
                with h5py.File(path, "r+") as f:
                    f[low+"/Tc"].attrs["LongName"] = label.replace(f"2) {freq}", "2) 36.0")
                partial = read_scene(path, "PCT")
                self.assertIsNone(partial.low_horns)
                if sensor == "GMI":
                    joined = concat_scenes([scene, scene])
                    self.assertEqual(joined.low_horns[""]["H"].shape, (4, 3))
                    self.assertEqual(joined.low_horns[""]["scan_utc"].shape, (4,))
                    self.assertIsNone(concat_scenes([scene, partial]).low_horns)

    def test_jaxa_low_navigation_and_quality(self):
        path = self.root / "amsr2.h5"
        with h5py.File(path, "w") as f:
            f.attrs["CoRegistrationParameterA1"] = "6G-0.3,36G-1.0"
            f.attrs["CoRegistrationParameterA2"] = "36G-0.0"
            for key, data in (("Latitude", LAT), ("Longitude", LON)):
                f[key+" of Observation Point for 89A"] = np.repeat(data, 2, axis=1)
            f["Longitude of Observation Point for 89A"][:, 1::2] = LON+.05
            for pol in "VH":
                f[f"Brightness Temperature (89.0GHz-A,{pol})"] = np.repeat(LAT+240, 2, axis=1)
                f[f"Brightness Temperature (36.5GHz,{pol})"] = np.full(LAT.shape, 22200, dtype="u2")
            f["Pixel Data Quality 6 to 36"] = [[0, 0, 1], [0, 0, 0]]
        self.assertIsNone(read_scene(path, "H").low_horns)
        low = read_scene(path, "PCT").low_horns[""]
        np.testing.assert_allclose(low["lon"], LON+.05)
        np.testing.assert_allclose(low["lat"], LAT)
        np.testing.assert_allclose(low["H"], 222.)
        self.assertFalse(low["valid"][0, 2])
        with h5py.File(path, "r+") as f:
            del f["Brightness Temperature (36.5GHz,H)"]
        self.assertIsNone(read_scene(path, "PCT").low_horns)

        path = self.root / "amsr3.h5"
        with h5py.File(path, "w") as f:
            f["Latitude_P89A"], f["Longitude_P89A"] = LAT, LON
            f["Latitude_P36"], f["Longitude_P36"] = LAT+1, LON+1
            for pol in "VH":
                f["Tb_Ch89A"+pol] = LAT+240
                f["Tb_Ch36"+pol] = LAT+210
            f["Tb_Ch36V_Quality"] = [[0, 1, 0], [0, 0, 0]]
        self.assertIsNone(read_scene(path, "V").low_horns)
        low = read_scene(path, "PCT").low_horns[""]
        np.testing.assert_array_equal(low["lat"], LAT+1)
        np.testing.assert_array_equal(low["V"], LAT+210)
        self.assertFalse(low["valid"][0, 1])
        pair = read_scene(path, "COLOR", band=37).horns[""]
        for key in ("lat", "lon", "V", "H", "valid"):
            np.testing.assert_array_equal(pair[key], low[key])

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
                g["Quality"] = np.array([[0, -99, 2], [1, 118, 3]], dtype="i1")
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
            np.testing.assert_array_equal(fields["valid"], [[1, 0, 0], [1, 1, 0]])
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
            scan["TB_91.665V"] = np.full(LAT.shape, 260)
            low = file.create_group("passive_microwave/S2")
            low["latitude"], low["longitude"] = LAT+1, LON+1
            low["TB_37.0H"], low["TB_37.0V"] = LAT+170, LAT+220

        scene = read_scene(path, "H")

        self.assertEqual((scene.product, scene.instrument.key), ("NOAA TC PRIMED", "f18"))
        self.assertEqual(scene.center, (-9.5, -163.75))
        self.assertEqual(scene.time_utc, "2023-11-14T22:13:20+00:00")
        self.assertIsNone(scene.low_horns)
        low = read_scene(path, "PCT").low_horns[""]
        np.testing.assert_array_equal(low["lat"], LAT+1)
        np.testing.assert_array_equal(low["H"], LAT+170)
        with h5py.File(path, "r+") as file:
            del file["passive_microwave/S2/TB_37.0V"]
        self.assertIsNone(read_scene(path, "PCT").low_horns)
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
                self.assertIsNone(scene.low_horns)
                self.assertEqual(scene.time_utc, "2026-01-26T02:44:00+00:00")
                fields = scene.horns[""]
                self.assertEqual(fields["lat"].shape, (1, 180))
                np.testing.assert_allclose(fields["lat"][0, :4], [np.nan, 10.25, np.nan, 10.5])
                np.testing.assert_allclose(fields["lon"][0, :4], [np.nan, -120.5, np.nan, -120.75])
                np.testing.assert_allclose(fields["V"][0, :4], [np.nan, 248.15, np.nan, 273.15])
                np.testing.assert_allclose(fields["H"][0, :4], [np.nan, 223.15, np.nan, np.nan])
