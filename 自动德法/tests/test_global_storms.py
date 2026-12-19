"""Offline global bulletin, ATCF and manual disturbance fixtures."""
from contextlib import redirect_stdout
from datetime import datetime, timezone
import gzip
from io import BytesIO, StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dvorak_dt as dt
import dvorak_rules as rules
import hsd_inputs as hsd


NOW = rules.instant("2026-12-19T06:00Z")
WEST = """ABPW10 PGTW 190300
TROPICAL DISTURBANCE SUMMARY
(1) AN AREA OF CONVECTION (INVEST 91W) PREVIOUSLY LOCATED NEAR
10.1N 124.3E IS NOW LOCATED NEAR 11.5N 125.5E.
(2) AN AREA OF CONVECTION (INVEST 92W) PREVIOUSLY LOCATED NEAR 9N 121E.
(3) AN AREA OF CONVECTION (INVEST 93W) HAS PERSISTED NEAR 13N 133E."""
SOUTH = """ABIO10 PGTW 190400
TROPICAL DISTURBANCE SUMMARY
(1) AN AREA OF CONVECTION (INVEST 94P) HAS PERSISTED NEAR 11S 170W.
(2) AN AREA OF CONVECTION (INVEST 95B) HAS PERSISTED NEAR 12N 90E."""


def best(basin, number, lon, status="DB", time="2026121906", name="INVEST"):
    row = [basin, number, time, "", "BEST", "0", "100S" if basin == "SH" else "100N",
           lon, "25", "1005", status]
    return ", ".join(row + [""]*(27-len(row)) + [name])


def listing(*names):
    return "\n".join(f'<a href="{n}.dat">{n}.dat</a>  2026-12-19 05:34  2K' for n in names)


class GlobalStorms(unittest.TestCase):
    def test_text_position_and_issue(self):
        items = list(hsd.jtwc_fixes(WEST, NOW))
        self.assertEqual(items, [("91W", "INVEST", NOW.replace(hour=3), (11.5, 125.5)),
                                 ("93W", "INVEST", NOW.replace(hour=3), (13, 133))])
        self.assertEqual(list(hsd.jtwc_fixes(SOUTH, NOW))[0],
                         ("94P", "INVEST", NOW.replace(hour=4), (-11, -170)))

    def test_sources_and_aliases(self):
        nhc = hsd.NHC+"btk/"
        feeds = {
            hsd.JMA_BASE+"targetTc.json": "[]",
            hsd.JTWC_BASE+"rss/jtwc.rss": "<rss>wp0326web.txt</rss>",
            hsd.JTWC_BASE+"products/wp0326web.txt":
                "WP032026 (NAME) WARNING POSITION: 190000Z --- NEAR 10N 128E",
            hsd.JTWC_BASE+"products/abpwweb.txt": WEST,
            hsd.JTWC_BASE+"products/abioweb.txt": SOUTH,
            hsd.SSD: listing("bwp912026", "bsh942027", "bio962026", "bwp032026", "bwp992026")
                     + "\n bwp982026.dat 2026-12-05 06:00",
            hsd.SSD+"bwp912026.dat": best("WP", "91", "1290E"),
            hsd.SSD+"bwp032026.dat": best("WP", "03", "1285E", "TS", name="BETA"),
            hsd.SSD+"bsh942027.dat": best("SH", "94", "1710W", time="2026121900"),
            hsd.SSD+"bio962026.dat": best("IO", "96", "0610E"),
            hsd.SSD+"bwp992026.dat": best("WP", "99", "1270E", time="2026121700"),
            nhc: listing("bal972026", "bal982026", "bal992026", "bep012026", "bcp902026",
                         "bal022026", "bal502026", "bal962026"),
            nhc+"bal972026.dat": best("AL", "97", "600W")+"\n"+
                                best("AL", "97", "610W").replace("BEST", "CARQ"),
            nhc+"bal982026.dat": best("AL", "98", "450W", "TS", name="ALPHA"),
            nhc+"bal992026.dat": best("AL", "99", "500W", time="2026121800"),
            nhc+"bal962026.dat": best("AL", "96", "420W", time="2026121900"),
            nhc+"bal022026.dat": best("AL", "02", "420W", time="2026121900")+"\n"+
                                best("AL", "02", "430W", "HU", name="ALPHA"),
            nhc+"bep012026.dat": best("EP", "01", "1050W", "TS", name="ACE"),
            nhc+"bcp902026.dat": best("CP", "90", "1680W"),
        }
        seen = []

        def read(url):
            seen.append(url)
            return feeds[url]

        result = hsd.active_storms(read, NOW, disk_only=False)
        rows = {s["id"]: s for s in result["storms"]}
        self.assertEqual(len(rows), len(result["storms"]))
        self.assertEqual(set(rows), {"91W", "93W", "94P", "95B", "96A", "03W",
                                     "97L", "02L", "01E", "90C"})
        self.assertNotIn(hsd.SSD+"bwp982026.dat", seen)
        self.assertNotIn(nhc+"bal502026.dat", seen)
        self.assertEqual(rows["91W"]["center"], [10, 129])
        self.assertEqual(rows["94P"]["center"], [-11, -170])
        self.assertEqual(rows["94P"]["season"], "2027")
        self.assertEqual(rows["97L"]["center"], [10, -60])
        self.assertEqual(rows["97L"]["source"], "NHC")
        self.assertEqual(rows["03W"]["name"], "BETA")
        disk = {s["id"] for s in hsd.active_storms(read, NOW)["storms"]}
        self.assertTrue({"91W", "94P", "95B", "90C"} <= disk)
        self.assertTrue({"01E", "97L", "02L"}.isdisjoint(disk))

    def test_atlantic_archive(self):
        storm = hsd.normalize_storm_number("AL092026")
        self.assertEqual(storm, hsd.normalize_storm_number("202609L"))
        self.assertEqual(hsd.normalize_storm_number("97L", year=2026).code, "202697L")
        payload = gzip.compress(best("AL", "09", "530W", "HU", name="ALPHA").encode())
        with patch.object(hsd, "urlopen", side_effect=[OSError(), OSError(), BytesIO(payload)]) as get:
            track = hsd.online_track(storm)
        self.assertEqual(track["storm"], "202609L-Alpha")
        self.assertEqual(track["source"], "nhc")
        self.assertEqual([call.args[0] for call in get.call_args_list], [
            hsd.NHC+"btk/bal092026.dat",
            "https://hurricanes.ral.ucar.edu/repository/data/bdecks_open/2026/bal092026.dat",
            hsd.NHC+"archive/2026/bal092026.dat.gz"])

    def test_ep_and_cp_nhc_archive(self):
        ep = hsd.normalize_storm_number("EP202015")
        self.assertEqual(ep.code, "201520E")
        ep_gz = gzip.compress(best("EP", "20", "1050W", "HU", time="2015102306", name="PATRICIA").encode())
        with patch.object(hsd, "urlopen", side_effect=[OSError(), OSError(), BytesIO(ep_gz)]) as get:
            track = hsd.online_track(ep)
        self.assertEqual(track["storm"], "201520E-Patricia")
        self.assertEqual(track["source"], "nhc")
        self.assertEqual([call.args[0] for call in get.call_args_list], [
            hsd.NHC+"btk/bep202015.dat",
            "https://hurricanes.ral.ucar.edu/repository/data/bdecks_open/2015/bep202015.dat",
            hsd.NHC+"archive/2015/bep202015.dat.gz"])

        cp = hsd.normalize_storm_number("202690C")
        self.assertEqual(cp.basin, "cp")
        cp_dat = best("CP", "90", "1680W").encode()
        with patch.object(hsd, "urlopen", side_effect=[BytesIO(cp_dat)]) as get:
            track = hsd.online_track(cp)
        self.assertEqual(track["source"], "nhc")
        self.assertEqual([call.args[0] for call in get.call_args_list], [hsd.NHC+"btk/bcp902026.dat"])

        with patch.object(hsd, "urlopen", side_effect=[OSError()]*4 + [BytesIO(cp_dat)]) as get:
            fallback = hsd.online_track(cp)
        self.assertEqual(fallback["source"], "jtwc")
        self.assertEqual([call.args[0] for call in get.call_args_list], [
            hsd.NHC+"btk/bcp902026.dat",
            "https://hurricanes.ral.ucar.edu/repository/data/bdecks_open/2026/bcp902026.dat",
            hsd.NHC+"archive/2026/bcp902026.dat.gz",
            hsd.NHC+"archive/2026/bcp902026.dat",
            hsd.SSD+"bcp902026.dat"])

    def test_manual_even_when_offline(self):
        for answer, mode in (("", "--track"), ("w 20", "--watch"), ("l", "--live")):
            selected = {}
            before = datetime.now(timezone.utc)
            with (patch.object(hsd, "active_storms", return_value=dict(status="offline", storms=[])),
                  patch.object(rules, "load_history", return_value=(None, [])), redirect_stdout(StringIO()),
                  patch("builtins.input", side_effect=["0", "10.5 135", "Raw", answer])):
                options = dt.interactive_args("1", selected=selected)
                self.assertIsNone(dt.latest_advisory("Raw", selected))
            self.assertIn(mode, options)
            self.assertIn("Raw", options)
            self.assertEqual(selected["center"], [10.5, 135])
            self.assertLessEqual(before, rules.instant(selected["utc"]))
            self.assertLessEqual(rules.instant(selected["utc"]), datetime.now(timezone.utc))
