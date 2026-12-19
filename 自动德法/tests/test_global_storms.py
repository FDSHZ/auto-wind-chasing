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


def rammb_index(*ids):
    return "\n".join(f'<a href="storm.asp?storm_identifier={sid}">{sid.upper()}</a>' for sid in ids)


def rammb_page(heading, rows, *, forecast=None):
    def render(items):
        body = "\n".join(
            f"<tr><td>{t}</td><td>{lat}</td><td>{lon}</td><td>{wind}</td></tr>"
            for t, lat, lon, wind in items)
        return (
            "<table><tr><td>Synoptic Time</td><td>Latitude</td><td>Longitude</td>"
            f"<td>Intensity</td></tr>{body}</table>")

    fcst = ""
    if forecast is not None:
        fcst = f"<h3>Forecast Track</h3>{render(forecast)}"
    return (
        f"<html><head><title>RAMMB: TC Real-Time: {heading}</title></head>"
        f"<body><h2>{heading}</h2>{fcst}<h3>Track History</h3>{render(rows)}</body></html>")


class GlobalStorms(unittest.TestCase):
    def test_text_position_and_issue(self):
        items = list(hsd.jtwc_fixes(WEST, NOW))
        self.assertEqual(items, [("91W", "INVEST", NOW.replace(hour=3), (11.5, 125.5)),
                                 ("93W", "INVEST", NOW.replace(hour=3), (13, 133))])
        self.assertEqual(list(hsd.jtwc_fixes(SOUTH, NOW))[0],
                         ("94P", "INVEST", NOW.replace(hour=4), (-11, -170)))

    def test_sources_and_aliases(self):
        nhc = hsd.NHC+"btk/"
        rammb = hsd.RAMMB+"storm.asp?storm_identifier="
        feeds = {
            hsd.JMA_BASE+"targetTc.json": "[]",
            hsd.JTWC_BASE+"rss/jtwc.rss": "<rss>wp0326web.txt</rss>",
            hsd.JTWC_BASE+"products/wp0326web.txt":
                "WP032026 (NAME) WARNING POSITION: 190000Z --- NEAR 10N 128E",
            hsd.JTWC_BASE+"products/abpwweb.txt": WEST,
            hsd.JTWC_BASE+"products/abioweb.txt": SOUTH,
            hsd.RAMMB+"index.asp": rammb_index(
                "wp912026", "wp912026", "wp922026", "sh942027", "io962026",
                "wp032026", "wp992026", "al022026", "ep012026"),
            rammb+"wp912026": rammb_page(
                "WP912026 - INVEST", [("2026-12-19 06:00", 10.0, 129.0, 25)],
                forecast=[("2026-12-20 06:00", 99.0, 99.0, 99)]),
            rammb+"wp922026": rammb_page(
                "WP922026 - INVEST", [("2026-12-19 00:00", 10.0, 128.0, 20)]),
            rammb+"wp032026": rammb_page(
                "WP032026 - Tropical Storm BETA",
                [("2026-12-19 06:00", 10.0, 128.5, 35),
                 ("2026-12-19 00:00", 10.0, 128.0, 20)],
                forecast=[("2026-12-20 00:00", 12.0, 127.0, 55)]),
            rammb+"sh942027": rammb_page(
                "SH942027 - INVEST", [("2026-12-19 00:00", -10.0, -171.0, 20)]),
            rammb+"io962026": rammb_page(
                "IO962026 - INVEST", [("2026-12-19 06:00", 10.0, 61.0, 25)]),
            rammb+"wp992026": rammb_page(
                "WP992026 - INVEST", [("2026-12-17 00:00", 10.0, 127.0, 20)]),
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
        self.assertNotIn(rammb+"al022026", seen)
        self.assertNotIn(rammb+"ep012026", seen)
        self.assertNotIn(nhc+"bal502026.dat", seen)
        self.assertEqual(rows["91W"]["center"], [10, 129])
        self.assertEqual(rows["94P"]["center"], [-11, -170])
        self.assertEqual(rows["94P"]["season"], "2027")
        self.assertEqual(rows["97L"]["center"], [10, -60])
        self.assertEqual(rows["97L"]["source"], "NHC")
        self.assertEqual(rows["03W"]["name"], "BETA")
        self.assertEqual(rows["03W"]["center"], [10.0, 128.5])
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

        cp_html = rammb_page("CP902026 - INVEST", [("2026-12-19 06:00", 10.0, -168.0, 20)]).encode()
        with patch.object(hsd, "urlopen", side_effect=[OSError()]*4 + [BytesIO(cp_html)]) as get:
            fallback = hsd.online_track(cp)
        self.assertEqual(fallback["source"], "jtwc")
        self.assertEqual(fallback["points"][0]["status"], "DB")
        self.assertEqual([call.args[0] for call in get.call_args_list], [
            hsd.NHC+"btk/bcp902026.dat",
            "https://hurricanes.ral.ucar.edu/repository/data/bdecks_open/2026/bcp902026.dat",
            hsd.NHC+"archive/2026/bcp902026.dat.gz",
            hsd.NHC+"archive/2026/bcp902026.dat",
            f"{hsd.RAMMB}storm.asp?storm_identifier=cp902026"])

    def test_rammb_track_history_status_and_names(self):
        self.assertEqual(hsd.rammb_name("SH072027 - Tropical Cyclone (<34 kt) YANI", "sh072027"), "Yani")
        self.assertEqual(hsd.rammb_name("SH072027 - Tropical Cyclone (<34 kt) 07P", "sh072027"), "")
        self.assertEqual(hsd.rammb_name("SH072027 - Tropical Cyclone (<34 kt)", "sh072027"), "")
        self.assertEqual(hsd.rammb_name("WP012026 - 01W", "wp012026"), "")
        self.assertEqual(hsd.rammb_name("IO952026 - INVEST", "io952026"), "")

        html = rammb_page(
            "SH072027 - Tropical Cyclone (&lt;34 kt) YANI",
            [("2026-12-19 06:00", -9.0, 197.7, 70),
             ("2026-12-19 00:00", -9.4, -162.3, 40),
             ("2026-12-18 18:00", -9.8, -162.0, 28),
             ("2026-12-18 12:00", -10.0, -161.5, 15)],
            forecast=[("2026-12-20 00:00", -8.0, -164.0, 90)]).encode()
        storm = hsd.normalize_storm_number("SH072027")
        with patch.object(hsd, "urlopen", side_effect=[OSError(), BytesIO(html)]):
            track = hsd.online_track(storm)
        self.assertEqual(track["storm"], "202707SH-Yani")
        self.assertEqual(track["source"], "jtwc")
        self.assertEqual([p["status"] for p in track["points"]], ["DB", "TD", "TS", "TY"])
        self.assertEqual([p["wind_kt"] for p in track["points"]], [15, 28, 40, 70])
        self.assertAlmostEqual(track["points"][-1]["lon"], -162.3)
        self.assertEqual([dt.tropical_point(p, "jtwc") for p in track["points"]],
                         [False, True, True, True])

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
