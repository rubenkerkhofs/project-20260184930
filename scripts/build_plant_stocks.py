"""
Coal stocks at Indian power plants from the CEA daily coal stock reports
(REVISION_NOTES.md section 28).

Source: Central Electricity Authority, Fuel Management Division, Daily Coal
Stock Report (npp.gov.in/public-reports/cea/daily/fuel/), one PDF per day,
available from mid-2024. For every station: mode of transport (PITHEAD, RAIL,
RAIL-SEA, ...), capacity, PLF of the month, normative stock (days), daily
requirement at 85% PLF, normative stock, actual stock (indigenous, import,
total), % of normative, receipt and consumption of the day.

The reports of the 1st and 15th of every month are downloaded (cached in
data/external/cea_coal/) and parsed with ``pdftotext -layout`` (poppler).
Days of stock = total stock / daily requirement at the month's PLF.

Writes data/processed/plant_stocks/:
  cea_stations.parquet   one row per station and report date
  monthly.csv            median days of stock and % of normative per month,
                         pithead and other stations (also all stations)
  station_offsets.csv    persistent level of every station relative to its group
                         (median log ratio to the group's monthly median)
  rail_lag.csv           seasonal rail lag: receipts of rail-fed vs pithead stations
  manifest.json

Usage::

    python scripts/build_plant_stocks.py                # 2024-07 .. last full month
    python scripts/build_plant_stocks.py --start 2024-07 --end 2026-10
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prisk import paths  # noqa: E402

URL = "https://npp.gov.in/public-reports/cea/daily/fuel/{d:%d-%m-%Y}/dailyCoal1-{d:%Y-%m-%d}.pdf"
CACHE = paths.EXTERNAL / "cea_coal"
OUT = paths.PROCESSED / "plant_stocks"
DAYS = (1, 15)

NUM = r"(-?[\d.]+)"
MODES = r"PITHEAD|RAIL-SEA-RAIL|RAIL-SEA-ROAD|RAIL-SEA|RAIL|ROAD|MGR|CONVEYOR|BELT"
# layouts: "<sl> <mode> <station> ..." (to mid-September 2026) and "<sl> <utility> <mode> <station> ..."
# (from mid-September 2026; critical stations marked with "*")
ROW = re.compile(
    r"^\s*(?P<sl>\d+)\s+(?:(?P<owner>[A-Z][A-Za-z0-9 .&()/-]*?)\s{2,})?(?P<mode>(?:[A-Z]+ )?(?:" + MODES + r"))"
    r"\s{2,}(?P<name>\S.*?)?\s{2,}(?P<cap>\d+)\s+(?P<plf>\d+)%\s+"
    r"(?P<norm_days>\d+)\s+" + "".join(rf"(?P<v{i}>-?[\d.]+)\s+" for i in range(5))
    + r"(?P<pct>\d+)%\s+(?:(?P<crit>\d+|\*)\s+)?(?P<receipt>-?[\d.]+)\s+(?P<consumption>-?[\d.]+)(?P<rest>.*)$")
COLS = ["daily_req_85", "norm_stock", "indigenous", "imported", "total"]


def download(day: date) -> Path | None:
    """The report of ``day`` (cached); None if the CEA has none for that day."""
    path = CACHE / f"dailyCoal1-{day:%Y-%m-%d}.pdf"
    missing = CACHE / f"dailyCoal1-{day:%Y-%m-%d}.missing"
    if path.exists():
        return path
    if missing.exists():
        return None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(URL.format(d=day), timeout=60) as r:
                content = r.read()
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                missing.touch()
                return None
            time.sleep(2 ** attempt)
        except OSError:
            time.sleep(2 ** attempt)
    else:
        return None
    if not content.startswith(b"%PDF"):
        missing.touch()
        return None
    path.write_bytes(content)
    time.sleep(1.0)  # be gentle with the server
    return path


def parse(path: Path, day: date) -> pd.DataFrame:
    text = subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True, text=True,
                          check=True).stdout
    rows, state, section = [], None, None
    lines = text.splitlines()
    for n, line in enumerate(lines):
        stripped = line.strip()
        if re.match(r"^[A-D]\.\s", stripped):
            section = stripped[:1]
        m = ROW.match(line)
        if not m:
            if stripped and re.fullmatch(r"[A-Z][A-Za-z &.]+", stripped) and stripped.upper() != stripped \
                    and "Total" not in stripped:
                state = stripped  # state headers are in title case ("Haryana")
            continue
        name = (m.group("name") or "").strip()
        if not name:  # name printed on the line above or below (wrapped)
            for k in (n - 1, n + 1):
                cand = lines[k].strip() if 0 <= k < len(lines) else ""
                if cand and not re.search(r"\d+%", cand) and "Total" not in cand:
                    name = cand
                    break
        values = [float(m.group(f"v{i}")) for i in range(5)]
        rows.append({"date": day, "section": section, "state": state, "station": name,
                     "owner": (m.group("owner") or "").strip(), "mode": m.group("mode").strip().split()[-1],
                     "capacity_mw": int(m.group("cap")),
                     "plf": int(m.group("plf")) / 100, "norm_days": int(m.group("norm_days")),
                     **dict(zip(COLS, values)), "pct_normative": int(m.group("pct")) / 100,
                     "receipt": float(m.group("receipt")), "consumption": float(m.group("consumption"))})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["daily_req_plf"] = t.daily_req_85 * t.plf / 0.85
    t["days_of_stock"] = t.total / t.daily_req_plf.where(t.daily_req_plf > 0)
    t["pithead"] = t["mode"].eq("PITHEAD")
    # CEA definition: critical if the stock is below 25% of the normative stock (or under 3 days)
    t["critical"] = (t.pct_normative < 0.25) | (t.days_of_stock < 3)
    return t


def monthly(t: pd.DataFrame) -> pd.DataFrame:
    """Median days of stock and % of normative per calendar month (stations in operation)."""
    t = t[(t.plf > 0.05) & t.days_of_stock.notna() & (t.section == "A")].copy()
    t["month"] = pd.to_datetime(t.date).dt.month
    out = []
    for group, g in [("all", t), ("pithead", t[t.pithead]), ("other", t[~t.pithead])]:
        s = g.groupby("month").agg(days_median=("days_of_stock", "median"),
                                   days_p25=("days_of_stock", lambda x: x.quantile(0.25)),
                                   days_p75=("days_of_stock", lambda x: x.quantile(0.75)),
                                   pct_normative_median=("pct_normative", "median"),
                                   share_critical=("critical", "mean"),
                                   stations=("station", "nunique"), reports=("date", "nunique"))
        out.append(s.assign(group=group).reset_index())
    return pd.concat(out, ignore_index=True)


def station_offsets(t: pd.DataFrame) -> pd.DataFrame:
    """Persistent level of every station relative to its group: median over the report dates of
    log(days of stock / median of its group in that month)."""
    t = t[(t.plf > 0.05) & (t.days_of_stock > 0) & (t.section == "A")].copy()
    t["month"] = pd.to_datetime(t.date).dt.month
    t["group"] = np.where(t.pithead, "pithead", "other")
    med = t.groupby(["group", "month"]).days_of_stock.transform("median")
    t["log_offset"] = np.log(t.days_of_stock / med)
    out = t.groupby(["station", "group"]).agg(log_offset=("log_offset", "median"), reports=("date", "nunique"))
    return out[out.reports >= 6].reset_index()


MONTH_DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def rail_lag(t: pd.DataFrame) -> pd.DataFrame:
    """Seasonal rail lag (days of burn) from the receipts of rail-fed and pithead stations.

    Per calendar month, the coal received relative to the coal burnt (sums over the stations and report
    dates) by rail-fed stations (RAIL, RAIL-SEA, ...) and by pithead stations (conveyor, merry-go-round:
    the same mines, no mainline rail). The rail deficit d_m = 1 - ratio_rail / ratio_pithead, minus its
    annual mean (over the sample rail-fed stations ran their stocks down relative to pithead stations, a
    trend, not a season), accumulates over the months; the lag is that cumulative sum minus its minimum
    (zero in the best month): coal on its way that has not arrived, in days of burn, at the month ends.
    """
    t = t[(t.section == "A") & (t.plf > 0.05) & (t.consumption > 0)].copy()
    t["month"] = pd.to_datetime(t.date).dt.month
    t["kind"] = np.where(t["mode"].eq("PITHEAD"), "pithead", np.where(t["mode"].str.startswith("RAIL"), "rail", "other"))
    g = t.groupby(["kind", "month"])[["receipt", "consumption"]].sum()
    ratio = (g.receipt / g.consumption).unstack("kind")
    deficit = (1 - ratio["rail"] / ratio["pithead"]).loc[range(1, 13)]
    seasonal = deficit - np.average(deficit, weights=MONTH_DAYS)
    cumulative = np.cumsum(seasonal.to_numpy() * MONTH_DAYS)
    return pd.DataFrame({"month": range(1, 13), "ratio_rail": ratio["rail"].loc[range(1, 13)].to_numpy(),
                         "ratio_pithead": ratio["pithead"].loc[range(1, 13)].to_numpy(),
                         "deficit": deficit.to_numpy(), "seasonal_deficit": seasonal.to_numpy(),
                         "lag_days_month_end": cumulative - cumulative.min()})


def main() -> int:
    parser = argparse.ArgumentParser(description="CEA daily coal stock reports -> plant stocks.")
    parser.add_argument("--start", default="2024-07")
    parser.add_argument("--end", default=None, help="last month (default: last full month)")
    args = parser.parse_args()
    start = pd.Period(args.start, "M")
    end = pd.Period(args.end, "M") if args.end else pd.Period(date.today(), "M") - 1
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    frames, used = [], []
    for month in pd.period_range(start, end, freq="M"):
        for d in DAYS:
            day = date(month.year, month.month, d)
            path = download(day)
            if path is None:
                print(f"  {day}: no report")
                continue
            t = parse(path, day)
            print(f"  {day}: {len(t)} stations")
            if len(t):
                frames.append(t)
                used.append(path)
    stations = pd.concat(frames, ignore_index=True)
    stations.to_parquet(OUT / "cea_stations.parquet", index=False)
    profile = monthly(stations)
    profile.to_csv(OUT / "monthly.csv", index=False)
    station_offsets(stations).to_csv(OUT / "station_offsets.csv", index=False)
    rail_lag(stations).to_csv(OUT / "rail_lag.csv", index=False)
    manifest = {
        "source": "CEA Fuel Management Division, Daily Coal Stock Report (npp.gov.in)",
        "url_pattern": URL.replace("{d:%d-%m-%Y}", "DD-MM-YYYY").replace("{d:%Y-%m-%d}", "YYYY-MM-DD"),
        "days_of_month": list(DAYS), "first": str(stations.date.min()), "last": str(stations.date.max()),
        "reports": len(used), "rows": len(stations),
        "days_of_stock": "total stock / (daily requirement at 85% PLF x month PLF / 0.85)",
        "built": date.today().isoformat(),
        "sha256_reports": hashlib.sha256("".join(sorted(hashlib.sha256(p.read_bytes()).hexdigest()
                                                        for p in used)).encode()).hexdigest(),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(stations)} station rows from {len(used)} reports to {OUT.relative_to(paths.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
