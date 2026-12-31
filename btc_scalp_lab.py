#!/usr/bin/env python3
"""Single-file BTC perpetuals scalping research & forward paper-probe lab.

Modes:
  python btc_scalp_lab.py --mode test
  python btc_scalp_lab.py --mode smoke
  python btc_scalp_lab.py --mode wfo
  python btc_scalp_lab.py --mode full
  python btc_scalp_lab.py --mode live --minutes 60

Research and paper-trading only. Zero exchange trading keys or order endpoints.
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import heapq
import io
import json
import math
import os
import sys
import time
import unittest
import zipfile
import zlib
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
import yaml
from scipy.stats import beta, kurtosis, norm, skew
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

# =============================================================================
# Embedded default configuration (override optionally with --config file.yaml)
# =============================================================================
DEFAULT_CONFIG_YAML = """
start: "2026-08-01"
end: "2026-12-01"
smoke_days: 2
cache_mb: 3500
object_mb: 180
chd_hours: 24
fresh_tail_minutes: 30
rest_trade_pages: 12
bookticker_archive: true
seed: 61231

execution:
  bucket_ms: 250
  archive_publication_ms: 250
  oi_publication_minutes: 5
  max_wait_ms: 5000
  latency_ms: 500
  ttl_ms: 5000
  spread_proxy_bps: 2.0
  slip_min_bps: 1.0
  slip_max_bps: 5.0
  queue_touch: 0.30
  queue_touch_proxy: 0.0
  witness_participation: 0.25
  max_order_usd: 250
  isolated_leverage: 8
  gross_leverage_cap: 3
  fee_stress: [1.0, 1.5, 2.0]
  latency_stress_ms: [200, 500, 1500]

validation:
  train_days: 60
  test_days: 15
  rolling: true
  embargo_minutes: 30
  min_history_days: 90
  min_oos_days: 30
  fold_coverage: 0.80
  min_trades: 100
  dsr_gate: 0.95
  additional_trials: 0
  block_days: 5
  paths: 10000
  horizon_days: 60
  start_equity: 30
  target: 1000
  ruin: 5
  conservative_risk: 0.015
  aggressive_risk: 0.075
  kelly_fraction: 0.25
  kelly_max_risk: 0.03
  ratchet_at: 1.50
  ratchet_multiplier: 0.50
  scale_max_dd: 0.20
  scale_equities: [1000, 5000, 10000, 25000, 50000, 100000, 250000, 500000]

venues:
  binance_usdm:
    enabled: true
    maker: 0.00020
    taker: 0.00050
    bnb_maker: 0.00018
    bnb_taker: 0.00045
    minimum: 50
    step: 0.001
    tick: 0.10
    mmr: 0.004
    liquidation_fee: 0.0125
    funding_hours: 8
    native_rate: true
  hyperliquid:
    enabled: true
    maker: 0.00015
    taker: 0.00045
    minimum: 10
    step: 0.00001
    tick: 0.10
    hl_sz_decimals: 5
    mmr: 0.0125
    liquidation_fee: 0.0
    funding_hours: 1
    native_rate: false
  mexc_btcusdt:
    enabled: true
    maker: 0.0
    taker: 0.00020
    minimum: 0
    step: 0.0001
    tick: 0.10
    mmr: 0.005
    liquidation_fee: 0.0004
    funding_hours: 8
    native_rate: false
  mexc_promo:
    enabled: false
    maker: 0.0
    taker: 0.00010
    minimum: 0
    step: 0.0001
    tick: 0.10
    mmr: 0.005
    liquidation_fee: 0.0004
    funding_hours: 8
    native_rate: false
  bybit:
    enabled: false
    maker: 0.00020
    taker: 0.00055
    minimum: 100
    step: 0.001
    tick: 0.10
    mmr: 0.005
    liquidation_fee: 0.0
    funding_hours: 8
    native_rate: false
  okx:
    enabled: false
    maker: 0.00020
    taker: 0.00050
    minimum: 0
    step: 0.0001
    tick: 0.10
    mmr: 0.005
    liquidation_fee: 0.00050
    funding_hours: 8
    native_rate: false
"""

# =============================================================================
# Data layer (Try-Live-First + Automatic Fallbacks)
# =============================================================================
FAPI = "https://fapi.binance.com"
ARCHIVE = "https://data.binance.vision/data"
CHD = "https://api.cryptohftdata.com/v1"
OKX = "https://www.okx.com"
HL = "https://api.hyperliquid.xyz/info"
PUBLIC = (
    "wss://fstream.binance.com/public/stream?streams="
    "btcusdt@depth@100ms/btcusdt@bookTicker/btcusdt@rpiDepth@500ms"
)
MARKET = (
    "wss://fstream.binance.com/market/stream?streams="
    "btcusdt@aggTrade/!forceOrder@arr/btcusdt@markPrice@1s"
)
SYMBOL = "BTCUSDT"
MIN = 60_000
DAY = 1_440 * MIN
BAND = "BAND_DEPTH_ARCHIVE"
FULL = "FULL_L2_CRYPTOHFT"
BAR = "BARS_ONLY"
QUOTE = ["bid", "bsize", "ask", "asize", "pull"]
KCOL = {0: "t", 1: "o", 2: "h", 3: "l", 4: "c", 5: "v", 8: "n", 9: "tb"}
MCOL = {0: "t", 1: "o", 2: "h", 3: "l", 4: "c"}


def load_config(path: str | None = None) -> dict:
    if path:
        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return yaml.safe_load(DEFAULT_CONFIG_YAML)


def utc(x):
    ts = pd.Timestamp(x)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def ms(x) -> int:
    return int(utc(x).value // 1_000_000)


def epochs(x) -> np.ndarray:
    v = pd.to_numeric(x, errors="raise").to_numpy(dtype="int64")
    a = np.abs(v)
    return np.where(a >= 10**17, v // 10**6, np.where(a >= 10**14, v // 1000, v))


def has_csv_header(f) -> bool:
    pos = f.tell()
    line = f.readline()
    f.seek(pos)
    stripped = line.lstrip(b"\xef\xbb\xbf")
    return bool(stripped) and not stripped[:1].isdigit()


async def ws_probe(url: str) -> dict:
    start = time.monotonic()
    try:
        async with asyncio.timeout(5):
            async with connect(
                url,
                open_timeout=4,
                close_timeout=0.4,
                proxy=None,
                ping_interval=None,
            ):
                status = 101
    except Exception as e:
        status = getattr(getattr(e, "response", None), "status_code", None) or type(e).__name__
    return dict(
        endpoint=url.split("?")[0],
        status=status,
        latency_ms=round(1000 * (time.monotonic() - start), 1),
    )


class Fetcher:
    def __init__(self, cfg: dict, root: str = ".cache"):
        self.c = cfg
        self.root = Path(root)
        self.root.mkdir(exist_ok=True, parents=True)
        self.s = requests.Session()
        self.s.headers["User-Agent"] = "btc-scalp-lab/1 research-only"
        self.log: list[dict] = []
        self.chd_ready = 0.0
        self.chd_token: str | None = None

    def request(self, url, *, params=None, body=None, headers=None, quiet=False, **kw):
        start = time.monotonic()
        try:
            r = self.s.request(
                "POST" if body is not None else "GET",
                url,
                params=params,
                json=body,
                headers=headers,
                timeout=(5, 18),
                **kw,
            )
            status = r.status_code
        except requests.RequestException as e:
            r, status = None, type(e).__name__
        if not quiet or status != 200:
            self.log.append(
                dict(
                    endpoint=url,
                    status=status,
                    latency_ms=round(1000 * (time.monotonic() - start), 1),
                )
            )
        return r

    def js(self, url, params=None, body=None):
        r = self.request(url, params=params, body=body)
        if r is not None and r.ok:
            try:
                return r.json()
            except ValueError:
                self.log.append(dict(endpoint=url, status="INVALID_JSON"))
        return None

    async def probe(self):
        rest, public, market, wsapi = await asyncio.gather(
            asyncio.to_thread(self.js, FAPI + "/fapi/v1/time"),
            ws_probe(PUBLIC),
            ws_probe(MARKET),
            ws_probe("wss://ws-fapi.binance.com/ws-fapi/v1"),
        )
        self.log.extend([public, market, wsapi])
        return isinstance(rest, dict) and "serverTime" in rest, (
            public["status"] == market["status"] == 101
        )

    def prune(self):
        files = sorted(
            (p for p in self.root.glob("*.parquet") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
        )
        total = sum(p.stat().st_size for p in files)
        for p in files:
            if total <= self.c["cache_mb"] * 1024**2:
                break
            total -= p.stat().st_size
            p.unlink(missing_ok=True)
            p.with_suffix(".json").unlink(missing_ok=True)

    def download(self, url, dest: Path, *, checksum=False, params=None, headers=None) -> bool:
        expected = None
        if checksum:
            h = self.request(url + ".CHECKSUM", quiet=True)
            if h is None or not h.ok:
                return False
            words = h.text.split()
            if not words or len(words[0]) != 64:
                self.log.append(dict(endpoint=url, status="INVALID_CHECKSUM"))
                return False
            expected = words[0].lower()
        r = self.request(url, params=params, headers=headers, stream=True, quiet=True)
        if r is None:
            return False
        part = dest.with_suffix(".part")
        try:
            with r:
                if not r.ok:
                    if url.startswith(CHD) and r.status_code == 429:
                        try:
                            delay = max(1, int(r.headers.get("Retry-After", "60")))
                        except ValueError:
                            delay = 60
                        self.chd_ready = time.monotonic() + delay
                    return False
                digest, size = hashlib.sha256(), 0
                with part.open("wb") as f:
                    for chunk in r.iter_content(256 * 1024):
                        size += len(chunk)
                        if size > self.c["object_mb"] * 1024**2:
                            raise ValueError("OBJECT_SIZE_CAP")
                        f.write(chunk)
                        digest.update(chunk)
                actual = digest.hexdigest()
                if expected is not None and actual != expected:
                    raise ValueError("CHECKSUM_MISMATCH")
                part.replace(dest)
                self.log.append(
                    dict(
                        endpoint=url,
                        object=dest.name,
                        status=200,
                        sha256=actual,
                        publisher_verified=checksum,
                        bytes=size,
                    )
                )
                return True
        except (OSError, ValueError, requests.RequestException) as e:
            self.log.append(
                dict(
                    endpoint=url,
                    status=type(e).__name__,
                    detail=str(e)[:100] if isinstance(e, ValueError) else None,
                )
            )
            return False
        finally:
            part.unlink(missing_ok=True)

    def read_archive(self, market, kind, day, fn, *, interval=None, monthly=False):
        tag = day.strftime("%Y-%m" if monthly else "%Y-%m-%d")
        item = f"{SYMBOL}-{kind}" + (f"-{interval}" if interval else "") + f"-{tag}.zip"
        sub = f"/{interval}" if interval else ""
        url = f"{ARCHIVE}/{market}/{'monthly' if monthly else 'daily'}/{kind}/{SYMBOL}{sub}/{item}"
        path = self.root / f"{market.replace('/', '-')}-{item}"
        if not self.download(url, path, checksum=True):
            return None
        try:
            with zipfile.ZipFile(path) as zf:
                members = [
                    info for info in zf.infolist() if info.filename.endswith(".csv") and not info.is_dir()
                ]
                if len(members) != 1 or members[0].file_size > 12 * self.c["object_mb"] * 1024**2:
                    raise ValueError("INVALID_ZIP_MEMBER")
                with zf.open(members[0]) as f:
                    return fn(f)
        except (ValueError, KeyError, OSError, zipfile.BadZipFile, pd.errors.ParserError) as e:
            self.log.append(
                dict(endpoint=url, status="SCHEMA_OR_ZIP_ERROR", detail=type(e).__name__)
            )
            return None
        finally:
            path.unlink(missing_ok=True)

    def chd(self, hour, kind, fn):
        if time.monotonic() < self.chd_ready:
            return None
        if self.chd_token is None:
            key = os.getenv("CRYPTOHFTDATA_API_KEY")
            self.chd_token = ""
            if key:
                r = self.request(CHD + "/jwt-token", body={}, headers={"X-API-Key": key})
                if r is not None and r.ok:
                    try:
                        self.chd_token = r.json().get("jwt_token", "")
                    except ValueError:
                        pass
        if not self.chd_token:
            self.chd_ready = time.monotonic() + 1.1
        obj = f"binance_futures/{hour:%Y-%m-%d/%H}/{SYMBOL}_{kind}.parquet"
        path = self.root / f"{hour:%Y%m%d%H}-{kind}.raw"
        auth = {"Authorization": f"Bearer {self.chd_token}"} if self.chd_token else None
        if not self.download(CHD + "/download", path, params={"file": obj}, headers=auth):
            return None
        try:
            return fn(path)
        except (ValueError, KeyError, TypeError, OSError, OverflowError) as e:
            self.log.append(
                dict(endpoint="CHD:" + kind, status="SCHEMA_ERROR", detail=type(e).__name__)
            )
            return None
        finally:
            path.unlink(missing_ok=True)

    def chd_many(self, hour, jobs):
        out = []
        for kind, fn in jobs:
            if 0 < self.chd_ready - time.monotonic() < 2:
                time.sleep(max(0.0, self.chd_ready - time.monotonic()))
            out.append(self.chd(hour, kind, fn))
        return out


def csv_numeric(f, cols: dict) -> pd.DataFrame:
    header = has_csv_header(f)
    a = pd.read_csv(f, header=0 if header else None, usecols=list(cols))
    a.columns = list(cols.values())
    return a


def barframe(a) -> pd.DataFrame:
    if a is None or not len(a):
        return pd.DataFrame()
    a = a.copy()
    a.index = epochs(a.pop("t")) + MIN
    return a.astype(float).sort_index().loc[lambda z: ~z.index.duplicated(keep="last")]


def clock(x) -> np.ndarray:
    n = pd.to_numeric(x, errors="coerce")
    if n.notna().all():
        return epochs(n)
    return (pd.to_datetime(x, utc=True, errors="raise").astype("int64") // 1_000_000).to_numpy()


def align(a, index, lag=0, tolerance=0) -> pd.DataFrame:
    if a is None or a.empty:
        return pd.DataFrame(index=index)
    a = a.copy().sort_index()
    a = a.loc[~a.index.duplicated(keep="last")]
    a.index = a.index.astype("int64") + lag
    return a.reindex(index, method="ffill", tolerance=tolerance)


def bands(f) -> pd.DataFrame:
    a = pd.read_csv(f)
    t = clock(a.timestamp)
    a["b"] = pd.to_numeric(a.percentage).round(2)
    a["t"] = t
    w = a.pivot_table(index="t", columns="b", values="notional", aggfunc="last")
    return pd.DataFrame(
        {
            f"{s}{k}": w.get(sign * k, np.nan)
            for s, sign in [("bid", -1), ("ask", 1)]
            for k in [0.2, 1.0, 2.0, 5.0]
        },
        index=w.index,
    )


def oi(f) -> pd.DataFrame:
    a = pd.read_csv(f)
    return pd.DataFrame(
        {"oi": pd.to_numeric(a.sum_open_interest).to_numpy()},
        index=clock(a.create_time),
    )


def funding_csv(f) -> pd.DataFrame:
    a = pd.read_csv(f)
    return pd.DataFrame(
        {"rate": pd.to_numeric(a.last_funding_rate).to_numpy()},
        index=clock(a.calc_time),
    )


class Agg:
    """Bounded-memory daily aggregation. Tape index is the LEFT bucket edge."""

    def __init__(self, start: int, bucket: int, tape: bool):
        self.start, self.g, self.keep = start, bucket, tape
        self.n, self.v, self.d, self.pv, self.large = np.zeros((5, 1440))
        self.mx = np.zeros(1440)
        if tape:
            k = DAY // bucket
            self.p = np.full(k, np.nan)
            self.h = np.full(k, -np.inf)
            self.l = np.full(k, np.inf)
            self.buy = np.full(k, -np.inf)
            self.sell = np.full(k, np.inf)
            self.bq = np.zeros(k)
            self.sq = np.zeros(k)

    def add(self, t, p, q, maker):
        t, p, q, maker = map(np.asarray, (t, p, q, maker))
        good = (t >= self.start) & (t < self.start + DAY) & (p > 0) & (q > 0)
        t, p, q, maker = t[good], p[good], q[good], maker[good]
        if not len(t):
            return
        j = (t - self.start) // MIN
        signed = q * np.where(maker, -1, 1)
        for dst, weight in (
            (self.n, None),
            (self.v, q),
            (self.d, signed),
            (self.pv, p * q),
            (self.large, signed * (q >= 0.25)),
        ):
            dst += np.bincount(j, weights=weight, minlength=1440)
        np.maximum.at(self.mx, j, q)
        if not self.keep:
            return
        b = (t - self.start) // self.g
        u, first = np.unique(b, return_index=True)
        new = np.isnan(self.p[u])
        self.p[u[new]] = p[first[new]]
        np.maximum.at(self.h, b, p)
        np.minimum.at(self.l, b, p)
        for mask, extreme, quantity, op in (
            (~maker, self.buy, self.bq, np.maximum),
            (maker, self.sell, self.sq, np.minimum),
        ):
            i, zz, w = b[mask], p[mask], q[mask]
            if not len(i):
                continue
            touched = np.unique(i)
            old = extreme[touched].copy()
            op.at(extreme, i, zz)
            quantity[touched[old != extreme[touched]]] = 0
            eq = extreme[i] == zz
            np.add.at(quantity, i[eq], w[eq])

    def result(self):
        index = np.arange(self.start + MIN, self.start + DAY + MIN, MIN)
        flow = pd.DataFrame(
            dict(an=self.n, av=self.v, delta=self.d, pv=self.pv, large=self.large, maxq=self.mx),
            index=index,
        )
        if not self.keep:
            return flow, None
        j = np.flatnonzero(np.isfinite(self.p))
        tape = pd.DataFrame(
            {k: getattr(self, k)[j] for k in ("p", "h", "l", "buy", "sell", "bq", "sq")},
            index=self.start + j * self.g,
        )
        return flow, tape


def aggregate_csv(f, start: int, bucket: int, tape: bool):
    cols = {0: "id", 1: "p", 2: "q", 5: "t", 6: "m"}
    header = has_csv_header(f)
    a = Agg(start, bucket, tape)
    last_id, last_t = -1, -1
    for zz in pd.read_csv(f, usecols=list(cols), header=0 if header else None, chunksize=200_000):
        zz.columns = list(cols.values())
        t = epochs(zz.t)
        ids = pd.to_numeric(zz.id).to_numpy("int64")
        valid_id = ids >= 0
        t, ids, zz = t[valid_id], ids[valid_id], zz.loc[valid_id]
        if not len(t):
            continue
        if t[0] < last_t or (np.diff(t) < 0).any():
            raise ValueError("NON_MONOTONIC_TAPE")
        keep = (ids > last_id) & ~pd.Index(ids).duplicated()
        flag = zz.m.astype(str).str.lower()
        if not flag.isin(["true", "false", "1", "0"]).all():
            raise ValueError("UNKNOWN_TRADE_SIDE")
        a.add(
            t[keep],
            zz.p.to_numpy(float)[keep],
            zz.q.to_numpy(float)[keep],
            flag.isin(["true", "1"]).to_numpy()[keep],
        )
        last_id, last_t = max(last_id, int(ids.max())), int(t[-1])
    return a.result()


class Book:
    """Price-level state; no queue position and no RPI liquidity."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.level = [{}, {}]
        self.heap = [[], []]

    def update(self, side: int, p: float, q: float):
        levels = self.level[side]
        if q > 0:
            if p not in levels:
                heapq.heappush(self.heap[side], p * (-1 if side == 0 else 1))
            levels[p] = q
        else:
            levels.pop(p, None)
        if len(self.heap[side]) > 4 * len(levels) + 1024:
            self.heap[side] = [px * (-1 if side == 0 else 1) for px in levels]
            heapq.heapify(self.heap[side])

    def top(self):
        out = []
        for i in range(2):
            h, levels, s = self.heap[i], self.level[i], (-1 if i == 0 else 1)
            while h and h[0] * s not in levels:
                heapq.heappop(h)
            if not h:
                return None
            p = h[0] * s
            out.extend((p, levels[p]))
        return tuple(out) if out[0] < out[2] else None


def chd_book(path: Path) -> pd.DataFrame:
    cols = [
        "received_time",
        "event_type",
        "final_update_id",
        "prev_final_update_id",
        "side",
        "price",
        "quantity",
    ]
    b = Book()
    valid, prev, carry, ticks = False, None, None, {}
    empty = (np.nan,) * 5

    def apply_group(g, t, kind):
        nonlocal valid, prev
        t = int(t) // 1_000_000
        if kind == "snapshot":
            b.reset()
            valid = True
            prev = None
        elif kind == "update":
            x = g.prev_final_update_id.iloc[0]
            if not valid or pd.isna(x) or (prev is not None and int(x) != prev):
                valid = False
                ticks[t] = empty
                return
        else:
            return
        before = b.top()
        for side, p, q in zip(g.side, g.price, g.quantity):
            if side in ("bid", "ask"):
                b.update(0 if side == "bid" else 1, float(p), float(q))
        x = g.final_update_id.iloc[0]
        prev = None if pd.isna(x) else int(x)
        top = b.top()
        if top is None:
            ticks[t] = empty
            return
        pull = 0.0
        if before is not None and kind == "update":
            pb, qb, pa, qa = before
            pull = (1 - min(1, b.level[1].get(pa, 0) / qa)) - (
                1 - min(1, b.level[0].get(pb, 0) / qb)
            )
        ticks[t] = (*top, pull)

    for batch in pq.ParquetFile(path).iter_batches(batch_size=50_000, columns=cols):
        a = batch.to_pandas()
        if carry is not None:
            a = pd.concat([carry, a], ignore_index=True)
        if not len(a):
            continue
        split = a.received_time.searchsorted(a.received_time.iloc[-1], side="left")
        for (t, k), g in a.iloc[:split].groupby(["received_time", "event_type"], sort=False):
            apply_group(g, t, k)
        carry = a.iloc[split:].copy()
    if carry is not None and len(carry):
        for (t, k), g in carry.groupby(["received_time", "event_type"], sort=False):
            apply_group(g, t, k)
    return pd.DataFrame.from_dict(ticks, orient="index", columns=QUOTE).sort_index()


def chd_liq(path: Path) -> pd.DataFrame:
    cols = ["received_time", "side", "average_price", "last_filled_quantity"]
    a = pq.read_table(path, columns=cols).to_pandas()
    if a.empty:
        return pd.DataFrame(columns=["liq_signed", "liq_abs"])
    size = pd.to_numeric(a.average_price, errors="coerce") * pd.to_numeric(
        a.last_filled_quantity, errors="coerce"
    )
    rt = pd.to_numeric(a.received_time, errors="raise").to_numpy(dtype="int64")
    k = (rt // 60_000_000_000 + 1) * MIN
    s = np.where(a.side.astype(str).str.upper() == "BUY", size, -size)
    return pd.DataFrame(dict(liq_signed=s, liq_abs=size), index=k).groupby(level=0).sum()


def archive_quotes(f) -> pd.DataFrame:
    zz = csv_numeric(f, {1: "bid", 2: "bsize", 3: "ask", 4: "asize", 6: "t"})
    zz.index = epochs(zz.pop("t"))
    zz["pull"] = np.nan
    return zz.astype(float)


@dataclass
class FeedDay:
    start: int
    tier: str
    source: str
    frame: pd.DataFrame
    tape_path: Path | None
    quotes: pd.DataFrame
    funding: pd.DataFrame


def alt_candles(fetch: Fetcher, start: int, end: int):
    rows, cursor = [], end
    for _ in range(min(8, (end - start) // (100 * MIN) + 2)):
        j = fetch.js(
            OKX + "/api/v5/market/history-candles",
            dict(instId="BTC-USDT-SWAP", bar="1m", after=cursor, limit=100),
        )
        batch = j.get("data", []) if isinstance(j, dict) and j.get("code") == "0" else []
        if not batch:
            break
        rows.extend(x for x in batch if x[-1] == "1")
        new = min(int(x[0]) for x in batch)
        if not start < new < cursor:
            break
        cursor = new
    if rows:
        a = pd.DataFrame(rows).iloc[:, [0, 1, 2, 3, 4, 6]]
        a.columns = ["t", "o", "h", "l", "c", "v"]
        f = fetch.js(
            OKX + "/api/v5/public/funding-rate-history",
            dict(instId="BTC-USDT-SWAP", limit=100),
        )
        return "OKX", barframe(a), len(f.get("data", [])) if isinstance(f, dict) else 0
    j = fetch.js(
        HL,
        body=dict(
            type="candleSnapshot",
            req=dict(coin="BTC", interval="1m", startTime=start, endTime=end),
        ),
    )
    if isinstance(j, list) and j:
        a = barframe(pd.DataFrame(j)[["t", "o", "h", "l", "c", "v"]])
        f = fetch.js(HL, body=dict(type="fundingHistory", coin="BTC", startTime=start, endTime=end))
        return "HYPERLIQUID", a, len(f) if isinstance(f, list) else 0
    return "NONE", pd.DataFrame(), 0


def recent_tail(fetch: Fetcher, rest: bool) -> dict:
    """Bounded acquisition/coverage diagnostic, deliberately outside OOS."""
    end = ms(pd.Timestamp.now(tz="UTC").floor("min"))
    start = end - fetch.c["fresh_tail_minutes"] * MIN
    out = dict(data_tier=BAR, start_ms=start, end_ms=end)
    if rest:
        args = dict(symbol=SYMBOL, startTime=start, endTime=end - 1)
        bars = fetch.js(FAPI + "/fapi/v1/klines", args | {"interval": "1m", "limit": 1500})
        oi5 = fetch.js(FAPI + "/futures/data/openInterestHist", args | {"period": "5m", "limit": 500})
        fund = fetch.js(FAPI + "/fapi/v1/fundingRate", args | {"limit": 1000})
        n, done, cursor = 0, False, None
        for _ in range(fetch.c["rest_trade_pages"]):
            p = args if cursor is None else {"symbol": SYMBOL, "fromId": cursor}
            batch = fetch.js(FAPI + "/fapi/v1/aggTrades", p | {"limit": 1000})
            if not isinstance(batch, list):
                break
            n += sum(start <= int(x["T"]) < end for x in batch)
            if len(batch) < 1000 or int(batch[-1]["T"]) >= end:
                done = True
                break
            new = int(batch[-1]["a"]) + 1
            if cursor is not None and new <= cursor:
                break
            cursor = new
        if isinstance(bars, list) and len(bars) >= fetch.c["fresh_tail_minutes"] and done:
            return out | dict(
                data_source_used="BINANCE_REST",
                bars=len(bars),
                trades=n,
                oi=len(oi5) if isinstance(oi5, list) else 0,
                funding=len(fund) if isinstance(fund, list) else 0,
            )
        out["binance_partial_agg_rows"] = n
    hour = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=75)).floor("h")

    def count(path):
        return pq.ParquetFile(path).metadata.num_rows

    ob, li, tr = fetch.chd_many(
        hour, [("orderbook", count), ("liquidations", count), ("trades", count)]
    )
    if ob and tr:
        out["delayed_chd"] = dict(hour=str(hour), book_rows=ob, liquidation_rows=li, trade_rows=tr)
    name, a, nf = alt_candles(fetch, start, end)
    bars_count = int(((a.index > start) & (a.index <= end)).sum()) if not a.empty else 0
    return out | dict(data_source_used=name, bars=bars_count, funding_rows=nf)


def get_days(fetch: Fetcher, dates, rest: bool):
    c, e = fetch.c, fetch.c["execution"]
    fcache = {}
    chd_budget = max(0, int(c["chd_hours"]))
    first_chd = ms(dates[-1] + pd.Timedelta(days=1)) - chd_budget * 3_600_000
    days, manifest = [], []
    for day in dates:
        start = ms(day)
        ix = np.arange(start + MIN, start + DAY + MIN, MIN)

        def read(kind, fn, market="futures/um", interval=None, monthly=False):
            return fetch.read_archive(market, kind, day, fn, interval=interval, monthly=monthly)

        bar = barframe(read("klines", lambda f: csv_numeric(f, KCOL), interval="1m"))
        mark = barframe(read("markPriceKlines", lambda f: csv_numeric(f, MCOL), interval="1m"))
        pre = barframe(read("premiumIndexKlines", lambda f: csv_numeric(f, MCOL), interval="1m"))
        spot = barframe(read("klines", lambda f: csv_numeric(f, KCOL), market="spot", interval="1m"))
        dep, openint = read("bookDepth", bands), read("metrics", oi)
        mkey = day.strftime("%Y-%m")
        if mkey not in fcache:
            fcache[mkey] = read("fundingRate", funding_csv, monthly=True)
        fund = fcache[mkey]
        fund = (
            fund.loc[(fund.index >= start) & (fund.index < start + DAY)].copy()
            if fund is not None
            else pd.DataFrame(columns=["rate"])
        )
        if rest and start + DAY >= ms(pd.Timestamp.now(tz="UTC")) - 2 * DAY:
            zz = fetch.js(
                FAPI + "/fapi/v1/fundingRate",
                dict(symbol=SYMBOL, startTime=start, endTime=start + DAY - 1, limit=1000),
            )
            if isinstance(zz, list) and zz:
                a = pd.DataFrame(zz)
                fund = pd.DataFrame(
                    dict(
                        rate=pd.to_numeric(a.fundingRate).to_numpy(),
                        settle=pd.to_numeric(a.markPrice, errors="coerce").to_numpy(),
                    ),
                    index=a.fundingTime.to_numpy("int64"),
                )
        if not fund.empty:
            fund["settle"] = fund.get("settle", pd.Series(np.nan, index=fund.index))
            nearest = ((fund.index + 30_000) // MIN) * MIN + MIN
            fallback = mark.reindex(nearest).get("o", pd.Series(np.nan, index=nearest)).to_numpy()
            fund["official_mark"] = fund.settle.notna()
            fund["settle"] = np.where(fund.official_mark, fund.settle, fallback)
            fund = fund.sort_index().loc[lambda zz: ~zz.index.duplicated(keep="last")]

        tag = f"{day:%Y%m%d}-{e['bucket_ms']}ms-v1"
        tape_path = fetch.root / f"{tag}-tape.parquet"
        flow_path = fetch.root / f"{tag}-flow.parquet"
        cached = all(p.exists() for p in (tape_path, flow_path, tape_path.with_suffix(".json")))
        if cached:
            try:
                flow = pd.read_parquet(flow_path)
                provenance = json.loads(tape_path.with_suffix(".json").read_text(encoding="utf-8"))
                pq.ParquetFile(tape_path)
                fetch.log.extend(provenance)
                for p in (flow_path, tape_path):
                    os.utime(p, None)
            except (OSError, ValueError, TypeError):
                cached = False
        if not cached:
            offset = len(fetch.log)
            a = read("aggTrades", lambda f: aggregate_csv(f, start, e["bucket_ms"], True))
            s = read(
                "aggTrades",
                lambda f: aggregate_csv(f, start, e["bucket_ms"], False),
                market="spot",
            )
            flow = a[0] if a else pd.DataFrame(index=ix)
            if s:
                flow = flow.join(s[0].add_prefix("spot_"))
            if a and s:
                a[1].to_parquet(tape_path, index=True)
                flow.to_parquet(flow_path, index=True)
                tape_path.with_suffix(".json").write_text(
                    json.dumps(fetch.log[offset:]), encoding="utf-8"
                )
            elif a:
                a[1].to_parquet(tape_path, index=True)
            else:
                tape_path = None

        quotes = pd.DataFrame(columns=QUOTE, dtype=float)
        liq = pd.DataFrame(index=ix)
        hours = []
        for h in range(24):
            ht = start + h * 3_600_000
            if ht < first_chd or chd_budget <= 0:
                continue
            chd_budget -= 1
            hour = day + pd.Timedelta(hours=h)
            q, l_df = fetch.chd_many(hour, [("orderbook", chd_book), ("liquidations", chd_liq)])
            hours.append((h, q, l_df))
        available = [x for x in hours if x[1] is not None and not x[1].empty]
        full = False
        if len(available) == 24:
            q = pd.concat([x[1] for x in available]).sort_index()
            q = q.loc[~q.index.duplicated(keep="last")]
            full = align(q, ix, lag=1, tolerance=3000).bid.notna().mean() >= 0.99
            if full:
                quotes = q
                parts = [x[2] for x in available if x[2] is not None]
                if parts:
                    liq = pd.concat(parts).groupby(level=0).sum().reindex(ix)
                    for h, _, l0 in available:
                        if l0 is not None:
                            take = (ix > start + h * 3_600_000) & (ix <= start + (h + 1) * 3_600_000)
                            liq.loc[take] = liq.loc[take].fillna(0.0)
        if not full and c["bookticker_archive"]:
            q = read("bookTicker", archive_quotes)
            if q is not None:
                quotes = q.sort_index()
        tier = FULL if full else (BAND if dep is not None and not dep.empty else BAR)
        source = "BINANCE_VISION+CRYPTOHFTDATA" if full else "BINANCE_VISION"
        e_lag = e["archive_publication_ms"]
        a = bar.reindex(ix).join(mark.reindex(ix).add_prefix("mark_")).join(flow.reindex(ix))
        a = a.join(spot.reindex(ix).add_prefix("s_"))
        a = a.join(
            pre.reindex(ix)[["c"]].rename(columns={"c": "premium"})
            if "c" in pre
            else pd.DataFrame(index=ix)
        )
        a = a.join(align(dep, ix, lag=e_lag, tolerance=45_000))
        a = a.join(align(openint, ix, lag=e["oi_publication_minutes"] * MIN, tolerance=6 * MIN))
        a = a.join(align(quotes, ix, lag=(1 if full else e_lag), tolerance=3000).add_prefix("q_"))
        a = a.join(liq)
        if not fund.empty:
            a = a.join(
                align(fund[["rate"]], ix, lag=e_lag, tolerance=9 * 60 * MIN).rename(
                    columns={"rate": "last_funding"}
                )
            )
        valid = all(k in a and a[k].notna().all() for k in ("c", "mark_o", "mark_l", "mark_h"))
        valid = bool(valid and tape_path is not None and "an" in a and (a.an > 0).all())
        if not valid:
            tape_path = None
        days.append(FeedDay(start, tier, source, a, tape_path, quotes, fund))
        manifest.append(
            dict(
                day=str(day.date()),
                data_source_used=source,
                data_tier=tier,
                execution_eligible=valid,
                chd_hours_attempted=len(hours),
                chd_book_hours=len(available),
                chd_liq_hours=sum(x[2] is not None for x in hours),
                spot_flow_minutes=int((a.get("spot_an", pd.Series(0, index=ix)) > 0).sum()),
                funding_rows=len(fund),
                official_funding_marks=int(fund.official_mark.sum()) if len(fund) else 0,
            )
        )
    return days, manifest


# =============================================================================
# Leak-free microstructure & regime features
# =============================================================================
def z(x: pd.Series, n: int = 60) -> pd.Series:
    r = x.shift().rolling(n, min_periods=n)
    return (x - r.mean()) / r.std().replace(0, np.nan)


def div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.replace(0, np.nan)


def make_features(raw: pd.DataFrame) -> pd.DataFrame:
    x = raw.copy()

    def get(k):
        return x[k] if k in x else pd.Series(np.nan, index=x.index)

    c = get("c")
    p = np.log(c.where(c > 0))
    r = p.diff()
    x["r1"], x["r3"], x["r5"] = r * 1e4, p.diff(3) * 1e4, p.diff(5) * 1e4
    d, v, n = get("delta"), get("av"), get("an")
    for w in (1, 3, 5, 15):
        x[f"ofi{w}"] = div(d.rolling(w).sum(), v.rolling(w).sum())
        x[f"delta_z{w}"] = z(d.rolling(w).sum())
    x["cvd15"] = d.rolling(15).sum()
    x["cvd_div"] = x.delta_z5 - z(x.r5)
    x["absorb"] = np.log1p(v) / (1 + x.r1.abs())
    x["absorb_z"] = z(x.absorb)
    x["rate_z"] = z(np.log1p(n))
    x["arrival_ms_proxy"] = div(pd.Series(MIN, index=x.index), n)
    x["burst"] = div(
        n.ewm(span=3, min_periods=3).mean(),
        n.shift().ewm(span=30, min_periods=30).mean(),
    )
    a = get("maxq")
    for prob, k in [(0.95, "sweep95"), (0.99, "sweep99")]:
        q = a.shift().rolling(180, min_periods=120).quantile(prob)
        x[k] = (a > q).astype(float).where(q.notna() & a.notna())
    x["whale"] = div(get("large").rolling(3).sum(), v.rolling(3).sum())
    x["kyle"] = div(x.r1.rolling(30).cov(d), d.rolling(30).var())
    x["tox"] = div(d.abs().rolling(20).sum(), v.rolling(20).sum())
    x["vwap_gap"] = 1e4 * (div(c, div(get("pv").rolling(30).sum(), v.rolling(30).sum())) - 1)
    off = v.rolling(60).apply(np.argmax, raw=True)
    j = np.flatnonzero(off.notna())
    node = pd.Series(np.nan, index=x.index)
    if len(j):
        node.iloc[j] = get("c").iloc[j - 59 + off.iloc[j].to_numpy(int)].to_numpy()
    x["node_gap"] = (div(c, node) - 1) * 1e4

    for k in [0.2, 1.0, 2.0, 5.0]:
        b, ask_v = get(f"bid{k}"), get(f"ask{k}")
        x[f"imb{k}"] = div(b - ask_v, b + ask_v)
    x["wall_velocity"] = x["imb0.2"].diff()
    x["band_pull"] = np.log(get("bid0.2").where(get("bid0.2") > 0)).diff() - np.log(
        get("ask0.2").where(get("ask0.2") > 0)
    ).diff()
    x["vacuum"] = x["imb0.2"] - x["imb2.0"]
    b, ask_p, bq, aq = [get(k) for k in ("q_bid", "q_ask", "q_bsize", "q_asize")]
    mid = (b + ask_p) / 2
    x["spread_bps"] = 1e4 * div(ask_p - b, mid)
    x["spread_pct"] = x.spread_bps.rolling(120, min_periods=60).rank(pct=True)
    x["micro_bps"] = 1e4 * (div(div(ask_p * bq + b * aq, bq + aq), mid) - 1)
    x["top_imb"] = div(bq - aq, bq + aq)
    x["top_pull"] = get("q_pull").rolling(3, min_periods=2).sum()
    x["liq_z"] = z(np.log1p(get("liq_abs").rolling(3).sum()), 120)
    x["liq_direction"] = np.sign(get("liq_signed").rolling(3).sum())

    x["oi5"] = np.log(get("oi").where(get("oi") > 0)).diff(5)
    x["oi_quadrant"] = np.sign(x.r5) + 2 * np.sign(x.oi5)
    x["premium_z"] = z(get("premium"), 120)
    x["premium_velocity"] = get("premium").diff(3) * 1e4
    sp = np.log(get("s_c").where(get("s_c") > 0))
    x["spot_lead"] = sp.diff(2).shift(1) * 1e4
    x["spot_div"] = z(get("spot_delta").rolling(5).sum()) - x.delta_z5
    x["basis_bps"] = 1e4 * (p - sp)
    x["basis_z"] = z(x.basis_bps, 120)
    x["cross_basis_bps"] = 1e4 * (p - np.log(get("alt_c").where(get("alt_c") > 0)))
    x["funding_spread"] = get("last_funding") - get("alt_funding_same_interval")

    if len(r) >= 3:
        tri = np.lib.stride_tricks.sliding_window_view(r.to_numpy(), 3)
        order = np.argsort(tri, axis=1, kind="stable")
        code = np.r_[[-1, -1], 3 * order[:, 0] + order[:, 1]]
        ok = pd.Series(np.r_[False, False, np.isfinite(tri).all(axis=1)], index=x.index)
        pe = pd.Series(0.0, index=x.index)
        for aa in (1, 2, 3, 5, 6, 7):
            f = pd.Series(code == aa, index=x.index).where(ok).rolling(60).mean()
            pe -= f * np.log(f.clip(lower=1e-12))
        x["entropy"] = pe / np.log(6)
    else:
        x["entropy"] = np.nan

    up = (r > 0).astype(float).where(r.notna()).rolling(60).mean()
    x["sign_entropy"] = -(
        up * np.log(up.clip(lower=1e-12)) + (1 - up) * np.log((1 - up).clip(lower=1e-12))
    ) / np.log(2)
    scales = np.array([2, 4, 8, 16])
    w = np.log(scales) - np.log(scales).mean()
    h = pd.concat(
        [np.log(p.diff(int(k)).rolling(120).std().replace(0, np.nan)) for k in scales],
        axis=1,
    )
    x["hurst"] = (h.to_numpy() @ w) / (w @ w)
    x["vr"] = div(p.diff(5).rolling(120).var(), 5 * r.rolling(120).var())
    o, hi, lo = [np.log(get(k).where(get(k) > 0)) for k in ("o", "h", "l")]
    x["parkinson"] = np.sqrt((hi - lo).pow(2).rolling(30).mean() / (4 * np.log(2)))
    rs = (hi - o) * (hi - p) + (lo - o) * (lo - p)
    kk = 0.34 / (1.34 + 31 / 29)
    x["yz"] = np.sqrt(
        (
            (o - p.shift()).rolling(30).var()
            + kk * (p - o).rolling(30).var()
            + (1 - kk) * rs.rolling(30).mean()
        ).clip(lower=0)
    )
    x["rv_bps"] = 1e4 * np.sqrt(r.pow(2).rolling(15).mean())
    x["expansion"] = div(x.rv_bps, x.rv_bps.shift().rolling(120).median())
    dt = pd.DatetimeIndex(pd.to_datetime(x.index, unit="ms", utc=True))
    x["weekend"] = (dt.dayofweek >= 5).astype(float)
    ny = dt.tz_convert("America/New_York")
    lon = dt.tz_convert("Europe/London")
    x["session"] = (
        (dt.hour < 8).astype(int) + 2 * (lon.hour == 8) + 4 * ((ny.hour == 9) & (ny.minute >= 30))
    )
    ct = dt.tz_convert("America/Chicago")
    x["cme_reopen_proxy"] = ((ct.dayofweek == 6) & (ct.hour == 17)).astype(float)
    return x.replace([np.inf, -np.inf], np.nan)


# =============================================================================
# Eight strategy families
# =============================================================================
@dataclass(frozen=True)
class Rule:
    entry: str
    target: str
    sl: float
    tp: float
    hold: int
    offset: float = 1.0


R = {
    "absorption": Rule("maker", "taker", 14, 24, 5),
    "cascade": Rule("taker", "taker", 20, 35, 4),
    "spot_cover": Rule("taker", "taker", 19, 34, 6),
    "balance_sheet": Rule("taker", "taker", 23, 42, 8),
    "funding_unwind": Rule("maker", "taker", 16, 28, 6),
    "book_pull": Rule("taker", "taker", 15, 27, 3),
    "grid_snap": Rule("maker", "maker", 13, 18, 4, 4.0),
}
ALL = list(R) + ["meta"]
L2 = {"cascade", "book_pull"}


def candidates(x: pd.DataFrame, tier: str, funding_hours: int) -> pd.DataFrame:
    zz = x
    a = zz.delta_z3
    d = zz.r3
    spot = zz.spot_lead
    hv = zz.hurst
    vr = zz.vr
    calm = (zz.entropy < 0.98) & zz.rv_bps.between(1, 24)
    mr = calm & (hv < 0.55) & (vr < 1.18)
    bo = calm & (zz.expansion > 1.12) & (vr > 0.85) & (hv > 0.38)
    book = zz["imb0.2"].combine_first(zz.top_imb)
    clock_min = (zz.index.to_numpy() // MIN) % (60 * funding_hours)
    cover = np.sign(d)
    conditions = {
        "absorption": (
            -np.sign(a),
            mr
            & (a.abs() > 1.05)
            & (zz.absorb_z > 0.45)
            & (zz.r1.abs() < 4.5)
            & (book * np.sign(a) < -0.06)
            & ((zz.vacuum * np.sign(a) < 0.02) | zz.vacuum.isna()),
            a.abs() / 1.05,
        ),
        "cascade": (
            -zz.liq_direction,
            mr
            & (zz.liq_z > 1.25)
            & (zz.rate_z > 0.8)
            & (d * zz.liq_direction > 8)
            & (zz.r1 * zz.liq_direction < 1)
            & (zz.top_imb * zz.liq_direction < 0),
            zz.liq_z / 1.25,
        ),
        "spot_cover": (
            cover,
            bo
            & (zz.oi5 < -0.00015)
            & (spot * cover > 5)
            & (d * cover > 6)
            & (zz.spot_div * cover > 0.25)
            & (zz.ofi3 * cover > 0.10),
            (spot * cover) / 5,
        ),
        "balance_sheet": (
            np.sign(spot),
            bo
            & (zz.oi5 > 0.00015)
            & (spot.abs() > 7)
            & (zz.whale * np.sign(spot) > 0.035)
            & (zz.basis_z * np.sign(spot) < 0.8)
            & (zz.sweep95 == 1)
            & (zz.kyle > 0),
            spot.abs() / 7,
        ),
        "funding_unwind": (
            -np.sign(zz.premium_z),
            mr
            & (clock_min >= 1)
            & (clock_min <= 12)
            & (zz.premium_z.abs() > 1.0)
            & (zz.premium_velocity * np.sign(zz.premium_z) < 0)
            & (book * np.sign(zz.premium_z) < -0.04),
            zz.premium_z.abs(),
        ),
        "book_pull": (
            np.sign(zz.top_pull),
            calm
            & (zz.top_pull.abs() > 0.40)
            & (zz.micro_bps * zz.top_pull > 0)
            & (zz.ofi1 * zz.top_pull > 0.05)
            & (zz.spread_pct < 0.85),
            zz.top_pull.abs() / 0.40,
        ),
        "grid_snap": (
            -np.sign(zz.vwap_gap),
            mr
            & zz.vwap_gap.abs().between(8, 30)
            & (zz.node_gap * zz.vwap_gap > 0)
            & (zz.tox < 0.68)
            & (zz.expansion < 1.12)
            & (book * np.sign(zz.vwap_gap) < -0.025)
            & (zz.wall_velocity * zz.vwap_gap < 0.08),
            zz.vwap_gap.abs() / 8,
        ),
    }
    minute = (zz.index.to_numpy() // MIN) % 1440
    out = []
    for key, (side, ok, strength) in conditions.items():
        if key in L2 and tier != FULL:
            continue
        take = ok.fillna(False) & side.notna() & (side != 0) & (minute > 0) & (minute < 1430)
        out.append(
            pd.DataFrame(
                dict(
                    t=zz.index[take],
                    family=key,
                    s=side[take].astype(int),
                    strength=strength[take],
                )
            ).reset_index(drop=True)
        )
    return (
        pd.concat(out, ignore_index=True).sort_values(["t", "family"]) if out else pd.DataFrame()
    )


def readiness(x: pd.DataFrame, key: str, tier: str) -> str:
    if key in L2 and tier != FULL:
        return "SKIPPED_MISSING_L2"
    required = {
        "absorption": ["delta_z3", "absorb_z", "imb0.2"],
        "cascade": ["liq_z", "top_imb"],
        "spot_cover": ["spot_div", "oi5"],
        "balance_sheet": ["spot_lead", "oi5", "whale"],
        "funding_unwind": ["premium_z", "imb0.2"],
        "book_pull": ["top_pull", "micro_bps"],
        "grid_snap": ["imb0.2", "node_gap"],
        "meta": ["hurst", "entropy"],
    }[key]
    if key in {"absorption", "funding_unwind", "grid_snap"} and tier == FULL:
        required = ["top_imb" if k == "imb0.2" else k for k in required]
    if not all(k in x and x[k].notna().any() for k in required):
        return "SKIPPED_MISSING_FEATURE"
    return "AVAILABLE" if tier == FULL else "DEGRADED_PROXY"


# =============================================================================
# Realistic causal execution engine
# =============================================================================
COMPONENTS = [
    "gross",
    "funding",
    "entry_fee",
    "exit_fee",
    "slippage",
    "liquidation_cost",
    "limited_loss_adjustment",
]


def quantize(p: float, side: int, venue: dict) -> float:
    """Round price conservatively in the specified direction."""
    if "hl_sz_decimals" in venue:
        step = max(
            10.0 ** (venue["hl_sz_decimals"] - 6),
            min(1.0, 10.0 ** (math.floor(math.log10(p)) - 4)),
        )
    else:
        step = venue["tick"]
    return step * (math.ceil(p / step - 1e-10) if side > 0 else math.floor(p / step + 1e-10))


def units(equity, risk, price, stop_fraction, venue: dict, cfg: dict, multiplier: float = 1.0):
    e = cfg["execution"]
    pad = multiplier * (2 * venue["taker"] + (2 * e["slip_max_bps"] + e["spread_proxy_bps"]) * 1e-4)
    notional = np.minimum(
        np.minimum(equity * risk / (stop_fraction + pad), equity * e["gross_leverage_cap"]),
        np.minimum(e["max_order_usd"], equity / (1 / e["isolated_leverage"] + pad)),
    )
    q = np.floor(np.maximum(0, notional) / price / venue["step"] + 1e-10) * venue["step"]
    return np.where((q >= venue["step"]) & (q * price + 1e-9 >= venue["minimum"]), q, 0.0)


def isolated_liq(entry, leverage, side, maintenance, funding_per_btc=0.0):
    return (side * entry - entry / leverage - funding_per_btc) / (side - maintenance)


class Tape:
    def __init__(self, day: FeedDay, e: dict):
        self.day, self.e = day, e
        a = pd.read_parquet(day.tape_path)
        self.t = a.index.to_numpy("int64")
        for k in a.columns:
            setattr(self, k, a[k].to_numpy(float))
        q = day.quotes.sort_index()
        self.qt = q.index.to_numpy("int64")
        self.qu = q[["bid", "bsize", "ask", "asize"]].to_numpy(float)
        self.qlag = 1 if day.tier == FULL else e["archive_publication_ms"]
        self.g = e["bucket_ms"]
        self.f = day.funding.sort_index()
        self.qproxy = 0

    def ix(self, t: int) -> int:
        return int(np.searchsorted(self.t, t, side="left"))

    def quote(self, j: int):
        t, p = self.t[j], self.p[j]
        k = int(np.searchsorted(self.qt, t - self.qlag, side="left")) - 1
        if k >= 0 and t - self.qt[k] <= 3000:
            b, bq, a, aq = self.qu[k]
            if 0 < b < a and min(bq, aq) > 0:
                return (b + a) / 2, b, a, True
        self.qproxy += 1
        d = p * self.e["spread_proxy_bps"] * 0.5e-4
        return p, p - d, p + d, False

    def hit(self, j: int, k: int, side: int, level: float, cap: float, prob: float, rng):
        if k <= j:
            return None
        price, quantity = (self.sell, self.sq) if side > 0 else (self.buy, self.bq)
        px = price[j:k]
        enough = quantity[j:k] * level * self.e["witness_participation"] >= cap
        thru = (side * (px - level) < -1e-9) & enough
        touches = (np.abs(px - level) <= 1e-9) & enough
        v = np.flatnonzero(thru | (touches & (rng.random(k - j) < prob)))
        return j + int(v[0]) if v.size else None

    def outcome(self, row, feat, venue: dict, lat: int, mult: float, seed: int):
        self.qproxy = 0
        e, g = self.e, self.g
        t, s, key = int(row.t), int(row.s), row.family
        r = R[key]
        day_end = self.day.start + DAY
        latest = t + lat + e["max_wait_ms"] + e["ttl_ms"] + r.hold * MIN + lat + e["max_wait_ms"] + 2 * g
        if latest >= day_end:
            return None
        step = venue["funding_hours"] * 60 * MIN
        sched = (t // step + 1) * step
        fs = self.f.loc[(self.f.index > t) & (self.f.index <= latest)] if venue["native_rate"] else self.f.iloc[:0]
        if sched <= latest:
            if not venue["native_rate"] or fs.empty or not np.any(np.abs(fs.index - sched) <= 5000):
                return None
        if len(fs) and not np.isfinite(fs[["rate", "settle"]].to_numpy()).all():
            return None
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, t // MIN, zlib.crc32(key.encode()), s + 1])
        )
        rv = float(feat.rv_bps)
        base = np.clip(e["slip_min_bps"] + 0.12 * rv + rng.uniform(0, 2), e["slip_min_bps"], e["slip_max_bps"])
        slips = [
            base * mult * 1e-4,
            np.clip(base + rng.uniform(-1, 1), e["slip_min_bps"], e["slip_max_bps"]) * mult * 1e-4,
        ]

        def market(idx, side, leg):
            m, b, a, _ = self.quote(idx)
            touch = max(a, self.p[idx]) if side > 0 else min(b, self.p[idx])
            return m, quantize(touch * (1 + side * slips[leg]), side, venue)

        j = self.ix(t + lat)
        if j >= len(self.t) or self.t[j] > t + lat + e["max_wait_ms"]:
            return None
        mid, b, a, real = self.quote(j)
        cap = e["max_order_usd"]
        evidence = "QUOTE" if real else "PRINT_SPREAD_PROXY"
        maker = r.entry == "maker"
        if maker:
            level = quantize(mid * (1 - s * r.offset * 1e-4), -s, venue)
            if (s == 1 and level >= a) or (s == -1 and level <= b):
                return None
            k = self.ix(int(self.t[j]) + e["ttl_ms"] + 1)
            prob = e["queue_touch"] if real else e["queue_touch_proxy"]
            hit = self.hit(j + 1, k, s, level, cap, prob, rng)
            if hit is None:
                return None
            j = hit
            entry = level
            em = self.quote(j)[0]
        else:
            em, entry = market(j, s, 0)
        opened = int(self.t[j]) + g
        deadline = opened + r.hold * MIN
        look = self.ix(deadline)
        if look <= j or look >= len(self.t):
            return None
        stop = entry * (1 - s * r.sl * 1e-4)
        tp = entry * (1 + s * r.tp * 1e-4)
        lo, hi = self.l[j + 1 : look], self.h[j + 1 : look]
        stops = np.flatnonzero(lo <= stop if s == 1 else hi >= stop)
        st = j + 1 + int(stops[0]) if stops.size else look
        pm = False
        pt = look
        if r.target == "maker":
            tj = self.ix(opened + lat)
            if tj < look:
                _, qb, qa, qreal = self.quote(tj)
                tp = quantize(tp, s, venue)
                if (s == 1 and tp > qb) or (s == -1 and tp < qa):
                    h_idx = self.hit(
                        tj + 1,
                        look,
                        -s,
                        tp,
                        cap,
                        e["queue_touch"] if qreal else e["queue_touch_proxy"],
                        rng,
                    )
                    if h_idx is not None:
                        pt, pm = h_idx, True
        else:
            pts = np.flatnonzero(hi >= tp if s == 1 else lo <= tp)
            if pts.size:
                pt = j + 1 + int(pts[0])
        trigger = min(st, pt, look)
        reason = (
            "stop"
            if st == trigger and st < look
            else ("target" if pt == trigger and pt < look else "time")
        )
        if reason == "target" and pm:
            k = trigger
            xm, exit_px = self.quote(k)[0], tp
            exit_maker = True
        else:
            due = (deadline if reason == "time" else int(self.t[trigger]) + g) + lat
            k = self.ix(due)
            if k >= len(self.t):
                return {"censored": True}
            xm, exit_px = market(k, -s, 1)
            exit_maker = False
            if self.t[k] > due + e["max_wait_ms"]:
                reason = "delayed_exit"
        closed = int(self.t[k]) + g
        events = [
            (int(when), -s * float(f.rate) * float(f.settle))
            for when, f in fs.iterrows()
            if opened < when <= closed
        ]
        mark = self.day.frame.loc[
            (self.day.frame.index > opened) & (self.day.frame.index - MIN < closed)
        ]
        worst = 0.0
        liquidation = 0.0
        limited = 0.0
        for when, bar in mark.iterrows():
            cash = sum(val for ts, val in events if ts < when)
            adverse = float(bar.mark_l if s == 1 else bar.mark_h)
            worst = min(worst, s * (adverse - entry) + cash - entry * venue["taker"] * mult)
            threshold = isolated_liq(
                entry,
                e["isolated_leverage"],
                s,
                venue["mmr"] + venue["liquidation_fee"],
                cash,
            )
            if s * (adverse - threshold) <= 0:
                reason = "liquidation"
                xm = adverse
                exit_px = quantize(adverse * (1 - s * slips[1]), -s, venue)
                closed = min(closed, int(when))
                exit_maker = False
                liquidation = exit_px * venue["liquidation_fee"]
                break
        ef = entry * venue["maker" if maker else "taker"] * mult
        xf = 0.0 if reason == "liquidation" else exit_px * venue["maker" if exit_maker else "taker"] * mult
        gross = s * (xm - em)
        slippage = gross - s * (exit_px - entry)
        funding = sum(val for ts, val in events if ts <= closed)
        net = gross + funding - ef - xf - slippage - liquidation
        if reason == "liquidation":
            limited = max(0.0, -entry / e["isolated_leverage"] - ef - net)
            net += limited
        risk_floor = -entry / e["isolated_leverage"] - ef
        return dict(
            censored=False,
            t=t,
            open=opened,
            close=closed,
            family=key,
            s=s,
            p=entry,
            stop=r.sl * 1e-4,
            strength=float(row.strength),
            vol_size=float(np.clip(7 / max(rv, 1.0), 0.35, 1)),
            gross=gross,
            funding=funding,
            entry_fee=ef,
            exit_fee=xf,
            slippage=slippage,
            liquidation_cost=liquidation,
            limited_loss_adjustment=limited,
            net=net,
            mae=min(net, max(risk_floor, worst)),
            reason=reason,
            quote_proxy=evidence == "PRINT_SPREAD_PROXY" or self.qproxy > 0,
            maker_entry=maker,
            maker_exit=exit_maker,
        )


def account(ops: dict, days, venue: dict, cfg: dict, *, initial=None, risk=None, mult: float = 1.0):
    val = cfg["validation"]
    eq = float(val["start_equity"] if initial is None else initial)
    default = val["conservative_risk"] if risk is None else risk
    peak, dd, settled_dd = eq, 0.0, 0.0
    trades, curve = [], []
    busy = -1
    dead = False
    for day in days:
        a = ops.get(day)
        if a is not None and not dead:
            for r in a.itertuples(index=False):
                if r.t <= busy:
                    continue
                q = float(units(eq, default * r.vol_size, r.p, r.stop, venue, cfg, mult))
                if not q:
                    continue
                busy = r.close
                start = eq
                dd = max(dd, 1 - max(0, eq + q * r.mae) / peak)
                eq = max(0, eq + q * r.net)
                peak = max(peak, eq)
                settled_dd = max(settled_dd, 1 - eq / peak)
                trades.append(
                    r._asdict()
                    | dict(
                        day=day,
                        q=q,
                        equity=eq,
                        equity_before=start,
                        lev=q * r.p / start,
                        pnl=q * r.net,
                        dd=max(dd, settled_dd),
                    )
                )
                if eq < val["ruin"] or r.reason == "liquidation":
                    dead = True
                    break
        curve.append((day, eq))
    return pd.DataFrame(trades), pd.Series(dict(curve), dtype=float), max(dd, settled_dd)


# =============================================================================
# Meta-labeling router (purged walk-forward logistic regression)
# =============================================================================
META_COLS = [
    "r1",
    "r3",
    "ofi1",
    "ofi3",
    "cvd_div",
    "absorb_z",
    "rate_z",
    "whale",
    "tox",
    "wall_velocity",
    "vacuum",
    "top_imb",
    "top_pull",
    "micro_bps",
    "liq_z",
    "oi5",
    "premium_z",
    "spot_lead",
    "spot_div",
    "basis_z",
    "entropy",
    "hurst",
    "vr",
    "rv_bps",
    "expansion",
    "vwap_gap",
    "node_gap",
    "session",
    "weekend",
]


def meta_design(a: pd.DataFrame, x: pd.DataFrame) -> np.ndarray:
    zz = x.reindex(index=a.t, columns=META_COLS).to_numpy(float)
    return np.column_stack([zz, a.s, a.strength, *[(a.family == k).to_numpy(float) for k in R]])


def meta_train(resolved: pd.DataFrame, x: pd.DataFrame, train_start: int, cut: int, embargo_ms: int):
    a = resolved.loc[(resolved.t >= train_start) & (resolved.close < cut - embargo_ms)]
    y = (a.net > 0).to_numpy(int)
    if len(a) < 80 or np.bincount(y, minlength=2).min() < 15:
        return None, {}
    pipe = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.25, max_iter=400),
    )
    pipe.fit(meta_design(a, x), y)
    payoff = {}
    for k, g in a.groupby("family"):
        wins = (g.net / g.p).loc[g.net > 0]
        loss = -(g.net / g.p).loc[g.net <= 0]
        if len(wins) >= 10 and len(loss) >= 10:
            payoff[k] = (float(wins.mean()), float(loss.mean()))
    return pipe, payoff


def meta_select(a: pd.DataFrame, x: pd.DataFrame, model, payoff: dict) -> pd.DataFrame:
    if model is None or a.empty:
        return a.iloc[:0].copy()
    a = a.loc[a.family.isin(payoff)].copy()
    if a.empty:
        return a
    a["prob"] = model.predict_proba(meta_design(a, x))[:, 1]
    w = a.family.map({k: v[0] for k, v in payoff.items()})
    l_map = a.family.map({k: v[1] for k, v in payoff.items()})
    a["ev"] = a.prob * w - (1 - a.prob) * l_map
    breakout = a.family.isin(["spot_cover", "balance_sheet", "book_pull"])
    reg = x.reindex(a.t)
    compatible = np.where(
        breakout,
        (reg.vr.to_numpy() > 0.85) & (reg.hurst.to_numpy() > 0.38),
        (reg.vr.to_numpy() < 1.18) & (reg.hurst.to_numpy() < 0.55),
    )
    return (
        a.loc[(a.prob >= 0.55) & (a.ev > 0) & compatible]
        .sort_values(["t", "ev", "family"], ascending=[True, False, True])
        .drop_duplicates("t")
    )


# =============================================================================
# Walk-forward validation, DSR, stress tests & 10k-path block bootstrap
# =============================================================================
OUTCOL = [
    "t",
    "open",
    "close",
    "family",
    "s",
    "p",
    "stop",
    "strength",
    "vol_size",
    *COMPONENTS,
    "net",
    "mae",
    "reason",
    "quote_proxy",
    "maker_entry",
    "maker_exit",
]


def folds(first: int, last: int, c: dict):
    tr, te = c["train_days"] * DAY, c["test_days"] * DAY
    cut = first + tr
    while cut + te <= last:
        yield (cut - tr if c["rolling"] else first), cut, cut + te
        cut += te


def exact_ci(k: int, n: int):
    return [
        float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0,
        float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0,
    ]


def full_sharpe(r) -> float:
    return float(r.mean() / r.std(ddof=1)) if len(r) > 2 and r.std(ddof=1) > 0 else np.nan


def dsr(r, var: float, n: int) -> float:
    sr = full_sharpe(r)
    if len(r) < 30 or not np.isfinite(sr) or not np.isfinite(var):
        return np.nan
    gamma = np.euler_gamma
    penalty = np.sqrt(var) * ((1 - gamma) * norm.ppf(1 - 1 / n) + gamma * norm.ppf(1 - 1 / (np.e * n)))
    denom = 1 - skew(r, bias=False) * sr + (kurtosis(r, fisher=False, bias=False) - 1) * sr**2 / 4
    return float(norm.cdf((sr - penalty) * np.sqrt(len(r) - 1) / np.sqrt(denom))) if denom > 0 else np.nan


def kelly(train_trades: pd.DataFrame, cfg: dict) -> float:
    r = (
        (train_trades.net / train_trades.p / train_trades.stop)
        if len(train_trades)
        else pd.Series(dtype=float)
    )
    w, l_s = r[r > 0], -r[r < 0]
    if min(len(w), len(l_s)) < 15:
        return 0.0
    p = (len(w) + 10) / (len(w) + len(l_s) + 20)
    f = p / l_s.mean() - (1 - p) / w.mean()
    return float(np.clip(cfg["kelly_fraction"] * f, 0, cfg["kelly_max_risk"]))


def bootstrap(ledger: pd.DataFrame, calendar, venue: dict, cfg: dict, fold_kelly: dict):
    v, e = cfg["validation"], cfg["execution"]
    n, h, b = int(v["paths"]), int(v["horizon_days"]), int(v["block_days"])
    if len(ledger) < v["min_trades"] or len(calendar) < max(b, v["min_oos_days"]):
        return [], []
    calendar = np.array(calendar, dtype=np.int64)
    allowed = np.flatnonzero(calendar[b - 1 :] - calendar[: len(calendar) - b + 1] == (b - 1) * DAY)
    if not len(allowed):
        return [], []
    rng = np.random.default_rng(cfg["seed"])
    picks = rng.choice(allowed, size=(n, int(np.ceil(h / b))))
    schedule = (picks[:, :, None] + np.arange(b)).reshape(n, -1)[:, :h]
    group = {k: g for k, g in ledger.groupby("day", sort=False)}
    max_tr = max(map(len, group.values()))
    shape = (len(calendar), max_tr)
    p = np.ones(shape)
    scale = np.zeros(shape)
    stop = np.ones(shape)
    ret = np.zeros(shape)
    mae = np.zeros(shape)
    liq = np.zeros(shape, dtype=bool)
    kr = np.array([fold_kelly.get(d, 0.0) for d in calendar])
    counts = np.zeros(len(calendar), dtype=int)
    for j, d in enumerate(calendar):
        if d not in group:
            continue
        a = group[d]
        m = len(a)
        counts[j] = m
        p[j, :m], stop[j, :m], scale[j, :m] = a.p, a.stop, a.vol_size
        ret[j, :m], mae[j, :m], liq[j, :m] = a.net, a.mae, a.reason == "liquidation"
    rows, fan = [], []
    for mode in ["conservative", "aggressive", "kelly_ratchet"]:
        eq = np.full(n, float(v["start_equity"]))
        peak = eq.copy()
        mdd = np.zeros(n)
        peaklev = np.zeros(n)
        ntr = np.zeros(n)
        hit = np.zeros(n, dtype=bool)
        gone = np.zeros(n, dtype=bool)
        ratchet = np.zeros(n, dtype=bool)
        bands_q = [np.quantile(eq, [0.1, 0.5, 0.9]).tolist()]
        for day_ix in schedule.T:
            for i in range(int(counts[day_ix].max())):
                active = ~hit & ~gone & (counts[day_ix] > i)
                if not active.any():
                    break
                risk = (
                    v["conservative_risk"]
                    if mode == "conservative"
                    else v["aggressive_risk"]
                    if mode == "aggressive"
                    else kr[day_ix] * np.where(ratchet, v["ratchet_multiplier"], 1.0)
                )
                q = units(eq, risk * scale[day_ix, i], p[day_ix, i], stop[day_ix, i], venue, cfg)
                q = np.where(active, q, 0.0)
                traded = q > 0
                ntr += traded
                peaklev = np.maximum(peaklev, q * p[day_ix, i] / np.maximum(eq, 1e-9))
                trough = np.maximum(0, eq + q * mae[day_ix, i])
                mdd = np.maximum(mdd, 1 - trough / peak)
                failed = traded & ((trough < v["ruin"]) | liq[day_ix, i])
                value = np.maximum(0, eq + q * ret[day_ix, i])
                eq = np.where(failed, np.minimum(value, trough), value)
                gone |= failed | (traded & (eq < v["ruin"]))
                hit |= traded & ~gone & (eq >= v["target"])
                peak = np.maximum(peak, eq)
                mdd = np.maximum(mdd, 1 - eq / peak)
                ratchet |= eq >= v["ratchet_at"] * v["start_equity"]
            bands_q.append(np.quantile(eq, [0.1, 0.5, 0.9]).tolist())
        k, l_cnt = int(hit.sum()), int(gone.sum())
        hit_ci, ruin_ci = exact_ci(k, n), exact_ci(l_cnt, n)
        rows.append(
            dict(
                mode=mode,
                paths=n,
                hit_count=k,
                ruin_count=l_cnt,
                p_hit=k / n,
                p_hit_low=hit_ci[0],
                p_hit_high=hit_ci[1],
                p_ruin=l_cnt / n,
                p_ruin_low=ruin_ci[0],
                p_ruin_high=ruin_ci[1],
                median_equity=float(np.median(eq)),
                p90_equity=float(np.quantile(eq, 0.9)),
                worst_dd=float(mdd.max()),
                p95_peak_effective_leverage=float(np.quantile(peaklev, 0.95)),
                max_effective_leverage=float(peaklev.max()),
                isolated_order_leverage=e["isolated_leverage"],
                trades_per_day=float(ntr.mean() / h),
            )
        )
        fan.extend(dict(mode=mode, day=d, p10=a[0], p50=a[1], p90=a[2]) for d, a in enumerate(bands_q))
    return rows, fan


def stats(ledger: pd.DataFrame, curve: pd.Series, dd: float, initial: float):
    ret = curve.pct_change(fill_method=None)
    if len(curve):
        ret.iloc[0] = curve.iloc[0] / initial - 1
    out = dict(
        trades=len(ledger),
        days=len(curve),
        net_pnl=float(curve.iloc[-1] - initial) if len(curve) else 0.0,
        max_dd=dd,
        sharpe_daily=full_sharpe(ret.to_numpy()),
        liquidations=0,
        avg_net_bps=np.nan,
        quote_proxy_fraction=np.nan,
    )
    if len(ledger):
        out.update({k: float((ledger.q * ledger[k]).sum()) for k in COMPONENTS})
        out.update(
            avg_net_bps=float((ledger.net / ledger.p).mean() * 1e4),
            liquidations=int((ledger.reason == "liquidation").sum()),
            quote_proxy_fraction=float(ledger.quote_proxy.mean()),
        )
    else:
        out.update({k: 0.0 for k in COMPONENTS})
    return out, ret


def run_validation(days: list[FeedDay], cfg: dict, mode: str) -> dict:
    v, e = cfg["validation"], cfg["execution"]
    initial = v["start_equity"]
    result = {k: [] for k in ("ranking", "stress", "mc", "fan", "curve", "coverage", "scaling", "folds")}
    enabled = {k: a for k, a in cfg["venues"].items() if a["enabled"]}
    if not days:
        return result
    fstart, fend = days[0].start, days[-1].start + DAY
    for tier in (BAND, FULL, BAR):
        eligible = {d.start: d for d in days if d.tier == tier and d.tape_path is not None}
        observed = sum(d.tier == tier for d in days)
        if not observed:
            continue
        raw = pd.concat([d.frame if d.start in eligible else d.frame * np.nan for d in days]).sort_index()
        x = make_features(raw)
        status = {k: readiness(x, k, tier) for k in ALL}
        enough = len(eligible) >= v["min_history_days"] and mode != "smoke"
        for k in ALL:
            result["coverage"].append(
                dict(
                    data_tier=tier,
                    family=k,
                    eligible_days=len(eligible),
                    observed_days=observed,
                    status=status[k]
                    if status[k].startswith("SKIPPED")
                    else status[k]
                    if enough
                    else "INSUFFICIENT_HISTORY",
                )
            )
        if not eligible:
            continue
        split = []
        for a, b, c in folds(fstart, fend, v):
            tr = [d for d in eligible if a <= d < b]
            te = [d for d in eligible if b <= d < c]
            if len(tr) >= (b - a) // DAY * v["fold_coverage"] and len(te) >= (c - b) // DAY * v["fold_coverage"]:
                split.append((a, b, c, tr, te))
        diag = not enough or not split
        cal = sorted({d for *_, te in split for d in te}) if not diag else sorted(eligible)
        if diag:
            cal = cal[-min(2, len(cal)) :]
        grid = [(1.0, e["latency_ms"])]
        if not diag:
            grid.extend(
                (float(m), int(lat_v))
                for m in e["fee_stress"]
                for lat_v in e["latency_stress_ms"]
                if (float(m), int(lat_v)) != grid[0]
            )
        trials = max(2, len(ALL) * len(enabled) * len(grid) * 2 + v["additional_trials"])
        outputs = []
        for name, venue in enabled.items():
            scope = "BINANCE_ARCHIVE_MODEL" if name == "binance_usdm" else "SHARED_TAPE_COUNTERFACTUAL"
            sig = candidates(x, tier, venue["funding_hours"])
            if sig.empty:
                continue
            sig = sig.loc[sig.family.map(status).str.startswith(("AVAILABLE", "DEGRADED"))].copy()
            sig["day"] = (sig.t - 1) // DAY * DAY
            byday = {d: a for d, a in sig.groupby("day")}
            frozen = {}
            for cost, lat in grid:
                resolved = []
                censor = set()
                for day, d in eligible.items():
                    if day not in byday or (diag and day not in cal):
                        continue
                    tape = Tape(d, e)
                    for row in byday[day].itertuples(index=False):
                        res = tape.outcome(row, x.loc[row.t], venue, lat, cost, cfg["seed"])
                        if res is not None:
                            if res.get("censored"):
                                censor.add(day)
                            else:
                                resolved.append(res)
                base = pd.DataFrame(resolved, columns=OUTCOL)
                base["day"] = (base.t.astype("int64") - 1) // DAY * DAY
                policies = defaultdict(list)
                ks = defaultdict(dict)
                chosen_calendar = set()
                if diag:
                    for k in R:
                        policies[k].append(base[base.family == k])
                    chosen_calendar.update(cal)
                else:
                    for train_start, cut, end, tr, te in split:
                        oos = base.loc[(base.t >= cut) & (base.t < end) & ~base.day.isin(censor)]
                        planned = sig.loc[(sig.t >= cut) & (sig.t < end) & ~sig.day.isin(censor)]
                        chosen_calendar.update(set(te) - censor)
                        fid = int(cut)
                        if (cost, lat) == grid[0]:
                            train_base = base.loc[
                                (base.t >= train_start)
                                & (base.close < cut - v["embargo_minutes"] * MIN)
                                & ~base.day.isin(censor)
                            ]
                            model, payoff = meta_train(
                                train_base, x, train_start, cut, v["embargo_minutes"] * MIN
                            )
                            thresholds, rate = {}, {}
                            for k in R:
                                b_df = train_base.loc[train_base.family == k]

                                def score(th):
                                    sub = b_df.loc[b_df.strength >= th]
                                    o_map = {dd_k: g for dd_k, g in sub.groupby("day")}
                                    ldg, crv, _ = account(o_map, tr, venue, cfg)
                                    return float(crv.iloc[-1] - initial) if len(ldg) >= 20 else -np.inf

                                thresholds[k] = max([1.0, 1.25], key=score)
                                rate[k] = kelly(b_df.loc[b_df.strength >= thresholds[k]], v)
                            rate["meta"] = kelly(train_base, v)
                            frozen[fid] = (thresholds, model, payoff, rate)
                            result["folds"].append(
                                dict(
                                    data_tier=tier,
                                    venue=name,
                                    train_start=train_start,
                                    oos_start=cut,
                                    oos_end=end,
                                    train_days=len(tr),
                                    test_days=len(te),
                                    thresholds=str(thresholds),
                                    meta_fitted=model is not None,
                                )
                            )
                        thresholds, model, payoff, rate = frozen[fid]
                        for k in R:
                            a_df = oos.loc[(oos.family == k) & (oos.strength >= thresholds[k])]
                            policies[k].append(a_df)
                            ks[k].update({d: rate[k] for d in te})
                        pick = meta_select(planned, x, model, payoff)
                        policies["meta"].append(
                            oos.merge(pick[["t", "family"]], on=["t", "family"], how="inner")
                        )
                        ks["meta"].update({d: rate["meta"] for d in te})
                calendar = sorted(chosen_calendar - censor)
                for k in ALL:
                    if status[k].startswith("SKIPPED"):
                        continue
                    op = pd.concat(policies[k], ignore_index=True) if policies[k] else base.iloc[:0]
                    p_map = {d: g.sort_values("t") for d, g in op.groupby("day")}
                    ledger, curve, dd = account(p_map, calendar, venue, cfg, mult=cost)
                    summary, ret = stats(ledger, curve, dd, initial)
                    keys = dict(
                        data_tier=tier,
                        venue=name,
                        scope=scope,
                        family=k,
                        experiment="SMOKE_DIAGNOSTIC" if diag else "OOS",
                    )
                    meta = (
                        keys
                        | dict(
                            fee_slip_x=cost,
                            latency_ms=lat,
                            censored_days=len(censor),
                            candidate_fills=len(op),
                        )
                        | summary
                    )
                    result["stress"].append(meta)
                    if (cost, lat) == grid[0]:
                        outputs.append((meta, ledger, ret, calendar, ks[k], p_map, venue))
                        for d, eq in curve.items():
                            result["curve"].append(keys | dict(day=d, equity=eq))
        sr = np.array([a[0]["sharpe_daily"] for a in outputs])
        finite = sr[np.isfinite(sr)]
        var = float(finite.var(ddof=1)) if finite.size > 1 else np.nan
        for meta, ledger, ret, cal_i, kr, p_map, venue in outputs:
            d_val = dsr(ret.to_numpy(), var, trials) if not diag else np.nan
            relevant = [
                zz
                for zz in result["stress"]
                if all(zz[k] == meta[k] for k in ("data_tier", "venue", "family", "experiment"))
            ]
            stress_ok = all(
                zz["net_pnl"] > 0
                and zz["trades"] >= v["min_trades"]
                and zz["days"] >= v["min_oos_days"]
                and zz["liquidations"] == 0
                and zz["censored_days"] == 0
                for zz in relevant
            )
            passed = (
                not diag
                and len(cal_i) >= v["min_oos_days"]
                and meta["trades"] >= v["min_trades"]
                and d_val >= v["dsr_gate"]
                and stress_ok
            )
            result["ranking"].append(
                meta
                | dict(
                    dsr=d_val,
                    trial_count=trials,
                    passes=bool(passed),
                    stress_worst_net=min(zz["net_pnl"] for zz in relevant),
                    trades_per_day=meta["trades"] / max(1, len(cal_i)),
                )
            )
            if diag or meta["censored_days"]:
                continue
            mc, fan = bootstrap(ledger, cal_i, venue, cfg, kr)
            ident = {k: meta[k] for k in ("data_tier", "venue", "scope", "family")}
            result["mc"].extend(ident | a for a in mc)
            result["fan"].extend(ident | a for a in fan)
            if passed and meta["scope"] == "BINANCE_ARCHIVE_MODEL" and meta["max_dd"] <= v["scale_max_dd"]:
                for capital in v["scale_equities"]:
                    _, eq_s, dd_s = account(p_map, cal_i, venue, cfg, initial=capital)
                    prev = np.r_[capital, eq_s.to_numpy()[:-1]]
                    if len(eq_s) < 30 or dd_s > v["scale_max_dd"]:
                        continue
                    a_arr = np.asarray(cal_i)
                    keep = a_arr[29:] - a_arr[:-29] == 29 * DAY
                    monthly = (eq_s.to_numpy()[29:] - prev[:-29])[keep]
                    if not len(monthly):
                        continue
                    result["scaling"].append(
                        ident
                        | dict(
                            capital=capital,
                            max_dd=dd_s,
                            rolling_30d_windows=len(monthly),
                            median_net_30d=float(np.median(monthly)),
                            p10_net_30d=float(np.quantile(monthly, 0.1)),
                            median_net_pct=float(np.median(monthly) / capital),
                            target_3000_on_grid=bool(np.quantile(monthly, 0.1) >= 3000),
                            target_5000_on_grid=bool(np.quantile(monthly, 0.1) >= 5000),
                            max_order_usd=e["max_order_usd"],
                        )
                    )
    return result


# =============================================================================
# Report & HTML dashboard generator
# =============================================================================
def md_table(df: pd.DataFrame, cols=None, n: int = 30) -> str:
    if df.empty:
        return "_No eligible rows._"
    a = df if cols is None else df.reindex(columns=cols)

    def fmt(x):
        if pd.isna(x):
            return "—"
        return (
            (f"{x:.6g}" if isinstance(x, (float, np.floating)) else str(x))
            .replace("|", r"\|")
            .replace("\n", " ")
        )

    return "\n".join(
        [
            "| " + " | ".join(a.columns) + " |",
            "| " + " | ".join(["---"] * len(a.columns)) + " |",
            *["| " + " | ".join(map(fmt, r)) + " |" for r in a.head(n).itertuples(index=False, name=None)],
        ]
    )


def svg_lines(series, title: str, fan=None) -> str:
    clean = [np.asarray(a, dtype=float) for _, a in series if len(a)]
    if not clean:
        return ""
    lo = min(float(np.nanmin(a)) for a in clean)
    hi = max(float(np.nanmax(a)) for a in clean)
    h = max(hi - lo, 0.01)
    n = max(map(len, clean))

    def pts(a):
        return " ".join(
            f"{55 + 650 * i / max(1, n - 1):.1f},{205 - 155 * (zz - lo) / h:.1f}"
            for i, zz in enumerate(a)
            if np.isfinite(zz)
        )

    colors = ["#2563eb", "#16a34a", "#dc2626", "#9333ea", "#0891b2", "#d97706"]
    area = ""
    if fan:
        low, high = fan
        area = f'<polygon points="{pts(low)} {" ".join(pts(high).split()[::-1])}" fill="#bfdbfe"/>'
    paths = "".join(
        f'<polyline points="{pts(a)}" fill="none" stroke="{colors[i % len(colors)]}" stroke-width="1.5"/>'
        for i, (_, a) in enumerate(series)
    )
    legend = " · ".join(str(k) for k, _ in series)
    return (
        f'<figure><figcaption>{escape(title)}</figcaption><svg viewBox="0 0 750 230" '
        f'role="img" aria-label="{escape(title)}">'
        f'<text x="5" y="52">{hi:.2f}</text><text x="5" y="208">{lo:.2f}</text>'
        f'<path d="M55 50V205H705" fill="none" stroke="#aaa"/>{area}{paths}</svg>'
        f"<small>{escape(legend)}</small></figure>"
    )


def waterfall(row) -> str:
    terms = [
        ("Gross", row.gross),
        ("Funding", row.funding),
        ("Entry fee", -row.entry_fee),
        ("Exit fee", -row.exit_fee),
        ("Spread/slip", -row.slippage),
        ("Liq.", -row.liquidation_cost),
        ("Limited-loss adj.", row.limited_loss_adjustment),
    ]
    cum = np.r_[0, np.cumsum([v for _, v in terms])]
    a, b = min(cum), max(cum)

    def y_pos(px):
        return 177 - 130 * (px - a) / max(0.001, b - a)

    bars = ""
    for j, (k, v) in enumerate(terms):
        h = abs(y_pos(cum[j + 1]) - y_pos(cum[j]))
        bars += (
            f'<rect x="{25 + j * 101}" y="{min(y_pos(cum[j]), y_pos(cum[j + 1]))}" width="70" '
            f'height="{max(0.5, h)}" fill="{"#16a34a" if v >= 0 else "#dc2626"}"/>'
            f'<text x="{25 + j * 101}" y="193" font-size="10">{escape(k)}</text>'
            f'<text x="{25 + j * 101}" y="209" font-size="11">{v:+.3f}</text>'
        )
    return (
        f'<figure><figcaption>Net P&amp;L waterfall · USD</figcaption>'
        f'<svg viewBox="0 0 750 220">{bars}</svg></figure>'
    )


def heat(frame: pd.DataFrame) -> str:
    p = frame.pivot_table(index="fee_slip_x", columns="latency_ms", values="net_pnl")
    rows = []
    for i, r in p.iterrows():
        cells = "".join(
            f'<td style="background:{("#dcfce7" if a > 0 else "#fee2e2") if np.isfinite(a) else "#eee"}">'
            f"{a:.2f}</td>"
            for a in r
        )
        rows.append(f"<tr><th>{i:g}×</th>{cells}</tr>")
    return (
        "<table><tr><th>Fee/slip</th>"
        + "".join(f"<th>{k} ms</th>" for k in p.columns)
        + "</tr>"
        + "".join(rows)
        + "</table>"
    )


def write_report(out: Path, results: dict, manifest: list, probes: list, metadata: dict, mode: str) -> str:
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    frames = {k: pd.DataFrame(v) for k, v in results.items()}
    rank = frames["ranking"]
    if not rank.empty:
        rank = rank.sort_values(
            ["data_tier", "passes", "stress_worst_net", "net_pnl"],
            ascending=[True, False, False, False],
        )
        frames["ranking"] = rank
    frames["data_manifest"] = pd.DataFrame(manifest)
    frames["probes"] = pd.DataFrame(probes)
    for k, a in frames.items():
        a.to_csv(out / (k + ".csv"), index=False)
    eligible = rank.loc[rank.passes] if not rank.empty else rank
    native = eligible.loc[eligible.scope == "BINANCE_ARCHIVE_MODEL"] if not eligible.empty else eligible
    winner = native.iloc[0] if not native.empty else (rank.iloc[0] if not rank.empty else None)
    msg = (
        "No Binance archive candidate cleared all OOS gates."
        if native.empty
        else "At least one Binance archive model cleared the configured OOS gates. This is not a live validation."
    )
    mc = frames["mc"]
    scale = frames["scaling"]
    msg_scale = "No tested account size demonstrated either monthly target under the declared capacity and drawdown gates."
    if not scale.empty and (scale.target_3000_on_grid.any() or scale.target_5000_on_grid.any()):
        winners = []
        for target in (3000, 5000):
            ok = scale.loc[scale[f"target_{target}_on_grid"]]
            winners.append(
                f"${target:,}: "
                + (f"lowest passing grid point ${ok.capital.min():,.0f}" if len(ok) else "not demonstrated")
            )
        msg_scale = "; ".join(winners) + ". Model-only; not a sustainable income estimate."
    md = f"""# BTC scalping research · {mode}

{msg}

**No live orders.** 250 ms archive buckets; maker queue is modeled, not
observed. Shared-tape profiles are fee/rules counterfactuals, not venue-native
results. One-minute mark range is an adverse liquidation ambiguity stress.
Only `OOS` rows participate in gates; smoke is an acquisition/execution diagnostic.
Tier rows are not pooled. USD, USDT and USDC are treated at par in the scenarios.

## Fresh-tail coverage, outside the OOS sample

`{metadata}`

## Source coverage and abstentions

{md_table(frames["coverage"])}

## OOS evidence (or smoke diagnostic if explicitly tagged)

{md_table(rank, ["data_tier", "scope", "venue", "family", "experiment", "days", "trades", "net_pnl", "avg_net_bps", "max_dd", "dsr", "stress_worst_net", "passes"])}

## 60-day challenge

Stopped paths freeze at first target/ruin. Target is measured on settled equity.
Intratrade ruin uses a conservative mark floor. Intervals are exact binomial
intervals on the simulator's counts, not confidence intervals on real-world odds.
No row means insufficient trades, days, usable blocks, or censored execution.

{md_table(mc, ["data_tier", "venue", "family", "mode", "p_hit", "p_hit_high", "p_ruin", "median_equity", "p90_equity", "worst_dd", "p95_peak_effective_leverage", "trades_per_day"])}

## Monthly capital scaling

{msg_scale}

The capacity-capped replay uses the predeclared per-order ceiling, not a claim
that displayed depth is available. A 30-day rolling percentile on a short,
overlapping OOS sample is a sensitivity check, not a forecast. As arithmetic
only: at 1%, 2%, and 3% net/month, $3k requires $300k, $150k, and $100k,
respectively; $5k requires $500k, $250k, and about $166.7k.

{md_table(scale)}

See CSVs for the complete fee decomposition, per-tier time series, failed
stress cases, trial count, settlement-mark availability, and endpoint statuses.
"""
    (out / "report.md").write_text(md, encoding="utf-8")
    plots = ""
    if winner is not None:

        def same(a):
            if a.empty:
                return a
            return a.loc[
                (a.data_tier == winner.data_tier)
                & (a.venue == winner.venue)
                & (a.family == winner.family)
            ]

        eq = same(frames["curve"])
        g = same(frames["fan"])
        st = same(frames["stress"])
        if len(eq):
            plots += svg_lines(
                [("Settled equity", eq.equity)],
                f"{winner.venue} / {winner.family} / {winner.data_tier}",
            )
        if len(st):
            plots += waterfall(winner) + heat(st)
        for k, a in (g.groupby("mode") if len(g) else []):
            plots += svg_lines(
                [("p10", a.p10), ("p50", a.p50), ("p90", a.p90)],
                f"60-day replay bootstrap · {k}",
                (a.p10, a.p90),
            )
    sections = "".join(
        f"<h2>{escape(k)}</h2>" + a.head(150).to_html(index=False, escape=True)
        for k, a in frames.items()
        if k not in {"curve", "fan"}
    )
    (out / "dashboard.html").write_text(
        """<!doctype html><html lang="en"><meta charset="utf-8">
<title>BTC paper research</title><style>
body{font:15px system-ui;max-width:1400px;margin:2em auto;padding:0 1em;color:#172554}
table{border-collapse:collapse;display:block;overflow:auto}td,th{padding:.35em .5em;border-bottom:1px solid #ddd}
svg{display:block;max-width:800px;width:100%}figure{margin:1em 0}pre{white-space:pre-wrap}
</style><h1>BTC perpetuals research · paper only</h1>"""
        + plots
        + "<pre>"
        + escape(md.split("## Source coverage")[0])
        + "</pre>"
        + sections
        + "</html>",
        encoding="utf-8",
    )
    return msg


# =============================================================================
# Optional Telegram notification
# =============================================================================
def notify(text: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat = os.getenv("TELEGRAM_CHAT_ID")
    if not (token and chat):
        return False
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat, "text": text[:3500], "disable_web_page_preview": True},
            timeout=8,
        )
        return r.ok
    except requests.RequestException:
        return False


# =============================================================================
# Forward-only WebSocket paper probe (Binance -> CryptoHFTData -> OKX/HL)
# =============================================================================
ROTATE = 23.5 * 3600
WS_ERRORS = (TimeoutError, OSError, WebSocketException, ValueError, KeyError)


def now_ms() -> int:
    return time.time_ns() // 1_000_000


class LivePaper:
    def __init__(self, cfg: dict, venue: dict, source: str):
        self.cfg, self.v, self.source = cfg, venue, source
        self.eq = float(cfg["validation"]["start_equity"])
        self.lev = cfg["execution"]["isolated_leverage"]
        self.lat = cfg["execution"]["latency_ms"]
        self.pending, self.pos = None, None
        self.quote = None
        self.flow = deque()
        self.last_mark = None
        self.last_signal = 0
        self.n_quotes = 0
        self.ledger = []
        self.count = Counter()
        self.dead = False
        self.armed = time.monotonic() + 60

    def trade(self, t, q, s):
        self.flow.append((t, float(q), int(s)))
        while self.flow and self.flow[0][0] < t - 15_000:
            self.flow.popleft()

    def mark(self, t, p):
        self.last_mark = (t, float(p))

    def censor(self):
        if self.pos:
            self.count["POSITION_CENSORED_DISCONNECT_OR_END"] += 1
            self.dead = True
        if self.pending:
            self.count["PENDING_CANCELED_DISCONNECT_OR_END"] += 1
        self.pos, self.pending, self.quote = None, None, None
        self.last_mark = None
        self.flow.clear()
        self.armed = time.monotonic() + 60

    def on_quote(self, t, b, bq, a, aq):
        if not (0 < b < a and bq > 0 and aq > 0):
            return
        self.n_quotes += 1
        old, self.quote = self.quote, (b, bq, a, aq)
        mid = (a + b) / 2
        mark_fresh = self.last_mark and 0 <= t - self.last_mark[0] <= 5000
        if self.dead:
            return
        if self.pos:
            at, s, p, q, ef = self.pos
            if not mark_fresh:
                self.censor()
                return
            mark = self.last_mark[1]
            barrier = isolated_liq(p, self.lev, s, self.v["mmr"] + self.v["liquidation_fee"])
            if s * (mark - barrier) <= 0:
                self.finish(t, s, p, q, ef, mark, "liquidation")
            elif self.pending and t >= self.pending[0]:
                self.finish(t, s, p, q, ef, b if s == 1 else a, self.pending[2])
            elif self.pending is None:
                bp = s * (mid / p - 1) * 1e4
                why = "stop" if bp <= -15 else "target" if bp >= 27 else "time" if t - at >= 180_000 else ""
                if why:
                    self.pending = (t + self.lat, s, why)
            return
        if self.pending:
            due, s, _ = self.pending
            if t < due:
                return
            self.pending = None
            if t > due + 5000 or not mark_fresh:
                self.count["ENTRY_STALE"] += 1
                return
            p = quantize((a if s == 1 else b) * (1 + s * 5e-4), s, self.v)
            q = float(units(self.eq, self.cfg["validation"]["conservative_risk"], p, 0.0015, self.v, self.cfg))
            if q:
                self.pos = (t, s, p, q, p * q * self.v["taker"])
            else:
                self.count["SIZE_REJECT"] += 1
            return
        if not old or not mark_fresh or time.monotonic() < self.armed or t - self.last_signal < 60_000:
            return
        step = int(self.v["funding_hours"] * 3_600_000)
        if ((t // step) + 1) * step - t < 190_000 or t % step < 5000:
            return
        if (a - b) / mid > 0.0003:
            return
        pb, pqb, pa, pqa = old
        ask_pull = (1 - aq / pqa) if pa == a else (1 if a > pa else 0)
        bid_pull = (1 - bq / pqb) if pb == b else (1 if b < pb else 0)
        pull = ask_pull - bid_pull
        recent = [(q, s) for tm, q, s in self.flow if 0 <= t - tm <= 15_000]
        total = sum(q for q, s in recent)
        signed = sum(q * s for q, s in recent)
        side = 1 if pull > 0 else -1
        if abs(pull) >= 0.40 and len(recent) >= 20 and side * (bq - aq) > 0 and side * signed > 0.10 * total:
            self.last_signal = t
            self.pending = (t + self.lat, side, "entry")
            self.count["SIGNALS"] += 1

    def finish(self, t, s, p, q, ef, touch, why):
        px = quantize(touch * (1 - s * 5e-4), -s, self.v)
        fee = px * q * self.v["taker"]
        d = q * s * (px - p) - ef - fee
        if why == "liquidation":
            d = max(-p * q / self.lev - ef, q * s * (px - p) - ef - px * q * self.v["liquidation_fee"])
        self.eq = max(0, self.eq + d)
        self.ledger.append(
            dict(
                ts=t,
                data_source_used=self.source,
                side=s,
                quantity=q,
                entry=p,
                exit=px,
                net=d,
                equity=self.eq,
                reason=why,
            )
        )
        self.pending, self.pos = None, None
        self.dead = why == "liquidation" or self.eq < self.cfg["validation"]["ruin"]


async def ws_loop(url, label, queue, end, subscription=None, app_ping=None):
    async with connect(
        url,
        open_timeout=5,
        close_timeout=1,
        proxy=None,
        ping_interval=20,
        max_size=8 * 1024**2,
        max_queue=64,
    ) as ws:
        for sub in subscription or []:
            await ws.send(json.dumps(sub))
        until = min(end, time.monotonic() + ROTATE)
        while time.monotonic() < until:
            try:
                raw_msg = await asyncio.wait_for(
                    ws.recv(), timeout=min(15, max(0.01, until - time.monotonic()))
                )
            except TimeoutError:
                if time.monotonic() >= until:
                    break
                if app_ping:
                    await ws.send(app_ping)
                    continue
                raise
            received = now_ms()
            if raw_msg in ("pong", "ping"):
                continue
            obj = json.loads(raw_msg)
            await asyncio.wait_for(queue.put((received, label, obj)), timeout=2)


async def binance_rest(fetch: Fetcher, queue, end: float):
    while time.monotonic() < end:
        for k, path in [("openInterest", "openInterest"), ("premiumIndex", "premiumIndex"), ("fundingRate", "fundingRate")]:
            args = {"symbol": SYMBOL}
            if k == "fundingRate":
                args["limit"] = 3
            j = await asyncio.to_thread(fetch.js, FAPI + "/fapi/v1/" + path, args)
            if j is not None:
                await queue.put((now_ms(), k, j))
            elif fetch.log and fetch.log[-1]["status"] in (403, 418, 429, 451):
                return
        await asyncio.sleep(45)


async def pump(name: str, fetch: Fetcher, paper: LivePaper, end: float, emit):
    q = asyncio.Queue(maxsize=1024)
    tasks = []
    snapshot = None
    if name == "BINANCE":
        tasks = [
            asyncio.create_task(ws_loop(PUBLIC, "public", q, end)),
            asyncio.create_task(ws_loop(MARKET, "market", q, end)),
            asyncio.create_task(binance_rest(fetch, q, end)),
        ]
    elif name == "OKX":
        subs = [
            {
                "op": "subscribe",
                "args": [
                    {"channel": x, "instId": "BTC-USDT-SWAP"}
                    for x in ("books5", "trades", "mark-price", "open-interest", "funding-rate")
                ],
            }
        ]
        tasks = [
            asyncio.create_task(
                ws_loop("wss://ws.okx.com:8443/ws/v5/public", "okx", q, end, subs, "ping")
            )
        ]
    else:
        subs = [
            {"method": "subscribe", "subscription": {"type": x, "coin": "BTC"}}
            for x in ("l2Book", "trades", "activeAssetCtx")
        ]
        tasks = [
            asyncio.create_task(
                ws_loop("wss://api.hyperliquid.xyz/ws", "hl", q, end, subs, '{"method":"ping"}')
            )
        ]
    book = Book()
    pending = []
    last, valid = None, False
    counts = Counter()
    first = time.monotonic()
    try:
        while time.monotonic() < end:
            for task in (tasks[:2] if name == "BINANCE" else tasks):
                if task.done():
                    task.result()
                    return counts, valid
            try:
                t, label, zz = await asyncio.wait_for(
                    q.get(), min(3, max(0.01, end - time.monotonic()))
                )
            except TimeoutError:
                if time.monotonic() - first > 15 and not paper.n_quotes:
                    raise TimeoutError("no book")
                continue
            emit(t, name, label, zz)
            if now_ms() - t > 2000:
                raise TimeoutError("recorder backlog")
            if name == "BINANCE":
                stream = zz.get("stream", "")
                d = zz.get("data", zz)
                if not isinstance(d, dict):
                    continue
                event = d.get("e")
                if event == "aggTrade":
                    paper.trade(t, float(d.get("nq", d["q"])), -1 if d["m"] else 1)
                    counts["aggTrade"] += 1
                elif event == "markPriceUpdate":
                    paper.mark(t, d["p"])
                    counts["markPrice"] += 1
                elif event == "forceOrder":
                    counts["forceOrder_btc_lower_bound"] += int(d.get("o", {}).get("s") == SYMBOL)
                elif stream.endswith("@rpiDepth@500ms"):
                    counts["rpiDepth_observation_only"] += 1
                elif stream.endswith("@bookTicker"):
                    counts["bookTicker"] += 1
                    if valid:
                        paper.on_quote(t, *[float(d[k]) for k in ("b", "B", "a", "A")])
                elif event == "depthUpdate":
                    counts["depthUpdate"] += 1
                    if snapshot is None:
                        snapshot = asyncio.create_task(
                            asyncio.to_thread(
                                fetch.js,
                                FAPI + "/fapi/v1/depth",
                                {"symbol": SYMBOL, "limit": 1000},
                            )
                        )
                    pending.append(d)
                    if len(pending) > 500:
                        raise TimeoutError("cannot bridge depth snapshot")
                    if not snapshot.done():
                        continue
                    if last is None:
                        snap = snapshot.result()
                        if not isinstance(snap, dict) or "lastUpdateId" not in snap:
                            raise ValueError("depth snapshot unavailable")
                        last = int(snap["lastUpdateId"])
                        emit(now_ms(), name, "depth_snapshot", snap)
                        for i, k in enumerate(("bids", "asks")):
                            for p, s in snap[k]:
                                book.update(i, float(p), float(s))
                    for u in pending:
                        if int(u["u"]) < last:
                            continue
                        if not valid and not int(u["U"]) <= last <= int(u["u"]):
                            raise ValueError("depth bridge gap")
                        if valid and int(u["pu"]) != last:
                            raise ValueError("depth sequence gap")
                        for i, k in enumerate(("b", "a")):
                            for p, s in u[k]:
                                book.update(i, float(p), float(s))
                        last, valid = int(u["u"]), True
                    pending.clear()
                    counts["validated_book_updates"] += int(valid and book.top() is not None)
                if time.monotonic() - first > 15 and not valid:
                    raise TimeoutError("no verified depth stream")
            elif name == "OKX":
                if zz.get("event") == "error":
                    raise ValueError("OKX subscription rejected")
                channel = zz.get("arg", {}).get("channel")
                for d in zz.get("data", []):
                    if channel == "books5" and d["bids"] and d["asks"]:
                        b, bq = d["bids"][0][:2]
                        a, aq = d["asks"][0][:2]
                        paper.on_quote(t, *map(float, (b, bq, a, aq)))
                    elif channel == "trades":
                        paper.trade(t, d["sz"], 1 if d["side"] == "buy" else -1)
                    elif channel == "mark-price":
                        paper.mark(t, d["markPx"])
                    if channel:
                        counts[channel] += 1
            else:
                channel, d = zz.get("channel"), zz.get("data")
                if channel == "l2Book" and d and all(d["levels"]):
                    b, a = (side[0] for side in d["levels"])
                    paper.on_quote(t, *map(float, (b["px"], b["sz"], a["px"], a["sz"])))
                elif channel == "trades" and d:
                    for x in d:
                        paper.trade(t, x["sz"], 1 if x["side"] == "B" else -1)
                elif channel == "activeAssetCtx" and d:
                    paper.mark(t, d["ctx"]["markPx"])
                if channel:
                    counts[channel] += 1
            if name != "BINANCE" and time.monotonic() - first > 15 and not paper.n_quotes:
                raise TimeoutError("no fallback book")
        return counts, valid
    finally:
        paper.censor()
        if snapshot is not None:
            tasks.append(snapshot)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def catch_up(fetch: Fetcher, hour):
    q, l_df, mark = fetch.chd_many(
        hour,
        [
            ("orderbook", chd_book),
            ("liquidations", chd_liq),
            ("mark_price", lambda p: pq.ParquetFile(p).metadata.num_rows),
        ],
    )
    return (
        None
        if q is None or not len(q)
        else dict(
            hour=str(hour),
            data_tier="FULL_L2_CRYPTOHFT",
            data_source_used="CRYPTOHFTDATA",
            book_rows=len(q),
            liquidation_minutes=None if l_df is None else len(l_df),
            mark_rows=mark,
            execution="DELAYED_RECORDER_ONLY",
        )
    )


async def run_live_probe(args, cfg: dict):
    out = Path(args.out) / "live"
    out.mkdir(parents=True, exist_ok=True)
    fetch = Fetcher(cfg, args.cache)
    rest, ws = await fetch.probe()
    end = time.monotonic() + args.minutes * 60
    ledger, records = [], []
    raw_fh = gzip.open(args.raw, "at", encoding="utf-8") if args.raw else None
    nbytes = 0

    def emit(t, venue, channel, d):
        nonlocal nbytes
        if raw_fh is None or nbytes >= args.raw_mb * 1024**2:
            return
        text = json.dumps(
            dict(receive_ms=t, venue=venue, channel=channel, data=d), separators=(",", ":")
        ) + "\n"
        raw_fh.write(text)
        nbytes += len(text.encode())

    try:
        if rest and ws:
            paper = LivePaper(cfg, cfg["venues"]["binance_usdm"], "BINANCE")
            while time.monotonic() < end:
                try:
                    counts, valid = await pump("BINANCE", fetch, paper, end, emit)
                    records.append(
                        dict(
                            data_source_used="BINANCE",
                            data_tier="FULL_L2_LIVE" if valid else "BARS_ONLY",
                            status="SEGMENT_ENDED",
                            counts=dict(counts),
                        )
                    )
                    if not valid:
                        break
                    if time.monotonic() < end:
                        await asyncio.sleep(2)
                except WS_ERRORS as ex:
                    records.append(
                        dict(
                            data_source_used="BINANCE",
                            status=type(ex).__name__,
                            ws_status=getattr(getattr(ex, "response", None), "status_code", None),
                        )
                    )
                    break
            ledger.extend(paper.ledger)
            records.append(dict(source="BINANCE", paper_diagnostics=dict(paper.count)))
        if time.monotonic() < end:
            hour = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=75)).floor("h")
            chd_res = await asyncio.to_thread(catch_up, fetch, hour)
            if chd_res:
                records.append(chd_res)
                while time.monotonic() + 15 < end:
                    await asyncio.sleep(min(60, max(0, end - time.monotonic())))
                    h = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=75)).floor("h")
                    if h > hour:
                        hour = h
                        chd_res = await asyncio.to_thread(catch_up, fetch, h)
                        if chd_res:
                            records.append(chd_res)
                        else:
                            break
        for name in ("OKX", "HYPERLIQUID"):
            if time.monotonic() + 3 >= end:
                break
            venue = cfg["venues"][name.lower()]
            paper = LivePaper(cfg, venue, name)
            try:
                counts, _ = await pump(name, fetch, paper, end, emit)
                records.append(
                    dict(
                        data_source_used=name,
                        data_tier="BARS_ONLY",
                        status="DEGRADED_PUBLIC_BOOK_PROBE",
                        counts=dict(counts),
                    )
                )
            except WS_ERRORS as ex:
                records.append(
                    dict(
                        data_source_used=name,
                        status=type(ex).__name__,
                        ws_status=getattr(getattr(ex, "response", None), "status_code", None),
                    )
                )
            ledger.extend(paper.ledger)
            records.append(dict(source=name, paper_diagnostics=dict(paper.count)))
    finally:
        if raw_fh:
            raw_fh.close()
        (out / "probe.json").write_text(
            json.dumps(
                dict(
                    segments=records,
                    requests=fetch.log,
                    scope="FORWARD_ONLY_NOT_OOS_EVIDENCE",
                    uncompressed_raw_bytes=nbytes,
                ),
                indent=2,
            ),
            encoding="utf-8",
        )
        pd.DataFrame(ledger).to_csv(out / "paper_ledger.csv", index=False)
        summary = (
            f"## Forward paper probe\n\nClosed trades: {len(ledger)}. "
            f"See `live/probe.json` for feed statuses, gaps, and censored positions.\n"
        )
        (out / "summary.md").write_text(summary, encoding="utf-8")
        print(summary)
        if os.getenv("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
                f.write(summary)
        notify(summary)


# =============================================================================
# Built-in unit tests (verify invariants before fetching market data)
# =============================================================================
class Invariants(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.v = self.cfg["venues"]["binance_usdm"]

    def test_minimum_never_rounds_up(self):
        # Too little risk -> 0
        self.assertEqual(float(units(30, 0.0001, 60000, 0.0015, self.v, self.cfg)), 0.0)
        # 0.001 BTC * 49000 = $49 < $50 Binance min -> MUST be 0 (never round up to 0.002 = $98 > $90 cap)
        self.assertEqual(float(units(30, 0.015, 49000, 0.0015, self.v, self.cfg)), 0.0)
        # 0.001 BTC * 55000 = $55 (within [$50 min, $90 gross cap])
        q = float(units(30, 0.015, 55000, 0.0015, self.v, self.cfg))
        self.assertGreaterEqual(q * 55000, 50)
        self.assertLessEqual(q * 55000, 90)
        self.assertAlmostEqual(q / self.v["step"], round(q / self.v["step"]))

    def test_price_and_margin(self):
        self.assertAlmostEqual(quantize(50000.04, 1, self.v), 50000.1)
        self.assertAlmostEqual(quantize(50000.04, -1, self.v), 50000.0)
        hl = self.cfg["venues"]["hyperliquid"]
        self.assertEqual(quantize(101111.92, 1, hl), 101112.0)
        for s in (-1, 1):
            p, lev, m, f = 50000, 8, 0.01, -3
            x = isolated_liq(p, lev, s, m, f)
            self.assertAlmostEqual(p / lev + f + s * (x - p), x * m)

    def test_minute_close_and_witness_volume(self):
        a = Agg(0, 250, True)
        a.add(
            np.array([1, 2, 3, MIN]),
            np.array([99.0, 98.0, 98.0, 100.0]),
            np.array([9.0, 2.0, 3.0, 1.0]),
            np.array([True, True, True, False]),
        )
        f, t = a.result()
        self.assertEqual(f.loc[MIN, "delta"], -14)
        self.assertEqual(f.loc[2 * MIN, "delta"], 1)
        self.assertEqual(t.loc[0, "sell"], 98)
        self.assertEqual(t.loc[0, "sq"], 5)

    def test_spot_microseconds(self):
        start = 1790000000000 // 86_400_000 * 86_400_000
        s = f"1,50000,0.01,1,1,{start * 1000 + 1234},false,true\n".encode()
        a, _ = aggregate_csv(io.BufferedReader(io.BytesIO(s)), start, 250, False)
        self.assertAlmostEqual(a.iloc[0].delta, 0.01)

    def test_causal_alignment_and_zscore(self):
        f = pd.DataFrame({"oi": [2.0, 3.0]}, index=[0, 300000])
        self.assertEqual(align(f, [300000], lag=300000, tolerance=0).iloc[0, 0], 2.0)
        x = pd.Series(np.arange(20, dtype=float))
        y = x.copy()
        y.iloc[15:] += 1000
        pd.testing.assert_series_equal(z(x, 5).iloc[:15], z(y, 5).iloc[:15])

    def test_latency_search_and_touch(self):
        t = Tape.__new__(Tape)
        t.t = np.array([0, 250, 500, 750, 1000])
        self.assertEqual(t.ix(251), 2)
        self.assertEqual(t.ix(1), 1)
        t.sell = np.array([98.0, 100.0, 100.0, 99.0, 100.0])
        t.sq = np.ones(5) * 10
        t.e = {"witness_participation": 0.25}
        rng = np.random.default_rng(1)
        self.assertEqual(t.hit(1, 5, 1, 100, 250, 0, rng), 3)
        self.assertIsNone(t.hit(1, 3, 1, 100, 250, 0, rng))

    def test_book_deletion(self):
        b = Book()
        b.update(0, 99, 1)
        b.update(0, 98, 2)
        b.update(1, 100, 1)
        b.update(0, 99, 0)
        self.assertEqual(b.top(), (98, 2, 100, 1))

    def test_zero_hits_not_zero_probability(self):
        lo, hi = exact_ci(0, 10000)
        self.assertEqual(lo, 0.0)
        self.assertGreater(hi, 0.0)


def run_self_tests() -> bool:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Invariants)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return res.wasSuccessful()


# =============================================================================
# CLI Entrypoint
# =============================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["smoke", "full", "wfo", "live", "test"], default="smoke")
    p.add_argument("--config", help="optional path to override YAML config")
    p.add_argument("--start", help="optional UTC YYYY-MM-DD")
    p.add_argument("--end", help="optional UTC YYYY-MM-DD (exclusive)")
    p.add_argument("--out", default="out")
    p.add_argument("--cache", default=".cache")
    p.add_argument("--skip-tail", action="store_true")
    p.add_argument("--skip-tests", action="store_true")
    p.add_argument("--minutes", type=float, default=60, help="duration for --mode live")
    p.add_argument("--raw", help="optional local gzip JSONL capture for --mode live")
    p.add_argument("--raw-mb", type=int, default=500)
    a = p.parse_args()

    if a.mode == "test":
        sys.exit(0 if run_self_tests() else 1)

    if not a.skip_tests and not run_self_tests():
        print("Self-tests failed; aborting run.", file=sys.stderr)
        sys.exit(1)

    cfg = load_config(a.config)

    if a.mode == "live":
        if a.minutes <= 0:
            p.error("--minutes must be positive")
        asyncio.run(run_live_probe(a, cfg))
        return

    start = utc(a.start if a.start else cfg["start"])
    end = utc(a.end if a.end else cfg["end"])
    if start != start.floor("D") or end != end.floor("D") or not start < end:
        p.error("dates must be UTC midnights, with start < end")
    if end > pd.Timestamp.now(tz="UTC").floor("D"):
        p.error("end must not include an incomplete UTC day; tail probe covers recent data")
    if a.mode == "smoke":
        start = max(start, end - pd.Timedelta(days=cfg["smoke_days"]))
    bucket = cfg["execution"]["bucket_ms"]
    if bucket <= 0 or 60000 % bucket or min(cfg["execution"]["latency_stress_ms"]) <= 0:
        p.error("bucket_ms must divide one minute and latency must be positive")

    fetch = Fetcher(cfg, a.cache)
    rest, ws = asyncio.run(fetch.probe())
    meta = {"binance_rest": rest, "binance_market_ws": ws}
    if not a.skip_tail:
        meta["tail"] = recent_tail(fetch, rest)

    dates = pd.date_range(start, end, inclusive="left", freq="D")
    ds, manifest = get_days(fetch, dates, rest)
    out = Path(a.out)
    out.mkdir(exist_ok=True, parents=True)
    (out / "acquisition.json").write_text(json.dumps(fetch.log, indent=2), encoding="utf-8")
    (out / "effective_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    result = run_validation(ds, cfg, a.mode)
    msg = write_report(out, result, manifest, fetch.log, meta, a.mode)
    fetch.prune()
    print(msg)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        text = (out / "report.md").read_text(encoding="utf-8")
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text[:48_000])
    notify(f"BTC paper lab ({a.mode}) · {start.date()} to {end.date()} (exclusive)\n{msg}")


if __name__ == "__main__":
    main()
