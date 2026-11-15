"""
Cao du lieu Input cho VN-RiskFM (theo muc 2 cua de cuong):
  - OHLCV chi so VN30 va 30 ma thanh phan
  - Giao dich khoi ngoai (tung ma + tong VN30)
  - USD/VND
  - S&P 500, Nasdaq, VIX (phien My)
Giai doan: 2015-01-01 -> hom nay.

Nguon:
  - VNDirect finfo API : gia co phieu (raw + dieu chinh), khoi ngoai, chi so VN30 (tu 2017-08)
  - SSI iBoard API     : OHLCV chi so VN30 tu 2015
  - Yahoo Finance chart: ^GSPC, ^IXIC, ^VIX, VND=X

Chay:  python scrape_data.py
Ket qua: data/raw/*.csv va data/processed/vn30_panel.csv
"""
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

START = "2015-01-01"
END = datetime.now().strftime("%Y-%m-%d")
ROOT = Path(__file__).resolve().parent / "data"
RAW, PROC = ROOT / "raw", ROOT / "processed"
H = {"User-Agent": "Mozilla/5.0"}
VND = "https://api-finfo.vndirect.com.vn/v4"
S = requests.Session()
S.headers.update(H)


def get_json(url, params=None, tries=4):
    for i in range(tries):
        try:
            r = S.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            print(f"  HTTP {r.status_code} -> thu lai")
        except requests.RequestException as e:
            print(f"  loi {e} -> thu lai")
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"Khong tai duoc {url} {params}")


def vnd_all(endpoint, q, sort, size=2000):
    """Lay toan bo cac trang tu VNDirect finfo."""
    rows, page = [], 1
    while True:
        js = get_json(f"{VND}/{endpoint}", {"q": q, "sort": sort, "size": size, "page": page})
        rows += js.get("data", [])
        if page >= js.get("totalPages", 1):
            break
        page += 1
        time.sleep(0.3)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- VN30 list
def vn30_constituents():
    js = get_json(f"{VND}/stocks", {"q": "indexCode:VN30", "size": 50, "fields": "code"})
    return sorted(d["code"] for d in js["data"])


# ---------------------------------------------------------------- stocks
def stock_prices(code):
    df = vnd_all("stock_prices", f"code:{code}~date:gte:{START}~date:lte:{END}", "date:asc")
    if df.empty:
        return df
    keep = ["code", "date", "open", "high", "low", "close", "nmVolume", "nmValue",
            "ptVolume", "ptValue", "adOpen", "adHigh", "adLow", "adClose", "basicPrice"]
    df = df[[c for c in keep if c in df.columns]].rename(columns={
        "nmVolume": "volume", "nmValue": "value", "ptVolume": "pt_volume", "ptValue": "pt_value",
        "adOpen": "adj_open", "adHigh": "adj_high", "adLow": "adj_low", "adClose": "adj_close",
        "basicPrice": "ref_price"})
    return df


def foreign_flows(code):
    df = vnd_all("foreigns", f"code:{code}~tradingDate:gte:{START}~tradingDate:lte:{END}", "tradingDate:asc")
    if df.empty:
        return df
    keep = ["code", "tradingDate", "buyVol", "sellVol", "netVol", "buyVal", "sellVal", "netVal",
            "totalRoom", "currentRoom"]
    df = df[[c for c in keep if c in df.columns]].rename(columns={
        "tradingDate": "date", "buyVol": "fr_buy_vol", "sellVol": "fr_sell_vol", "netVol": "fr_net_vol",
        "buyVal": "fr_buy_val", "sellVal": "fr_sell_val", "netVal": "fr_net_val",
        "totalRoom": "fr_total_room", "currentRoom": "fr_current_room"})
    return df


# ---------------------------------------------------------------- VN30 index
def vn30_index():
    # SSI iBoard: OHLCV chi so VN30 tu 2015 (VNDirect/DNSE chi co tu 2017/2020), goi theo tung nam
    parts = []
    for y in range(int(START[:4]), int(END[:4]) + 1):
        t0 = int(datetime(y, 1, 1, tzinfo=timezone.utc).timestamp())
        t1 = int(datetime(y, 12, 31, 23, 59, tzinfo=timezone.utc).timestamp())
        js = get_json("https://iboard-api.ssi.com.vn/statistics/charts/history",
                      {"resolution": "1D", "symbol": "VN30", "from": t0, "to": t1})["data"]
        if js and js.get("t"):
            parts.append(pd.DataFrame({"t": js["t"], "open": js["o"], "high": js["h"], "low": js["l"],
                                       "close": js["c"], "volume": js["v"]}))
        time.sleep(0.3)
    dn = pd.concat(parts, ignore_index=True)
    dn["date"] = (pd.to_datetime(dn["t"].astype(int), unit="s", utc=True)
                  .dt.tz_convert("Asia/Ho_Chi_Minh").dt.strftime("%Y-%m-%d"))
    dn = dn.drop(columns="t").drop_duplicates("date").sort_values("date")
    for c in ["open", "high", "low", "close", "volume"]:
        dn[c] = pd.to_numeric(dn[c])

    # VNDirect: them gia tri giao dich, do rong thi truong
    vd = vnd_all("vnmarket_prices", f"code:VN30~date:gte:{START}~date:lte:{END}", "date:asc")
    vd = vd[["date", "accumulatedVal", "advances", "declines", "noChange"]].rename(
        columns={"accumulatedVal": "value", "advances": "n_up", "declines": "n_down", "noChange": "n_flat"})
    df = dn.merge(vd, on="date", how="left")
    df.insert(0, "code", "VN30")
    return df


# ---------------------------------------------------------------- Yahoo
def yahoo(symbol, name):
    p1 = int(datetime.strptime(START, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
    p2 = int(time.time())
    js = get_json(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
                  {"period1": p1, "period2": p2, "interval": "1d", "events": "history"})
    res = js["chart"]["result"][0]
    tz = res["meta"]["exchangeTimezoneName"]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({"open": q["open"], "high": q["high"], "low": q["low"],
                       "close": q["close"], "volume": q["volume"]})
    if "adjclose" in res["indicators"]:
        df["adj_close"] = res["indicators"]["adjclose"][0]["adjclose"]
    # ngay giao dich theo gio san (vd New York) -> tranh lech ngay
    df.insert(0, "date", pd.to_datetime(res["timestamp"], unit="s", utc=True)
              .tz_convert(tz).strftime("%Y-%m-%d"))
    df = df.dropna(subset=["close"]).drop_duplicates("date", keep="last")
    df.insert(0, "code", name)
    return df


# ---------------------------------------------------------------- panel
def build_panel(vn30, fr_vn30, ext):
    """Bang muc chi so, moi dong = 1 phien VN.
    Du lieu My cua phien gan nhat co ngay < ngay VN (da dong cua luc ~4:00 sang gio VN)
    -> 'My tre 1 phien', khong dung thong tin tuong lai."""
    p = vn30[["date", "open", "high", "low", "close", "volume", "value"]].copy()
    p.columns = ["date"] + [f"vn30_{c}" for c in p.columns[1:]]
    if not fr_vn30.empty:
        f = fr_vn30[["date", "fr_buy_val", "fr_sell_val", "fr_net_val", "fr_net_vol"]]
        p = p.merge(f.add_prefix("vn30_").rename(columns={"vn30_date": "date"}), on="date", how="left")
    p["date"] = pd.to_datetime(p["date"])
    p = p.sort_values("date")

    for name, df in ext.items():
        d = df[["date", "open", "high", "low", "close"]].copy()
        d["date"] = pd.to_datetime(d["date"])
        d = d.sort_values("date")
        d.columns = ["date"] + [f"{name}_{c}" for c in d.columns[1:]]
        # luu lai ngay nguon de kiem tra; voi USD/VND nen ngay t chua dong luc 8:30 -> cung lay ngay < t
        d[f"{name}_date"] = d["date"]
        p = pd.merge_asof(p, d, on="date", direction="backward", allow_exact_matches=False)
    p["date"] = p["date"].dt.strftime("%Y-%m-%d")
    for c in [c for c in p.columns if c.endswith("_date") and c != "date"]:
        p[c] = p[c].dt.strftime("%Y-%m-%d")
    return p


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    PROC.mkdir(parents=True, exist_ok=True)
    print(f"Giai doan {START} -> {END}")

    codes = vn30_constituents()
    print(f"VN30 hien tai ({len(codes)} ma): {', '.join(codes)}")
    pd.DataFrame({"code": codes, "as_of": END}).to_csv(RAW / "vn30_constituents.csv", index=False)

    print("Chi so VN30 ...")
    vn30 = vn30_index()
    vn30.to_csv(RAW / "vn30_index.csv", index=False)
    fr_vn30 = foreign_flows("VN30")
    fr_vn30.to_csv(RAW / "vn30_index_foreign.csv", index=False)

    prices, foreigns = [], []
    for i, c in enumerate(codes, 1):
        p = stock_prices(c)
        f = foreign_flows(c)
        print(f"[{i:2d}/{len(codes)}] {c}: gia {len(p)} phien"
              f" ({p['date'].min() if len(p) else '-'}), khoi ngoai {len(f)} phien")
        prices.append(p)
        foreigns.append(f)
        time.sleep(0.3)
    px = pd.concat(prices, ignore_index=True)
    fr = pd.concat(foreigns, ignore_index=True)
    px.to_csv(RAW / "vn30_stocks_ohlcv.csv", index=False)
    fr.to_csv(RAW / "vn30_stocks_foreign.csv", index=False)
    px.merge(fr, on=["code", "date"], how="left").to_csv(PROC / "vn30_stocks_panel.csv", index=False)

    ext = {}
    for sym, name in [("^GSPC", "sp500"), ("^IXIC", "nasdaq"), ("^VIX", "vix"), ("VND=X", "usdvnd")]:
        print(f"Yahoo {sym} ...")
        ext[name] = yahoo(sym, name)
        ext[name].to_csv(RAW / f"{name}.csv", index=False)
        time.sleep(1)

    panel = build_panel(vn30, fr_vn30, ext)
    panel.to_csv(PROC / "vn30_panel.csv", index=False)

    print("\n=== Tom tat ===")
    for f in sorted(list(RAW.glob("*.csv")) + list(PROC.glob("*.csv"))):
        d = pd.read_csv(f)
        rng = f"{d['date'].min()} -> {d['date'].max()}" if "date" in d else ""
        print(f"{f.relative_to(ROOT)}: {len(d):,} dong x {d.shape[1]} cot  {rng}")


if __name__ == "__main__":
    main()
