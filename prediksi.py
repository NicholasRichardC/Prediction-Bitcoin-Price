"""Prediksi Close BTC 7 hari ke depan dengan model terpilih (GRU setelah SHAP). Taruh di folder proyek.
  python prediksi.py --cek   -> cocokkan hasil dengan predictions/*.csv (tanpa internet)
  python prediksi.py         -> prediksi dari data terbaru
"""
import io, json, os, re, sys, time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)                                   # common.py memakai path relatif
sys.path.insert(0, str(ROOT))
try:
    import torch                                 # diimpor sebelum TensorFlow (menghindari bentrok DLL di Windows)
except ImportError:
    torch = None
import joblib, requests
from common import *
import simpletm_utils as S

MODELS = ["gru_shap"]                            # model terpilih: MAE uji terendah


# ---------------------------------------------------------------- data terbaru (aturan = notebook 01)
def _fred_key():
    key = os.environ.get("FRED_API_KEY")
    if not key:
        nb = ROOT / "01_data_collection.ipynb"
        hit = re.search(r'FRED_API_KEY = \\?"([0-9a-f]{32})', nb.read_text(encoding="utf-8")) if nb.exists() else None
        key = hit.group(1) if hit else None
    if not key:
        raise RuntimeError("Set environment variable FRED_API_KEY")
    return key


def _fred(sid) -> pd.DataFrame:
    """Kolom date dan value. Pakai API bila ada key; bila tidak ada atau gagal, pakai CSV publik FRED."""
    try:
        r = requests.get("https://api.stlouisfed.org/fred/series/observations", timeout=30,
                         params={"series_id": sid, "api_key": _fred_key(), "file_type": "json", "observation_start": "2014-01-01"})
        r.raise_for_status()
        return pd.DataFrame(r.json()["observations"])
    except Exception as e:                       # jangan cetak pesannya: URL berisi API key
        print(f"FRED API dilewati untuk {sid}: {type(e).__name__}")
    r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": sid, "cosd": "2014-01-01"}, timeout=30)
    r.raise_for_status()
    f = pd.read_csv(io.StringIO(r.text))
    f.columns = ["date", "value"]
    return f


def unduh_data() -> pd.DataFrame:
    import yfinance as yf
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()

    def yahoo(ticker):
        for percobaan in range(4):               # Yahoo kadang membalas kosong sesaat; ulangi dengan jeda
            df = yf.download(ticker, start=DOWNLOAD_START, interval=FREQ, auto_adjust=False, progress=False)
            if df is not None and not df.empty:
                break
            time.sleep(3 * (percobaan + 1))
        if df is None or df.empty:
            raise RuntimeError(f"Data Yahoo kosong untuk {ticker}")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize().astype("datetime64[ns]")
        df = df[~df.index.duplicated(keep="last")].sort_index()
        return df[df.index < today]              # lilin hari ini belum selesai

    btc = yahoo("BTC-USD")
    daily = pd.DataFrame({f"BTC_{c}": btc[c] for c in ["Open", "High", "Low", "Close", "Volume"]})
    for name, t in {"Gold": "GC=F", "Oil_WTI": "CL=F", "SP500": "^GSPC", "NASDAQ": "^IXIC"}.items():
        daily[name] = yahoo(t)["Close"].reindex(daily.index)
    daily.index.name = "Date"
    for name, (sid, lag) in {"Interest_Rate": ("FEDFUNDS", 1), "CPI": ("CPIAUCSL", 15)}.items():
        f = _fred(sid)
        f["available"] = (pd.to_datetime(f["date"]) + pd.offsets.MonthEnd(0) + pd.Timedelta(days=lag)).astype("datetime64[ns]")
        f[name] = pd.to_numeric(f["value"], errors="coerce")
        f = f.dropna(subset=[name]).sort_values("available")[["available", name]]
        daily = pd.merge_asof(daily.reset_index(), f, left_on="Date", right_on="available").drop(columns="available").set_index("Date")
    daily = daily.ffill()
    ema = lambda n: daily["BTC_Close"].ewm(span=n, adjust=False, min_periods=n).mean()
    daily["MACD"] = ema(12) - ema(26)
    return daily.loc[daily.index >= pd.Timestamp(START_DATE), BASE_FEATURES].dropna()


def gabung(data: Data, raw: pd.DataFrame):
    """Data penelitian dipakai apa adanya; hanya tanggal sesudahnya yang ditambahkan dari unduhan baru."""
    baru = stationary_features(raw).dropna()
    baru = baru[baru.index > data.base.index[-1]]
    base = pd.concat([data.base[STAT_FEATURES], baru])
    old = pd.read_csv(DATA_DIR / "btc_daily_dataset.csv", index_col=0, parse_dates=True)[CLOSE]
    close = pd.concat([old, raw[CLOSE][raw.index > old.index[-1]]])
    return base, close


# ---------------------------------------------------------------- muat model
def _repo():
    if not (S.REPO_DIR / "model" / "SimpleTM.py").exists():
        hits = [p for p in ROOT.rglob("SimpleTM.py") if p.parent.name == "model"]
        if not hits:
            raise FileNotFoundError("Folder repo SimpleTM tidak ditemukan")
        S.REPO_DIR = hits[0].parent.parent


def muat(name):
    d = MODEL_DIR / name
    meta = json.load(open(d / "meta.json"))
    if name.startswith("simpletm"):
        _repo()
        Model = S.load_repo_model_class()
        hp, ch = meta["hp"], meta["channels"]
        keys = ["seq_len", "use_norm", "geomattn_dropout", "alpha", "kernel_size", "d_model", "dropout", "factor",
                "requires_grad", "wv", "m", "e_layers", "d_ff", "activation"]
        cfg = SimpleNamespace(**{k: hp[k] for k in keys}, pred_len=H, output_attention=False, embed="timeF", freq="d", dec_in=len(ch))
        net = Model(cfg)
        net.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
        return meta, net.eval(), joblib.load(d / "scaler.joblib")
    if meta["kind"] == "xgb":
        import xgboost as xgb
        net = xgb.XGBRegressor(); net.load_model(str(d / "model.json"))
    else:
        import tensorflow as tf
        net = tf.keras.models.load_model(d / "model.keras")
    return meta, net, joblib.load(d / "scalers.joblib")


# ---------------------------------------------------------------- prediksi
def prediksi_return(loaded, data: Data, base: pd.DataFrame, as_of) -> float:
    """Return 7 hari dari tanggal `as_of`. Batas anomali dari data train; scaler tersimpan (tanpa fit ulang)."""
    meta, net, sc = loaded
    last = int(data.pos[meta["fit_end"] - 1])
    F = base.loc[:as_of, STAT_FEATURES].values.astype(float)
    lo, hi = anomaly_fences(F, last, TUKEY_K, data.exempt_idx)
    clean = pd.DataFrame(apply_fences(F, meta["anomaly"], lo, hi, interp_until=last), columns=STAT_FEATURES)
    if "channels" in meta:                                                  # SimpleTM
        ch = meta["channels"]; ci = ch.index(S.CLOSE_CH)
        V = clean[ch].values.copy(); V[:, ci] = np.expm1(V[:, ci])          # return harian biasa
        X = sc.transform(V[-meta["hp"]["seq_len"]:])
        with torch.no_grad():
            out = net(torch.tensor(X[None], dtype=torch.float32), None, None, None)[0].numpy()
        return float(np.prod(1 + out[0, :, ci] * sc.scale_[ci] + sc.mean_[ci]) - 1)
    X = sc["sx"].transform(add_lags(clean)[meta["cols"]].values[-1:].astype(float))
    if meta["kind"] == "xgb":
        y = net.predict(X)
    else:
        y = net.predict(X[:, seq_index(meta["cols"])[0]], verbose=0)
    return float(sc["sy"].inverse_transform(np.reshape(y, (-1, 1)))[0, 0])


def prediksi_semua(data, base, close, as_of=None, cache=None):
    as_of = base.index[-1] if as_of is None else as_of
    cache = {} if cache is None else cache
    rows = []
    for name in MODELS:
        try:
            if name not in cache:
                cache[name] = muat(name)
            r = prediksi_return(cache[name], data, base, as_of)
            rows.append({"model": name, "return_7_hari": r, "prediksi_harga": float(close.loc[as_of] * (1 + r))})
        except Exception as e:
            print(f"GAGAL {name}: {type(e).__name__}: {e}")
    return pd.DataFrame(rows, columns=["model", "return_7_hari", "prediksi_harga"]).set_index("model")


def cek():
    data = Data()
    base, close = data.base, pd.read_csv(DATA_DIR / "btc_daily_dataset.csv", index_col=0, parse_dates=True)[CLOSE]
    as_of = data.test_dates[-1]
    tab = prediksi_semua(data, base, close, as_of)
    tab["tersimpan"] = [pd.read_csv(PRED_DIR / f"{n}.csv", index_col=0, parse_dates=True).loc[as_of, "y_pred"] for n in tab.index]
    tab["cocok"] = np.isclose(tab["prediksi_harga"], tab["tersimpan"], rtol=1e-4)
    print(tab.round(4))


if __name__ == "__main__":
    if "--cek" in sys.argv:
        cek()
    else:
        data = Data()
        base, close = gabung(data, unduh_data())
        tanggal = base.index[-1]
        print(f"Data s/d {tanggal.date()} | Close {close.loc[tanggal]:,.2f} | prediksi untuk {(tanggal + pd.Timedelta(days=H)).date()}")
        print(prediksi_semua(data, base, close).round(4))
