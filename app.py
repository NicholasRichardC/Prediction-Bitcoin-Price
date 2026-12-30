"""Web prediksi BTC 7 hari. Letakkan di folder proyek (sejajar common.py dan prediksi.py).
Jalankan: uvicorn app:app --port 8000
"""
import threading, time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import prediksi as P  # memakai pipeline penelitian apa adanya
import pandas as pd
from common import CLOSE, DATA_DIR, MODEL_DIR, load_bundle, metrics
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

app = FastAPI(title="Prediksi BTC 7 Hari")
ROOT = Path(__file__).resolve().parent
DEFAULT = "lstm_all"
data = P.Data()
lock = threading.Lock()  # TensorFlow dan cache dipakai bergantian
models, backtests, live = {}, {}, {"t": 0, "value": None}


def daftar():
    # SimpleTM tidak disertakan: butuh kode repo resminya
    return sorted(p.parent.name for p in MODEL_DIR.glob("*/meta.json")
                  if not p.parent.name.startswith("simpletm"))


def cek(name):
    if name not in daftar():
        raise HTTPException(404, f"Model '{name}' tidak ditemukan")


def data_terbaru(refresh):
    """Unduhan baru disimpan 1 jam. Bila gagal, pakai data penelitian dan beri peringatan."""
    if not refresh and live["value"] and time.time() - live["t"] < 3600:
        return live["value"]
    try:
        base, close = P.gabung(data, P.unduh_data())
        live.update(t=time.time(), value=(base, close, None))
        return live["value"]
    except Exception as e:
        print("Gagal mengunduh data:", type(e).__name__, e)
        raw = pd.read_csv(DATA_DIR / "btc_daily_dataset.csv", index_col=0, parse_dates=True)
        return data.base, raw[CLOSE], "Data terbaru gagal diunduh. Ini memakai data penelitian lama."


@app.get("/api/models")
def api_models():
    return {"models": daftar(), "default": DEFAULT}


@app.get("/api/predict")
def api_predict(model: str = DEFAULT, refresh: bool = False, tanggal: date | None = None):
    cek(model)
    with lock:
        base, close, warning = data_terbaru(refresh)
        if model not in models:
            models[model] = P.muat(model)
        # Hanya periode uji dan sesudahnya; paling jauh H hari setelah data terakhir
        lo = (data.test_dates[0] + timedelta(days=P.H)).date()
        hi = (base.index[-1] + timedelta(days=P.H)).date()
        target = tanggal or hi
        if not lo <= target <= hi:
            raise HTTPException(400, f"Pilih tanggal antara {lo} dan {hi}")
        t = pd.Timestamp(target - timedelta(days=P.H))
        if t not in base.index:
            raise HTTPException(400, f"Tidak ada data untuk {t.date()}")
        r = P.prediksi_return(models[model], data, base, t)
    now = float(close.loc[t])
    end = pd.Timestamp(target)
    hist = close.loc[t - timedelta(days=59):end]
    actual = float(close.loc[end]) if end in close.index else None
    return {"as_of": str(t.date()), "target_date": str(target), "min_date": str(lo), "max_date": str(hi), "actual": actual,
            "close": now, "predicted": now * (1 + r), "return": r, "warning": warning,
            "history": [[str(d.date()), float(v)] for d, v in hist.items()]}


@app.get("/api/backtest")
def api_backtest(model: str = DEFAULT):
    cek(model)
    with lock:
        if model not in backtests:
            p = load_bundle(model, data).predict_price(data.test_idx)
            backtests[model] = {
                "metrics": {**metrics(data.y_test, p), "Arah benar (%)": float(
                    ((p > data.close_t[data.test_idx]) == (data.y_test > data.close_t[data.test_idx])).mean() * 100)},
                "series": [[str((d + timedelta(days=P.H)).date()), float(a), float(b)]
                           for d, a, b in zip(data.test_dates, data.y_test, p)]}
    return backtests[model]


LOG = ROOT / "catatan_prediksi.csv"
KOLOM = ["model", "as_of", "target", "close_asof", "predicted", "dicatat"]


def tujuh_hari(model, base, close):
    """Tujuh prediksi H+7 dengan titik awal bergeser, sampai data terakhir."""
    if model not in models:
        models[model] = P.muat(model)
    rows = []
    for i in range(P.H - 1, -1, -1):
        t = base.index[-1] - timedelta(days=i)
        if t not in base.index:
            continue
        now = float(close.loc[t])
        r = P.prediksi_return(models[model], data, base, t)
        rows.append({"model": model, "as_of": str(t.date()), "target": str((t + timedelta(days=P.H)).date()),
                     "close_asof": now, "predicted": now * (1 + r)})
    return rows


def baca_log():
    return pd.read_csv(LOG).to_dict("records") if LOG.exists() else []


def catat(base, close):
    """Hanya target yang belum tutup (>= hari ini UTC). Catatan pertama tidak ditimpa."""
    waktu = datetime.now(timezone.utc)
    lama = baca_log()
    ada = {(r["model"], r["target"]) for r in lama}
    baru = []
    for m in daftar():
        try:
            baru += [{**r, "dicatat": waktu.isoformat(timespec="seconds")} for r in tujuh_hari(m, base, close)
                     if r["target"] >= waktu.date().isoformat() and (m, r["target"]) not in ada]
        except Exception as e:
            print("Gagal mencatat", m, type(e).__name__, e)
    if baru:
        pd.DataFrame(lama + baru, columns=KOLOM).to_csv(LOG, index=False)


@app.get("/api/catatan")
def api_catatan(model: str = DEFAULT):
    cek(model)
    with lock:
        base, close, _ = data_terbaru(False)
        catat(base, close)
        tujuh = tujuh_hari(model, base, close)
        log = [r for r in baca_log() if r["model"] == model]
    for r in log:
        d = pd.Timestamp(r["target"])
        r["aktual"] = float(close.loc[d]) if d in close.index else None
        r["benar"] = None if r["aktual"] is None else bool(
            (r["predicted"] > r["close_asof"]) == (r["aktual"] > r["close_asof"]))
    nilai = [r["benar"] for r in log if r["benar"] is not None]
    log.sort(key=lambda r: r["target"], reverse=True)
    return {"tujuh": tujuh, "catatan": log[:60], "dinilai": len(nilai), "benar": sum(nilai)}


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")
