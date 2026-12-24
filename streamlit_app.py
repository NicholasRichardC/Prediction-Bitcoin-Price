"""Dashboard Streamlit prediksi BTC 7 hari. Letakkan di folder proyek (sejajar common.py dan prediksi.py).
Jalankan: python -m streamlit run streamlit_app.py
"""
import threading, time
from datetime import timedelta

import altair as alt
import pandas as pd
import streamlit as st
import os
import re

try:  # di Streamlit Cloud, API key FRED diambil dari menu Secrets
    os.environ.setdefault("FRED_API_KEY", st.secrets["FRED_API_KEY"])
except Exception:
    pass  # di laptop tanpa secrets.toml

import prediksi as P  # memakai pipeline penelitian apa adanya
from common import CLOSE, DATA_DIR, MODEL_DIR

DEFAULT = "gru_shap"
BIRU, ORANYE = "#7fb2ff", "#f7931a"

st.set_page_config(page_title="Prediksi Bitcoin 7 hari", page_icon="₿")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@500;700&family=Space+Mono&display=swap');
:root{--btc:#f7931a;--mute:#93a0b8}
.stApp{font-family:'Syne',sans-serif}
.num{font-family:'Space Mono',monospace}
.big{font-size:clamp(2.4rem,9vw,4rem);color:var(--btc);line-height:1.15}
.mute{color:var(--mute);font-size:.9rem}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def sumber():
    """Data penelitian, model, dan cache unduhan dipakai bersama semua sesi."""
    return {"data": P.Data(), "models": {}, "live": {"t": 0, "ttl": 3600, "value": None}, "lock": threading.Lock()}


S = sumber()
D = S["data"]


def data_terbaru(refresh):
    """Unduhan baru disimpan 1 jam. Bila gagal, pakai data penelitian dan beri peringatan."""
    live = S["live"]
    with S["lock"]:
        if not refresh and live["value"] and time.time() - live["t"] < live["ttl"]:
            return live["value"]
        try:
            base, close = P.gabung(D, P.unduh_data())
            live.update(t=time.time(), ttl=3600, value=(base, close, None))
        except Exception as e:
            print("Gagal mengunduh data:", type(e).__name__, e)
            raw = pd.read_csv(DATA_DIR / "btc_daily_dataset.csv", index_col=0, parse_dates=True)
            live.update(t=time.time(), ttl=300, value=(D.base, raw[CLOSE],
                        "Data terbaru gagal diunduh. Ini memakai data penelitian lama. "
                        f"Penyebab: {type(e).__name__}: " + re.sub(r"api_key=\w+", "api_key=***", str(e))[:200]))
        return live["value"]


def prediksi(model, base, close, t):
    with S["lock"]:
        if model not in S["models"]:
            S["models"][model] = P.muat(model)
        r = P.prediksi_return(S["models"][model], D, base, t)
    now = float(close.loc[t])
    return now, now * (1 + r)


def usd(v, html=False):
    return ("&#36;" if html else "$") + f"{v:,.0f}"  # "$" ganda dibaca Streamlit sebagai rumus


MODEL = [DEFAULT] if (MODEL_DIR / DEFAULT / "meta.json").exists() else []
if not MODEL:
    st.error(f"Model '{DEFAULT}' tidak ditemukan di folder models.")
    st.stop()

st.markdown("# Prediksi Bitcoin 7 hari")
k1, k3 = st.columns([3, 1.4], vertical_alignment="bottom")
refresh = k3.button("Perbarui data", width="stretch")
with st.spinner("Mengambil data dan menjalankan model…"):
    base, close, warning = data_terbaru(refresh)

# Hanya periode uji dan sesudahnya; paling jauh H hari setelah data terakhir
lo = (D.test_dates[0] + timedelta(days=P.H)).date()
hi = (base.index[-1] + timedelta(days=P.H)).date()
target = k1.date_input("Tanggal yang diprediksi", value=hi, min_value=lo, max_value=hi, format="YYYY-MM-DD")
model = DEFAULT
st.markdown("**Model: GRU + SHAP**")

t = pd.Timestamp(target - timedelta(days=P.H))
if t not in base.index:
    st.error(f"Tidak ada data untuk {t.date()}.")
    st.stop()
with st.spinner("Menjalankan model…"):
    now, pred = prediksi(model, base, close, t)
end = pd.Timestamp(target)
aktual = float(close.loc[end]) if end in close.index else None

arah = "naik" if pred >= now else "turun"
st.markdown(
    f'<div class="mute">Perkiraan harga penutupan {target}</div>'
    f'<div class="big num">{usd(pred, True)}</div>'
    f'<div class="num">{arah} {abs(pred / now - 1) * 100:.2f}% dari {usd(now, True)} ({t.date()})</div>',
    unsafe_allow_html=True)
if aktual is not None:
    st.markdown(f'<div class="num">Aktual {usd(aktual, True)}, selisih {abs(pred / aktual - 1) * 100:.2f}%</div>',
                unsafe_allow_html=True)
if warning:
    st.warning(warning)

# Grafik: harga aktual 60 hari terakhir dan garis putus-putus ke titik prediksi
hist = close.loc[t - timedelta(days=59):end]
sumbu = dict(x=alt.X("Tanggal:T", title=None), y=alt.Y("Harga:Q", title=None, scale=alt.Scale(zero=False)))
garis = alt.Chart(pd.DataFrame({"Tanggal": hist.index, "Harga": hist.values})).mark_line(color=BIRU).encode(**sumbu)
titik = pd.DataFrame({"Tanggal": [t, end], "Harga": [now, pred]})
putus = alt.Chart(titik).mark_line(color=ORANYE, strokeDash=[6, 5]).encode(**sumbu)
ujung = alt.Chart(titik.tail(1)).mark_point(color=ORANYE, filled=True, size=70).encode(**sumbu)
st.altair_chart(garis + putus + ujung, width="stretch")
st.markdown(f'<span style="color:{BIRU}">Harga aktual</span> &nbsp; <span style="color:{ORANYE}">Prediksi</span>',
            unsafe_allow_html=True)

# Tujuh prediksi H+7 dengan titik awal berurutan, berakhir di tanggal target
baris = []
for i in range(P.H - 1, -1, -1):
    ti = t - timedelta(days=i)
    if ti not in base.index or ti < D.test_dates[0]:  # hanya periode uji dan sesudahnya
        continue
    n, p = prediksi(model, base, close, ti)
    baris.append({"Target": str((ti + timedelta(days=P.H)).date()), "Dari data": str(ti.date()),
                  "Harga saat itu": usd(n), "Prediksi": usd(p), "Arah": "naik" if p > n else "turun"})
st.markdown(f"### 7 prediksi hingga {target}")
st.dataframe(pd.DataFrame(baris), hide_index=True, width="stretch")
st.caption("Proyek penelitian, bukan saran investasi.")
