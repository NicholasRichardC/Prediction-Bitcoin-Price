"""common.py - modul bersama untuk notebook 01-07 (Prediksi Bitcoin, data harian, horizon 7 hari).

VERSI TARGET SIMPLE RETURN: fitur stasioner (termasuk log return historis), target y_t = Close[t+7]/Close[t] - 1,
harga prediksi = Close_t * (1 + r_hat). Penanganan anomali (4 teknik) disimulasikan PER MODEL setelah hyperparameter tuning
(anomaly_simulation: 30% data train sebagai pembanding, MAE terkecil dipakai); batas Tukey, interpolasi, dan scaler dihitung
ulang pada setiap pelatihan hanya dari data sampai akhir train (anti-kebocoran).

Berisi konfigurasi, fitur stasioner + lag, penanganan anomali, normalisasi, windowing LSTM/GRU, Bayesian Optimization
(GP + LCB), pelatihan XGBoost/LSTM/GRU, SHAP, seleksi teknik anomali, dan metrik.
TensorFlow/XGBoost/SHAP di-import hanya saat dibutuhkan, sehingga notebook 01-02 (bagian awal) jalan tanpa paket itu.
Rujukan per notebook: lihat daftar_pustaka_per_notebook.md (komentar [Ref] di bawah memakai daftar pustaka btc_return_gpu_v4).
"""
import json, os, random, traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler

# ------------------------------------------------------------------ konfigurasi
FAST = os.environ.get("BTC_FAST", "0") == "1"      # BTC_FAST=1 -> uji cepat (anggaran kecil), BUKAN untuk hasil akhir
DATA_DIR, OUT_DIR, MODEL_DIR, PRED_DIR = Path("data"), Path("outputs"), Path("models"), Path("predictions")
for _d in (DATA_DIR, OUT_DIR, MODEL_DIR, PRED_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
DOWNLOAD_START = "2014-09-15"     # awal data Yahoo BTC-USD; dipakai sebagai warm-up EMA, baris awal tanpa MACD dibuang
START_DATE, END_DATE = "2015-01-01", "2025-12-31"
FREQ = "1d"                      # interval Yahoo: 1 baris = 1 hari
HORIZON_DAYS = 7                  # horizon prediksi = 7 hari ke depan
HORIZON_STEPS = HORIZON_DAYS      # data harian -> 7 baris ke depan (H)
H = HORIZON_STEPS
LAG = 7                           # lag tetap 7 hari (tanpa GA): lag 1..7 baris harian
# [Ref] Jendela/embedding lag: Bontempi dkk. (2013), hlm. 62-77; Foroni dkk. (2015), hlm. 57-82 (konseptual). Nilai 7 = pilihan peneliti [Tanpa rujukan];
#       v4 memilih subset lag dengan GA (Bouktif dkk., 2018; Surakhi dkk., 2021; Katoch dkk., 2021) -> TIDAK dipakai di seri 01-07.
LAGS = list(range(1, LAG + 1))
TRAIN_RATIO = 0.80                # [Ref] Split kronologis tanpa shuffle: Cerqueira dkk. (2020), hlm. 1997-2028; Arnott dkk. (2019), hlm. 64-74. Rasio 80:20 = pilihan peneliti.
VAL_FRACTION = 0.15 # [Ref] Holdout validasi kronologis untuk early stopping: Prechelt (1998), hlm. 55-69. Proporsi = pilihan peneliti.
#              # validasi kronologis = 15% BARIS TERAKHIR dari data training
CV_SPLITS = 3 if FAST else 4 # [Ref] Walk-forward expanding window: Cerqueira dkk. (2020); Bergmeir & Benitez (2012), hlm. 192-213; Hyndman & Athanasopoulos (2021), Bab 5.10.
#     # TimeSeriesSplit (expanding window) hanya di dalam data training
TOP_K = 5 # [Ref] Seleksi fitur berbasis SHAP: El Mokhtari dkk. (2019), hlm. 166-172; Kee & Ho (2025), hlm. 2116-2131. k = 5 = pilihan peneliti.
#                        # jumlah VARIABEL DASAR teratas menurut SHAP
BO_INIT, BO_ITER = (3, 2) if FAST else (8, 12)   # 20 trial total, sama untuk XGBoost/LSTM/GRU
BO_DELTA, BO_BETA_SCALE, BO_RESTARTS = 0.1, 0.2, 5
# [Ref] GP-UCB (di sini LCB karena minimisasi): x_t = argmin mu(x) - sqrt(beta_t) * sigma(x), beta_t = 2 ln(|D| t^2 pi^2 / (6 delta)) untuk ruang kandidat hingga D:
#       Srinivas dkk. (2012), hlm. 3250-3265 (Teorema 1). delta = 0,1 dan faktor skala beta 0,2 (1/5): setahu saya sesuai praktik eksperimen mereka karena batas teoretis terlalu konservatif; CEK bagian eksperimen makalah.
#       Tinjauan BO (desain awal space-filling, akuisisi dioptimalkan, noise): Shahriari dkk. (2016), hlm. 148-175. GP: Rasmussen & Williams (2006). 8 awal + 12 iterasi = pilihan peneliti.
# [Ref] Early stopping: Prechelt (1998), hlm. 55-69; Goodfellow dkk. (2016), Bab 7.8. Patience 30 (XGBoost) dan 10 (RNN) = pilihan peneliti.
XGB_MAX_ROUNDS, XGB_PATIENCE = (150, 30) if FAST else (1000, 30)
RNN_MAX_EPOCHS, RNN_PATIENCE = (10, 5) if FAST else (150, 10)

BASE_FEATURES = ["BTC_Open", "BTC_High", "BTC_Low", "BTC_Close", "BTC_Volume", "Gold", "Oil_WTI",
                 "Interest_Rate", "CPI", "SP500", "NASDAQ", "MACD"]       # 12 kolom DATASET MENTAH (notebook 01; juga kanal SimpleTM)
# Fitur dasar STASIONER (nama sama dengan v4): selisih-log harian untuk harga/volume/indeks, pct_change minyak,
# perubahan antar-rilis untuk suku bunga dan CPI, MACD relatif.
LOG_DIFF = ["BTC_Open", "BTC_High", "BTC_Low", "BTC_Close", "BTC_Volume", "Gold", "SP500", "NASDAQ"]
STAT_FEATURES = ["BTC_Open_r", "BTC_High_r", "BTC_Low_r", "BTC_Close_r", "BTC_Volume_r", "Gold_r", "Oil_WTI_r",
                 "Interest_Rate_d", "CPI_mom", "SP500_r", "NASDAQ_r", "MACD_pct"]
# Variabel yang diberi lag 1..7 hari. Interest_Rate_d & CPI_mom = fungsi tangga bulanan (konstan berminggu-minggu), tidak di-lag
# dan dikecualikan dari penanganan anomali (EXEMPT): lompatan bulanan adalah data resmi, bukan galat.
EXEMPT = ("Interest_Rate_d", "CPI_mom")
LAG_VARS = [c for c in STAT_FEATURES if c not in EXEMPT]
TARGET, CLOSE = "Target_SimpleRet_7d", "BTC_Close"       # TARGET = Close[t+7] / Close[t] - 1
TUKEY_K = 3.0                                              # batas 'far out' Tukey = Q1 - 3 IQR, Q3 + 3 IQR
ANOMALY_TECHNIQUES = ["Asli", "Clip Tukey", "Interpolasi linear", "Forward fill"]


def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
    except Exception:
        pass


# ------------------------------------------------------------------ fitur stasioner & data
def base_of(col: str) -> str:
    """'BTC_Close_r_lag3' -> 'BTC_Close_r'; 'MACD_pct' -> 'MACD_pct'."""
    return col.split("_lag")[0]


def simple_return(s: pd.Series) -> pd.Series:
    """r_t = (x_t - x_{t-1}) / |x_{t-1}|. Untuk harga positif = pct_change(); penyebut |.| hanya berpengaruh pada WTI (negatif 2020-04-20)."""
    prev = s.shift(1)
    return (s - prev) / prev.abs()


def release_changes(df: pd.DataFrame) -> pd.DataFrame:
    """Perubahan antar-rilis untuk data bulanan yang di-ffill ke kalender harian (hanya rilis yang sudah lewat -> tanpa look-ahead).
    CPI_mom = return bulanan CPI; Interest_Rate_d = selisih FEDFUNDS antar-rilis (poin persentase; bukan rasio karena suku bunga mendekati nol)."""
    out = pd.DataFrame(index=df.index)
    cpi = df["CPI"]
    rel = cpi[cpi.ne(cpi.shift())]
    out["CPI_mom"] = (rel / rel.shift(1) - 1).reindex(df.index).ffill()
    ir = df["Interest_Rate"]
    chg = ir.index[ir.ne(ir.shift())][1:]
    assert chg.is_month_start.all(), "Interest_Rate berubah di luar tanggal 1: aturan rilis notebook 01 berbeda"
    ms = ir[ir.index.is_month_start]
    out["Interest_Rate_d"] = ms.diff().reindex(df.index).ffill()
    return out


def stationary_features(raw: pd.DataFrame) -> pd.DataFrame:
    """12 fitur dasar stasioner pada hari t (hanya informasi sampai t).
    [Ref] Selisih-log = kode transformasi 5 FRED-MD, selisih untuk suku bunga: McCracken & Ng (2016), hlm. 574-589 (terinspirasi, bukan penerapan persis).
    [Ref] OHLC + volume: Wang dkk. (2021); Huang dkk. (2019), hlm. 140-155; Balcilar dkk. (2017), hlm. 74-81. MACD: Agudelo Aguirre dkk. (2020), hlm. 44-60.
    [Tanpa rujukan] simple_return untuk minyak (WTI pernah negatif) dan MACD_pct = MACD / Close = keputusan peneliti."""
    f = pd.DataFrame(index=raw.index)
    for c in LOG_DIFF:
        f[f"{c}_r"] = np.log(raw[c]).diff()
    f["Oil_WTI_r"] = simple_return(raw["Oil_WTI"])
    rc = release_changes(raw)
    f["Interest_Rate_d"], f["CPI_mom"] = rc["Interest_Rate_d"], rc["CPI_mom"]
    f["MACD_pct"] = raw["MACD"] / raw[CLOSE]            # EMA26 tidak disimpan di notebook 01, jadi dibagi Close hari yang sama
    return f[STAT_FEATURES].replace([np.inf, -np.inf], np.nan)


def add_lags(base: pd.DataFrame) -> pd.DataFrame:
    """Fitur akhir = fitur dasar (lag 0) + lag 1..7 untuk LAG_VARS. Urutan kolom: dasar, lalu per variabel x lag 1..7."""
    lagged = pd.DataFrame({f"{c}_lag{l}": base[c].shift(l) for c in LAG_VARS for l in LAGS}, index=base.index)
    return pd.concat([base, lagged], axis=1)


def build_dataset(raw: pd.DataFrame):
    """Return (base, model_df, price_ref).
    base      : fitur dasar stasioner (tanpa baris NaN), dipakai ulang untuk penanganan anomali per pelatihan.
    model_df  : fitur dasar + lag 1..7 + TARGET = Close[t+7]/Close[t] - 1  (belum ditangani anomalinya = 'Asli').
    price_ref : Close_t dan Close_t+7 (USD) untuk rekonstruksi dan evaluasi pada skala harga.
    Target simple return; harga direkonstruksi dengan Close_t * (1 + return_prediksi). Pohon tidak mengekstrapolasi target harga mutlak: Hastie dkk. (2009), Bab 9.2; Wang dkk. (2022)."""
    raw = raw.sort_index()
    assert not raw.index.duplicated().any(), "tanggal duplikat"
    assert not any("EMA" in c.upper() for c in raw.columns), "EMA tidak boleh menjadi fitur"
    base = stationary_features(raw).dropna()
    X = add_lags(base)
    close = raw[CLOSE].reindex(base.index)
    fut = raw[CLOSE].shift(-H).reindex(base.index)
    X[TARGET] = fut / close - 1
    model_df = X.dropna()
    price_ref = pd.DataFrame({"Close_t": close, f"Close_t+{H}": fut}).reindex(model_df.index)
    model_df.index.name = price_ref.index.name = base.index.name = "Date"
    return base, model_df, price_ref


# ------------------------------------------------------------------ penanganan anomali (Tukey)
def tukey_fences(A, k=TUKEY_K):
    """Batas Tukey per kolom. Kolom dengan IQR = 0 tidak dibatasi (tanpa rujukan; keputusan peneliti).
    [Ref] Tukey (1977), hlm. 44."""
    A = np.asarray(A, float)
    q1, q3 = np.nanpercentile(A, [25, 75], axis=0)
    iqr = q3 - q1
    lo = np.where(iqr > 0, q1 - k * iqr, -np.inf)
    hi = np.where(iqr > 0, q3 + k * iqr, np.inf)
    return lo, hi


def anomaly_fences(F, last, k=TUKEY_K, exempt=None):
    """Batas Tukey dari baris <= last (akhir train); kolom `exempt` (fungsi tangga makro bulanan) tidak pernah dianggap anomali."""
    lo, hi = tukey_fences(F[: last + 1], k)
    lo, hi = np.array(lo, float), np.array(hi, float)
    if exempt is not None and len(exempt):
        lo[list(exempt)], hi[list(exempt)] = -np.inf, np.inf
    return lo, hi


def apply_fences(F, technique, lo, hi, interp_until=None):
    """Terapkan teknik dengan batas (lo, hi) yang sudah tetap.
    Asli: tanpa penggantian | Clip Tukey: winsorize ke batas (kausal) | Forward fill: anomali diganti nilai valid sebelumnya (kausal) |
    Interpolasi linear: interpolasi antar-tetangga HANYA di segmen train (baris <= interp_until = akhir train); di segmen test dipakai forward fill
    karena interpolasi butuh titik masa depan (look-ahead).
    [Ref] Clip/'ganti, bukan hapus': Hyndman (2021, tsclean). Forward fill kausal & look-ahead pada interpolasi: Blanchet dkk. (2021)."""
    if technique == "Asli":
        return F
    if technique == "Clip Tukey":
        return np.clip(F, lo, hi)
    M = pd.DataFrame(np.where((F < lo) | (F > hi), np.nan, F))
    if technique == "Forward fill":
        return M.ffill().bfill().to_numpy()
    if technique == "Interpolasi linear":
        if interp_until is None:
            return M.ffill().bfill().to_numpy()
        seg = interp_until + 1                       # head = baris 0..interp_until (akhir train); baris test TIDAK ikut diinterpolasi
        head = M.iloc[:seg].interpolate("linear", limit_area="inside")
        return pd.concat([head, M.iloc[seg:]]).ffill().bfill().to_numpy()
    raise ValueError(f"teknik anomali tidak dikenal: {technique}")


def clean_target(y, n_known, technique, k=TUKEY_K):
    """Penanganan anomali pada TARGET latih (simple return 7 hari). Batas Tukey HANYA dari y[:n_known] (label yang sudah diketahui pada
    akhir training); sampel test tidak dipakai. Evaluasi tetap pada harga asli: ini hanya mengubah label latih."""
    y = np.asarray(y, float).copy()
    if technique == "Asli":
        return y
    ytr = y[:n_known]
    lo, hi = tukey_fences(ytr.reshape(-1, 1), k)
    lo, hi = float(lo[0]), float(hi[0])
    if technique == "Clip Tukey":
        return np.clip(y, lo, hi)
    s = pd.Series(ytr)
    s[(s < lo) | (s > hi)] = np.nan
    s = s.ffill().bfill() if technique == "Forward fill" else s.interpolate("linear", limit_area="inside").ffill().bfill()
    y[:n_known] = s.to_numpy()
    return y


class Data:
    """Memuat hasil notebook 02. Semua indeks adalah posisi baris pada model_dataset (urut waktu).
    Label baris i = Close[i+7]/Close[i] - 1; label baru diketahui setelah 7 hari (dipakai untuk purging).
    `df` = fitur BELUM dibersihkan ('Asli'); pembersihan anomali dilakukan per pelatihan lewat `cleaned()` dengan batas dari data train."""

    def __init__(self):
        self.df = pd.read_csv(DATA_DIR / "model_dataset.csv", index_col=0, parse_dates=True)
        self.base = pd.read_csv(DATA_DIR / "base_features.csv", index_col=0, parse_dates=True)
        self.price = pd.read_csv(DATA_DIR / "price_reference.csv", index_col=0, parse_dates=True)
        self.meta = json.load(open(DATA_DIR / "split_meta.json"))
        self.n_train = int(self.meta["n_train"])
        self.all_cols = list(self.meta["feature_cols"])
        self.anomaly = self.meta.get("anomaly", "Asli")          # default 'Asli' (notebook 02); tiap notebook model menimpanya setelah simulasi anomali
        assert list(self.df.columns) == self.all_cols + [TARGET]
        assert self.df.index.equals(self.price.index)
        self.y = self.df[TARGET].values.astype(float)            # simple return 7 hari (target model)
        self.close_t = self.price["Close_t"].values.astype(float)
        self.y_price = self.price[f"Close_t+{H}"].values.astype(float)   # Close[t+7] (USD): acuan evaluasi
        assert np.allclose(self.close_t * (1 + self.y), self.y_price), "rekonstruksi harga tidak cocok"
        self.test_idx = np.arange(self.n_train, len(self.df))
        self.y_test = self.y_price[self.test_idx]                # evaluasi pada HARGA (USD), sama untuk semua model
        self.y_ret_test = self.y[self.test_idx]
        self.test_dates = self.df.index[self.test_idx]
        self.pos = self.base.index.get_indexer(self.df.index)    # posisi tiap baris model pada matriks fitur dasar
        assert (self.pos >= 0).all() and np.allclose(self.df[STAT_FEATURES].values, self.base[STAT_FEATURES].values[self.pos])
        self.exempt_idx = [STAT_FEATURES.index(c) for c in EXEMPT]
        raw = pd.read_csv(DATA_DIR / "btc_daily_dataset.csv", index_col=0, parse_dates=True)
        self.close_tm7 = raw[CLOSE].shift(7).reindex(self.df.index).values.astype(float)    # Close 7 hari lalu (untuk baseline Persistence)
        self._cache = {}

    def summary(self):
        d = self.df.index
        print(f"baris={len(d)} | fitur={len(self.all_cols)} | train={self.n_train} ({d[0].date()} s/d {d[self.n_train-1].date()}) "
              f"| test={len(self.test_idx)} ({d[self.n_train].date()} s/d {d[-1].date()}) | teknik anomali terpilih: {self.anomaly}")

    def cleaned_base(self, fit_end=None, technique=None) -> pd.DataFrame:
        """Fitur dasar stasioner (SEMUA baris harian) setelah penanganan anomali. Batas Tukey dari baris dasar <= akhir train (fit_end-1)."""
        fit_end = self.n_train if fit_end is None else int(fit_end)
        technique = self.anomaly if technique is None else technique
        key = ("base", fit_end, technique)
        if key not in self._cache:
            F = self.base[STAT_FEATURES].values.astype(float)
            last = int(self.pos[fit_end - 1])
            lo, hi = anomaly_fences(F, last, TUKEY_K, self.exempt_idx)
            Fc = apply_fences(F, technique, lo, hi, interp_until=last)
            self._cache[key] = pd.DataFrame(Fc, index=self.base.index, columns=STAT_FEATURES)
        return self._cache[key]

    def cleaned(self, fit_end=None, technique=None) -> pd.DataFrame:
        """Matriks fitur (baris model x all_cols) setelah penanganan anomali: fitur dasar dibersihkan DULU (batas dari data sampai fit_end-1),
        baru kolom lag dibentuk dari fitur yang sudah bersih (seperti v4: semua kolom dibersihkan, lalu dipilih)."""
        fit_end = self.n_train if fit_end is None else int(fit_end)
        technique = self.anomaly if technique is None else technique
        key = (fit_end, technique)
        if key not in self._cache:
            if len(self._cache) > 60:
                self._cache.clear()
            full = add_lags(self.cleaned_base(fit_end, technique))
            self._cache[key] = full.loc[self.df.index, self.all_cols]
        return self._cache[key]

    def anomaly_counts(self, fit_end=None) -> pd.DataFrame:
        """Jumlah titik di luar batas Tukey (batas dari train) per fitur dasar, pada segmen train dan test."""
        fit_end = self.n_train if fit_end is None else int(fit_end)
        F = self.base[STAT_FEATURES].values.astype(float)
        last = int(self.pos[fit_end - 1])
        lo, hi = anomaly_fences(F, last, TUKEY_K, self.exempt_idx)
        out = (F < lo) | (F > hi)
        tr, te = out[: last + 1], out[last + 1:]
        return pd.DataFrame({"anomali train": tr.sum(0), "% train": tr.mean(0) * 100, "anomali test": te.sum(0), "% test": te.mean(0) * 100},
                            index=STAT_FEATURES)

    def check_scalers(self):
        """Konsistensi dengan notebook 02: scaler X = min/max fitur BERSIH baris training; scaler y = min/max label train yang sudah diketahui."""
        sx = joblib.load(DATA_DIR / "scaler_X.joblib")
        assert np.allclose(sx.data_min_, self.cleaned().iloc[: self.n_train].min().values), "scaler_X tidak cocok dengan data train bersih"
        sy = joblib.load(DATA_DIR / "scaler_y.joblib")
        yc = clean_target(self.y, self.n_train - H, self.anomaly)[: self.n_train - H]
        assert np.isclose(sy.data_min_[0], yc.min()) and np.isclose(sy.data_max_[0], yc.max()), "scaler_y tidak cocok"
        return sx, sy


# ------------------------------------------------------------------ metrik
def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = y - p
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "MAPE (%)": float(np.mean(np.abs(e / y)) * 100),
            "R2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))}


def save_predictions(name, data: Data, pred) -> pd.DataFrame:
    out = pd.DataFrame({"y_true": data.y_test, "y_pred": np.asarray(pred, float),
                        "Close_t": data.close_t[data.test_idx]}, index=data.test_dates)
    out.index.name = "Date"
    out.to_csv(PRED_DIR / f"{name}.csv")
    return out


# ------------------------------------------------------------------ urutan LSTM/GRU = lag 7..0 (TANPA jendela geser antar-baris)
def seq_index(cols):
    """Indeks untuk membentuk input RNN dari kolom lag yang SUDAH ada: untuk tiap variabel dasar, langkah waktu = lag 7, 6, ..., 1, 0 (lama -> baru).
    X_rnn = Xs[:, ix] berbentuk (sampel, LAG+1 = 8 langkah, jumlah variabel dasar). Interest_Rate_d dan CPI_mom (tidak di-lag) diulang di tiap langkah.
    Tidak ada hyperparameter seq_len dan tidak ada jendela baris: satu sampel = satu baris fitur. Pendekatan v4: jendela = matriks lag.
    [Ref] Lag sebagai embedding/urutan: Bontempi dkk. (2013), hlm. 62-77."""
    cols = list(cols)
    pos = {c: i for i, c in enumerate(cols)}
    bases = list(dict.fromkeys(base_of(c) for c in cols))
    ix = np.zeros((LAG + 1, len(bases)), dtype=int)
    for j, b in enumerate(bases):
        if b in EXEMPT:
            ix[:, j] = pos[b]
        else:
            names = [f"{b}_lag{l}" for l in range(LAG, 0, -1)] + [b]
            miss = [n for n in names if n not in pos]
            assert not miss, f"kolom lag tidak lengkap untuk {b}: {miss}"
            ix[:, j] = [pos[n] for n in names]
    return ix, bases


# ------------------------------------------------------------------ Bayesian Optimization (GP-RBF ARD + LCB dengan beta_t Srinivas)
class BayesianOptimizer:
    """Minimisasi objektif black-box (nMAE walk-forward). Mengikuti rujukan:
    - Surrogate: Gaussian Process, kernel RBF dengan length-scale per dimensi (ARD) x varians sinyal + WhiteKernel (derau pelatihan), y dinormalisasi,
      hyperparameter kernel dari marginal likelihood dengan beberapa restart. [Ref] Rasmussen & Williams (2006) Bab 2 dan 5; ARD/derau pada BO: Snoek dkk. (2012)
      (mereka memakai Matern 5/2; RBF di sini mengikuti v4).
    - Akuisisi: LCB_t(x) = mu(x) - sqrt(beta_t) * sigma(x), beta_t = BO_BETA_SCALE * 2 ln(|D| t^2 pi^2 / (6 delta)), D = kandidat unik pada iterasi itu. [Ref] Srinivas dkk. (2012).
    - Desain awal Latin Hypercube (space-filling), akuisisi dimaksimalkan atas kolam kandidat acak + perturbasi lokal di sekitar titik terbaik,
      parameter diskret (int/pilihan) di-decode dan di-encode ulang sehingga GP hanya melihat titik yang benar-benar dievaluasi, konfigurasi duplikat tidak dievaluasi ulang.
      [Ref] Shahriari dkk. (2016). Perturbasi lokal (sigma 0,1) dan ukuran kolam = pilihan peneliti [Tanpa rujukan]."""

    def __init__(self, space, objective, n_init, n_iter, beta_scale=BO_BETA_SCALE, seed=42, n_candidates=2000, label="", delta=BO_DELTA):
        self.space, self.objective = space, objective
        self.n_init, self.n_iter, self.beta_scale, self.delta = n_init, n_iter, beta_scale, delta
        self.seed, self.n_candidates, self.label = seed, n_candidates, label
        self.U, self.Y, self.P, self.phase, self.n_fail = [], [], [], [], 0
        self.betas = []

    # --- pengkodean: u in [0,1]^d <-> parameter (diskret dibulatkan) ---
    def _decode(self, u):
        params = {}
        for ui, (name, kind, b) in zip(np.clip(u, 0, 1), self.space):
            if kind == "float":
                v = float(b[0] + ui * (b[1] - b[0]))
            elif kind == "log":
                v = float(np.exp(np.log(b[0]) + ui * (np.log(b[1]) - np.log(b[0]))))
            elif kind == "int":
                v = int(round(b[0] + ui * (b[1] - b[0])))
            elif kind == "choice":                     # pilihan numerik terurut (mis. batch_size) -> posisi ordinal
                v = b[int(round(ui * (len(b) - 1)))]
            else:
                raise ValueError(kind)
            params[name] = v
        return params

    def _encode(self, params):
        u = []
        for name, kind, b in self.space:
            v = params[name]
            if kind == "float":
                u.append((v - b[0]) / (b[1] - b[0]))
            elif kind == "log":
                u.append((np.log(v) - np.log(b[0])) / (np.log(b[1]) - np.log(b[0])))
            elif kind == "int":
                u.append((v - b[0]) / (b[1] - b[0]) if b[1] > b[0] else 0.0)
            else:
                u.append(b.index(v) / (len(b) - 1))
        return np.array(u, float)

    @staticmethod
    def _key(params):
        return tuple((k, round(v, 10) if isinstance(v, float) else v) for k, v in params.items())

    def _evaluate(self, u, phase):
        params = self._decode(u)
        u_eff = self._encode(params)                    # titik efektif setelah pembulatan diskret
        try:
            score = float(self.objective(params))
        except Exception as e:
            self.n_fail += 1
            print(f"    ! trial gagal: {type(e).__name__}: {e}\n      params: {params}")
            if self.n_fail == 1:
                traceback.print_exc()
            score = np.nan
        if not np.isfinite(score):
            finite = [y for y in self.Y if np.isfinite(y)]
            score = (max(finite) * 2) if finite else 1e9
        self.U.append(u_eff); self.Y.append(score); self.P.append(params); self.phase.append(phase)
        print(f"    [{self.label}] trial {len(self.Y):02d} ({phase})  CV-nMAE={score:,.4f}")

    def _fit_gp(self, U, Y):
        d = U.shape[1]
        kernel = (ConstantKernel(1.0, (1e-2, 1e2)) * RBF(np.full(d, 0.5), (5e-2, 2e1)) + WhiteKernel(1e-2, (1e-6, 1e0)))
        import warnings
        from sklearn.exceptions import ConvergenceWarning
        with warnings.catch_warnings():                   # batas length-scale/derau tercapai pada objektif yang berderau: bukan galat
            warnings.simplefilter("ignore", ConvergenceWarning)
            return GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=BO_RESTARTS,
                                            random_state=self.seed).fit(U, Y)

    def _candidates(self, rng, d):
        pool = [rng.random((self.n_candidates, d))]
        top = np.argsort(self.Y)[:3]
        for k in top:                                    # perturbasi lokal di sekitar 3 titik terbaik
            pool.append(np.clip(self.U[k] + rng.normal(0, 0.1, (self.n_candidates // 6, d)), 0, 1))
        C = np.vstack(pool)
        seen = {self._key(p) for p in self.P}
        uniq, keep = set(), []
        for i, u in enumerate(C):
            k = self._key(self._decode(u))
            if k in seen or k in uniq:
                continue
            uniq.add(k); keep.append(i)
        return C[keep]

    def run(self):
        from scipy.stats import qmc
        rng = np.random.default_rng(self.seed)
        d = len(self.space)
        init = qmc.LatinHypercube(d=d, seed=self.seed).random(self.n_init)
        done = set()
        for u in init:                                   # desain awal; konfigurasi duplikat (akibat pembulatan) digeser acak
            for _ in range(20):
                k = self._key(self._decode(u))
                if k not in done:
                    break
                u = rng.random(d)
            done.add(self._key(self._decode(u))); self._evaluate(u, "awal")
        if self.n_fail >= self.n_init:
            raise RuntimeError(f"[{self.label}] semua trial awal gagal; periksa traceback di atas.")
        for t in range(1, self.n_iter + 1):
            gp = self._fit_gp(np.array(self.U), np.array(self.Y))
            C = self._candidates(rng, d)
            Ce = np.array([self._encode(self._decode(u)) for u in C])
            mu, sd = gp.predict(Ce, return_std=True)
            beta = self.beta_scale * 2 * np.log(len(C) * t ** 2 * np.pi ** 2 / (6 * self.delta))
            self.betas.append(float(beta))
            self._evaluate(C[int(np.argmin(mu - np.sqrt(beta) * sd))], "BO")
        k = int(np.argmin(self.Y))
        hist = pd.DataFrame(self.P).assign(cv_nmae=self.Y, fase=self.phase)
        return self.P[k], self.Y[k], hist


# ruang pencarian (n_estimators / epoch ditentukan early stopping pada validasi kronologis, bukan di-tuning langsung)
# [Ref] Rentang pencarian = pilihan peneliti; skala log untuk learning_rate/reg_lambda = praktik umum (Greff dkk. (2017) juga mencari learning rate pada skala log).
SPACES = {
    "xgb": [("learning_rate", "log", (0.01, 0.3)), ("max_depth", "int", (2, 8)), ("subsample", "float", (0.5, 1.0)),
            ("colsample_bytree", "float", (0.3, 1.0)), ("min_child_weight", "float", (1.0, 20.0)),
            ("reg_lambda", "log", (0.1, 100.0))],
    "lstm": [("units", "int", (16, 128)), ("learning_rate", "log", (1e-4, 1e-2)),
             ("batch_size", "choice", [16, 32, 64]), ("num_layers", "int", (1, 2)), ("dropout", "float", (0.0, 0.4))],
}
SPACES["gru"] = SPACES["lstm"]          # tuning identik untuk LSTM dan GRU
RNN_KINDS = ("lstm", "gru")
# ------------------------------------------------------------------ model
def _fit_xgb(params, Xf, yf, Xv, yv, seed):
    # [Ref] Gradient tree boosting, loss kuadrat: Chen & Guestrin (2016), hlm. 785-794; hyperparameter: Bab 2.1 (L2) dan 2.3 (shrinkage, colsample).
    import xgboost as xgb
    m = xgb.XGBRegressor(objective="reg:squarederror", tree_method="hist", n_jobs=-1, random_state=seed,
                         eval_metric="rmse", n_estimators=XGB_MAX_ROUNDS, early_stopping_rounds=XGB_PATIENCE, **params)
    m.fit(Xf, yf, eval_set=[(Xf, yf), (Xv, yv)], verbose=False)
    res = m.evals_result()
    return m, {"best_iteration": int(m.best_iteration), "n_estimators_used": int(m.best_iteration) + 1,
               "history": {"train_loss": res["validation_0"]["rmse"], "val_loss": res["validation_1"]["rmse"]}}


def _fit_rnn(kind, params, Xf, yf, Xv, yv, seed):
    # [Ref] LSTM: Hochreiter & Schmidhuber (1997), hlm. 1735-1780; GRU: Cho dkk. (2014), hlm. 1724-1734; Dropout: Srivastava dkk. (2014), hlm. 1929-1958;
    #       Adam: Kingma & Ba (2015); gradient clipping (clipnorm=1.0): Pascanu dkk. (2013), hlm. 1310-1318 (nilai 1.0 = pilihan peneliti).
    #       TensorFlow: Abadi dkk. (2016), hlm. 265-283; scikit-learn (GP, MinMaxScaler, TimeSeriesSplit): Pedregosa dkk. (2011), hlm. 2825-2830.
    import tensorflow as tf
    tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(seed)
    Layer = tf.keras.layers.LSTM if kind == "lstm" else tf.keras.layers.GRU
    m = tf.keras.Sequential([tf.keras.layers.Input(shape=Xf.shape[1:])])
    for l in range(int(params["num_layers"])):
        m.add(Layer(int(params["units"]), return_sequences=l < int(params["num_layers"]) - 1))
        m.add(tf.keras.layers.Dropout(float(params["dropout"])))
    m.add(tf.keras.layers.Dense(1))
    m.compile(optimizer=tf.keras.optimizers.Adam(float(params["learning_rate"]), clipnorm=1.0), loss="mse")   # clipnorm=1.0 seperti v4
    es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=RNN_PATIENCE, restore_best_weights=True)
    h = m.fit(Xf, yf, validation_data=(Xv, yv), epochs=RNN_MAX_EPOCHS, batch_size=int(params["batch_size"]),
              callbacks=[es], verbose=0, shuffle=True)
    return m, {"best_epoch": int(np.argmin(h.history["val_loss"])) + 1, "epochs_run": len(h.history["loss"]),
               "history": {"train_loss": h.history["loss"], "val_loss": h.history["val_loss"]}}


class Fit:
    """Hasil pelatihan: model + scaler (fit pada data training saja) + kolom fitur + sequence length + teknik anomali.
    Keluaran model = simple return 7 hari; predict_price() mengembalikannya ke harga: Close_t * (1 + r_hat)."""

    def __init__(self, kind, params, model, cols, L, sx, sy, Xs, fit_i, val_i, info, base_close, anomaly, fit_end, seq_ix=None):
        self.kind, self.params, self.model, self.cols, self.L = kind, params, model, list(cols), L     # L = langkah urutan RNN (lag 7..0 = 8); 1 untuk XGBoost
        self.seq_ix = seq_ix
        self.sx, self.sy, self.Xs, self.fit_i, self.val_i, self.info = sx, sy, Xs, fit_i, val_i, info
        self.base_close, self.anomaly, self.fit_end = base_close, anomaly, fit_end

    def predict_scaled(self, idx):
        idx = np.asarray(idx)
        if self.kind == "xgb":
            return np.asarray(self.model.predict(self.Xs[idx])).ravel()
        return np.asarray(self.model.predict(self.Xs[idx][:, self.seq_ix], verbose=0)).ravel()      # (n, 8 langkah lag, n_variabel)

    def predict_return(self, idx):
        return self.sy.inverse_transform(self.predict_scaled(idx).reshape(-1, 1)).ravel()

    def predict_price(self, idx):
        idx = np.asarray(idx)
        return self.base_close[idx] * (1 + self.predict_return(idx))       # harga = Close_t * (1 + simple_return_prediksi)


def fit_predict(kind, params, data: Data, cols, fit_end, seed=SEED, anomaly=None) -> Fit:
    """Latih dengan informasi yang tersedia pada saat `fit_end`: fitur baris [0, fit_end) diketahui, tetapi label baris i
    (simple return ke Close[i+H]) baru diketahui jika i + H < fit_end. Maka hanya baris i < fit_end - H yang dipakai sebagai sampel
    (PURGING horizon 7 hari: label tidak menjangkau periode setelah fit_end).
    Urutan (anti-kebocoran): batas Tukey (fitur DAN target) dari data sampai fit_end -> penggantian anomali -> MinMaxScaler di-fit hanya
    pada data itu. Validasi early stopping = VAL_FRACTION baris terakhir yang berlabel, dipisah celah H baris dari baris fit. Data test tidak dipakai.
    anomaly=None -> teknik terpilih notebook 02 (data.anomaly).
    [Ref] Purging/embargo: Lopez de Prado (2018), Bab 7. Early stopping: Prechelt (1998). Min-max fit di train: Izonin dkk. (2022); Hewamalage dkk. (2023), hlm. 788-832."""
    tech = data.anomaly if anomaly is None else anomaly
    cols = list(cols)
    Xr = data.cleaned(fit_end, tech)[cols].values.astype(float)
    sx = MinMaxScaler().fit(Xr[:fit_end])
    yc = clean_target(data.y, fit_end - H, tech)
    sy = MinMaxScaler().fit(yc[:fit_end - H].reshape(-1, 1))
    Xs, ys = sx.transform(Xr), sy.transform(yc.reshape(-1, 1)).ravel()
    seq_ix = seq_index(cols)[0] if kind in RNN_KINDS else None
    L = LAG + 1 if kind in RNN_KINDS else 1
    idx = np.arange(0, fit_end - H)                   # satu sampel = satu baris fitur (lag sudah ada di kolom); tanpa jendela antar-baris
    n_val = max(int(len(idx) * VAL_FRACTION), 8)
    val_i, fit_i = idx[-n_val:], idx[:-(n_val + H)]
    if kind == "xgb":
        model, info = _fit_xgb(params, Xs[fit_i], ys[fit_i], Xs[val_i], ys[val_i], seed)
    else:
        model, info = _fit_rnn(kind, params, Xs[fit_i][:, seq_ix], ys[fit_i], Xs[val_i][:, seq_ix], ys[val_i], seed)
    return Fit(kind, params, model, cols, L, sx, sy, Xs, fit_i, val_i, info, data.close_t, tech, int(fit_end), seq_ix)


def cv_score(kind, params, data: Data, cols, anomaly=None) -> float:
    """Fitness BO: rata-rata nMAE di lipatan TimeSeriesSplit (expanding window, gap = H baris) pada DATA TRAINING saja.
    Lipatan: latih pada baris sebelum va[0] (label dipurge H baris), uji pada va. Scaler dan batas anomali di-fit ulang per lipatan.
    nMAE = MAE model / MAE prediksi 'Close tidak berubah' (Zero-Return) pada lipatan yang sama, dihitung pada HARGA (hanya normalisasi skala).
    [Ref] Walk-forward: Cerqueira dkk. (2020), hlm. 1997-2028; Bergmeir & Benitez (2012), hlm. 192-213; Hyndman & Athanasopoulos (2021), Bab 5.10."""
    last = data.n_train - H                       # hanya baris berlabel yang sudah diketahui pada akhir training
    scores = []
    for tr, va in TimeSeriesSplit(n_splits=CV_SPLITS, gap=H).split(np.arange(last)):
        f = fit_predict(kind, params, data, cols, va[0], anomaly=anomaly)
        p = f.predict_price(va)
        scores.append(np.mean(np.abs(data.y_price[va] - p)) / np.mean(np.abs(data.y_price[va] - data.close_t[va])))
    return float(np.mean(scores))


def tune(kind, data: Data, cols):
    """BO 20 trial (8 awal Latin Hypercube + 12 iterasi LCB). Tuning memakai teknik anomali data.anomaly (default 'Asli'); teknik dipilih SETELAH tuning."""
    bo = BayesianOptimizer(SPACES[kind], lambda p: cv_score(kind, p, data, cols), BO_INIT, BO_ITER,
                           BO_BETA_SCALE, SEED, label=kind.upper())
    return bo.run()


# ------------------------------------------------------------------ SHAP (hanya data TRAINING)
def shap_importance(fit: Fit, data: Data, max_explain=200, n_background=50):
    """Return (|SHAP| per kolom fitur, |SHAP| per VARIABEL DASAR = jumlah atas seluruh lag-nya). Hanya baris training.
    RNN: input (n, 8 langkah lag, n_variabel); nilai SHAP tiap (langkah, variabel) dipetakan kembali ke kolom lag-nya. Variabel tanpa lag
    (Interest_Rate_d, CPI_mom; diulang di 8 langkah) = |jumlah SHAP atas 8 langkah| per sampel.
    [Ref] TreeExplainer: Lundberg dkk. (2020), hlm. 56-67; GradientExplainer (expected gradients): Erion dkk. (2021), hlm. 620-631; Lundberg & Lee (2017).
    Agregasi |SHAP| lintas lag = pilihan peneliti [Tanpa rujukan]."""
    import shap
    idx = np.arange(0, data.n_train - H)             # hanya baris training berlabel
    if fit.kind == "xgb":
        sv = np.asarray(shap.TreeExplainer(fit.model).shap_values(fit.Xs[idx]), dtype=float)
        per_col = np.abs(sv).mean(axis=0)
    else:
        W = fit.Xs[idx][:, fit.seq_ix]                 # (n, 8, n_variabel)
        T, nb = W.shape[1], W.shape[2]
        rng = np.random.default_rng(SEED)
        bg = W[rng.choice(len(W), size=min(n_background, len(W)), replace=False)]
        ex = W[-max_explain:]
        try:
            sv = shap.GradientExplainer(fit.model, bg).shap_values(ex)
            sv = np.asarray(sv[0] if isinstance(sv, list) else sv, dtype=float).reshape(len(ex), T, nb)
        except Exception as e:
            print(f"  [SHAP] GradientExplainer gagal ({type(e).__name__}); fallback KernelExplainer (lebih lambat)")
            f = lambda z: fit.model.predict(z.reshape(-1, T, nb), verbose=0).ravel()
            bg2, ex2 = bg[:30], ex[-60:]
            sv = np.asarray(shap.KernelExplainer(f, bg2.reshape(len(bg2), -1)).shap_values(
                ex2.reshape(len(ex2), -1), nsamples=150, silent=True), dtype=float).reshape(len(ex2), T, nb)
        ix, bases = seq_index(fit.cols)
        per_col = np.zeros(len(fit.cols))
        for j, b_ in enumerate(bases):
            if b_ in EXEMPT:
                per_col[ix[0, j]] = np.abs(sv[:, :, j].sum(axis=1)).mean()
            else:
                for t in range(T):
                    per_col[ix[t, j]] = np.abs(sv[:, t, j]).mean()
    s = pd.Series(per_col, index=fit.cols).sort_values(ascending=False)
    by_var = s.groupby([base_of(c) for c in s.index]).sum().sort_values(ascending=False)
    return s, by_var


def select_columns(by_var: pd.Series, all_cols, k=TOP_K):
    top = list(by_var.index[:k])
    return top, [c for c in all_cols if base_of(c) in top]


# ------------------------------------------------------------------ simulasi teknik anomali (per model, SETELAH tuning)
SIM_FRAC = 0.30


def anomaly_simulation(kind, params, data: Data, cols, frac=SIM_FRAC, techniques=ANOMALY_TECHNIQUES, seed=SEED):
    """Simulasi perbandingan teknik anomali untuk SATU model, dijalankan SETELAH hyperparameter tuning (params = hasil BO).
    Data pembanding = `frac` (30%) terakhir dari baris TRAIN berlabel; sisanya (70%) untuk melatih. Untuk tiap teknik: latih dengan
    params yang sama pada 70% awal (batas Tukey, interpolasi, scaler dari data itu saja; gap H baris), prediksi 30% sisanya, hitung
    MAE pada HARGA. Teknik dengan MAE terkecil dipakai untuk pelatihan lanjutan (pelatihan akhir, SHAP, retrain). Data test tidak disentuh.
    [Ref] Pemilihan lewat data TRAIN, bukan test: Arnott dkk. (2019), hlm. 64-74; Cawley & Talbot (2010), hlm. 2079-2107; Hewamalage dkk. (2023), hlm. 788-832.
    Return: (tabel per teknik, teknik terpilih, info split)."""
    n_known = data.n_train - H
    fit_end = int(round(n_known * (1 - frac)))
    va = np.arange(fit_end, n_known)
    assert fit_end > 50 and len(va) > 20
    rows = []
    for tech in techniques:
        f = fit_predict(kind, params, data, cols, fit_end, seed=seed, anomaly=tech)
        e = data.y_price[va] - f.predict_price(va)
        rows.append({"teknik": tech, "MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
                     "R2": float(1 - np.sum(e ** 2) / np.sum((data.y_price[va] - data.y_price[va].mean()) ** 2))})
    tab = pd.DataFrame(rows).set_index("teknik")
    if "Asli" in tab.index:
        tab["MAE relatif thd Asli"] = tab["MAE"] / tab.loc["Asli", "MAE"]
    tab["Rank MAE"] = tab["MAE"].rank(method="min").astype(int)
    best = str(tab["MAE"].idxmin())
    info = {"frac_simulasi": frac, "baris_latih_simulasi": int(fit_end), "baris_pembanding": int(len(va)),
            "pembanding_dari": str(data.df.index[va[0]].date()), "pembanding_sampai": str(data.df.index[va[-1]].date())}
    return tab, best, info


# ------------------------------------------------------------------ simpan / muat
def save_bundle(fit: Fit, name, data: Data):
    d = MODEL_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    if fit.kind == "xgb":
        fit.model.save_model(str(d / "model.json"))
    else:
        fit.model.save(str(d / "model.keras"))
    joblib.dump({"sx": fit.sx, "sy": fit.sy}, d / "scalers.joblib")
    info = {k: v for k, v in fit.info.items() if k != "history"}
    json.dump({"kind": fit.kind, "params": fit.params, "cols": fit.cols, "seq_len": fit.L, "anomaly": fit.anomaly,
               "fit_end": fit.fit_end, "n_train": data.n_train, "target": TARGET, "price_formula": "Close_t * (1 + r_hat)",
               "info": info}, open(d / "meta.json", "w"), indent=2, default=str)
    return d


def load_bundle(name, data: Data) -> Fit:
    d = MODEL_DIR / name
    meta = json.load(open(d / "meta.json"))
    sc = joblib.load(d / "scalers.joblib")
    if meta["kind"] == "xgb":
        import xgboost as xgb
        model = xgb.XGBRegressor(); model.load_model(str(d / "model.json"))
    else:
        import tensorflow as tf
        model = tf.keras.models.load_model(d / "model.keras")
    # preprocessing yang sama dengan saat training: bersihkan anomali (batas dari train), lalu scaler tersimpan
    Xs = sc["sx"].transform(data.cleaned(meta["fit_end"], meta["anomaly"])[meta["cols"]].values.astype(float))
    seq_ix = seq_index(meta["cols"])[0] if meta["kind"] in RNN_KINDS else None
    return Fit(meta["kind"], meta["params"], model, meta["cols"], meta["seq_len"], sc["sx"], sc["sy"], Xs, None, None, meta["info"],
               data.close_t, meta["anomaly"], meta["fit_end"], seq_ix)


# ------------------------------------------------------------------ uji Diebold-Mariano (HLN) + koreksi Holm  (seperti v4)
def _dm_loss(e, loss):
    e = np.asarray(e, float)
    return np.abs(e) if loss == "abs" else e ** 2


def dm_test(err_model, err_ref, h: int = H, loss: str = "abs"):
    """Diebold-Mariano (1995) dengan koreksi sampel kecil Harvey-Leybourne-Newbold (1997); H0: akurasi sama. Statistik negatif = model lebih baik dari pembanding.
    Galat prediksi 7 hari dari origin harian bertumpang tindih -> autokorelasi sampai lag h-1; varians selisih loss =
    (gamma_0 + 2 sum_{k=1}^{h-1} gamma_k)/n; bila <= 0 dipakai bobot Bartlett (Newey-West). Loss |e| (konsisten MAE) atau e^2 (konsisten RMSE).
    [Ref] Diebold & Mariano (1995), hlm. 253-263; Harvey dkk. (1997), hlm. 281-291 (faktor sqrt((n+1-2h+h(h-1)/n)/n), acuan t dengan n-1 derajat bebas);
    Newey & West (1987), hlm. 703-708 (bobot Bartlett; entri belum ada di daftar pustaka v4, tambahkan setelah dicek). Return: (statistik HLN, p-value dua sisi)."""
    from scipy import stats
    d = _dm_loss(err_model, loss) - _dm_loss(err_ref, loss)
    n = len(d)
    if np.allclose(d, 0):                      # prediksi identik: tidak ada selisih (DM tidak terdefinisi) -> statistik 0, p = 1
        return 0.0, 1.0
    dc = d - d.mean()
    gam = [float(np.dot(dc[k:], dc[: n - k]) / n) for k in range(h)]
    var_rect = (gam[0] + 2 * sum(gam[1:])) / n
    var_bart = (gam[0] + 2 * sum((1 - k / h) * gam[k] for k in range(1, h))) / n
    var_d = var_rect if var_rect > 0 else var_bart
    if not var_d > 0:
        return float("nan"), float("nan")
    dm = d.mean() / np.sqrt(var_d)
    hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * (1 - stats.t.cdf(abs(hln), df=n - 1))
    return float(hln), float(p)


def holm_adjust(pvals):
    """Koreksi Holm (1979) step-down: mengontrol FWER tanpa asumsi independensi. NaN dibiarkan NaN. [Ref] Holm (1979), hlm. 65-70."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.where(~np.isnan(p))[0]
    order = ok[np.argsort(p[ok])]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out
