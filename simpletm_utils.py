"""simpletm_utils.py - adaptor SimpleTM resmi. Kanal target = return harian BIASA; return 7 hari = prod(1 + r_k) - 1; harga = Close_t * (1 + r_hat)."""
import random, sys, copy
from types import SimpleNamespace
from common import *
from sklearn.preprocessing import StandardScaler

def _cari_repo():
    env = os.environ.get("SIMPLETM_REPO")
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent
    hits = sorted(here.glob("**/model/SimpleTM.py"), key=lambda p: len(p.parts))
    return hits[0].parent.parent if hits else here / "SimpleTM-main"


REPO_DIR = _cari_repo()
SEQ_LEN = 96                                  # lookback (default repo = 96 hari)
ST_HP = dict(seq_len=SEQ_LEN, e_layers=1, d_model=32, d_ff=32, dropout=0.1, geomattn_dropout=0.5, alpha=0.3,
             wv="db1", m=3, kernel_size=None, requires_grad=True, use_norm=1, activation="gelu", factor=1,
             l1_weight=5e-5, learning_rate=1e-3, batch_size=64, train_epochs=2 if FAST else 10, patience=3, pct_start=0.2)
# e_layers, d_model, d_ff, alpha, wv, m, use_norm, patience, lradj=TST: sesuai skrip repo (ETTh1). learning_rate, batch_size,
# train_epochs: pilihan saya (repo: epoch default 10, lr/batch berbeda per dataset). Tidak ada tuning (baseline).
CLOSE_CH = "BTC_Close_r"                      # kanal target (selisih-log harian Close)
UNIVARIATE = [CLOSE_CH]
MULTIVARIATE = list(STAT_FEATURES)


def check_environment():
    missing = []
    for mod in ("torch", "pywt"):
        try:
            __import__(mod)
        except ImportError:
            missing.append({"torch": "torch", "pywt": "PyWavelets"}[mod])
    if missing:
        raise ImportError("Pasang dulu: pip install " + " ".join(missing))
    if not (REPO_DIR / "model" / "SimpleTM.py").exists():
        raise FileNotFoundError(f"Folder repo SimpleTM tidak ditemukan di '{REPO_DIR}'. Ekstrak SimpleTM-main.zip di folder notebook "
                                "atau set env SIMPLETM_REPO ke lokasinya.")


def load_repo_model_class():
    check_environment()
    if str(REPO_DIR.resolve()) not in sys.path:
        sys.path.insert(0, str(REPO_DIR.resolve()))
    from model.SimpleTM import Model            # kelas resmi repo (tanpa modifikasi)
    return Model


class STData:
    """Jendela sampel dari matriks fitur dasar stasioner (yang sudah ditangani anomalinya). Baris model i (tanggal t, posisi harian pos[i]):
    input = `seq_len` hari s/d t pada kanal terpilih, label = hari t+1..t+7 semua kanal."""

    def __init__(self, data: Data, channels, seq_len=SEQ_LEN):
        assert CLOSE_CH in channels, "kanal target BTC_Close_r harus ada"
        self.channels, self.L = list(channels), int(seq_len)
        self.ci = self.channels.index(CLOSE_CH)
        self.pos = data.pos                                           # posisi tiap baris model pada matriks dasar harian (kontigu)
        assert (self.pos + H < len(data.base)).all()
        self.data = data

    def windows(self, rows, Xs):
        rows = np.asarray(rows)
        X = np.stack([Xs[self.pos[i] - self.L + 1: self.pos[i] + 1] for i in rows])        # (n, L, N)
        Y = np.stack([Xs[self.pos[i] + 1: self.pos[i] + H + 1] for i in rows])             # (n, H, N)
        return X, Y

    def valid_rows(self, rows):
        return np.array([i for i in rows if self.pos[i] - self.L + 1 >= 0])


class STFit:
    def __init__(self, st, scaler, Xs, predict_fn, info, fit_i, val_i, anomaly, fit_end):
        self.st, self.scaler, self.Xs, self.predict_fn, self.info = st, scaler, Xs, predict_fn, info
        self.fit_i, self.val_i, self.anomaly, self.fit_end = fit_i, val_i, anomaly, fit_end

    def predict_return(self, rows):
        X, _ = self.st.windows(rows, self.Xs)
        out = np.asarray(self.predict_fn(X))                                    # (n, H, N) ruang ter-standarisasi
        daily = out[:, :, self.st.ci] * self.scaler.scale_[self.st.ci] + self.scaler.mean_[self.st.ci]   # selisih-log harian Close, 7 langkah
        return np.prod(1 + daily, axis=1) - 1     # return biasa 7 hari = perkalian berantai

    def predict_price(self, rows):
        rows = np.asarray(rows)
        return self.st.data.close_t[rows] * (1 + self.predict_return(rows))    # harga = Close_t * (1 + r_hat)


def _fit_torch(n_channels, hp, Xf, Yf, Xv, Yv, seed):
    """Pelatihan sesuai resep repo (exp_long_term_forecasting.py)."""
    import torch, torch.nn as nn
    Model = load_repo_model_class()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SimpleNamespace(seq_len=hp["seq_len"], pred_len=H, output_attention=False, use_norm=hp["use_norm"],
                          geomattn_dropout=hp["geomattn_dropout"], alpha=hp["alpha"], kernel_size=hp["kernel_size"],
                          d_model=hp["d_model"], embed="timeF", freq="d", dropout=hp["dropout"], factor=hp["factor"],
                          requires_grad=hp["requires_grad"], wv=hp["wv"], m=hp["m"], dec_in=n_channels,
                          e_layers=hp["e_layers"], d_ff=hp["d_ff"], activation=hp["activation"])
    model = Model(cfg).float().to(dev)
    T = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    Xf_t, Yf_t, Xv_t, Yv_t = T(Xf), T(Yf), T(Xv), T(Yv)
    bs = int(hp["batch_size"]); steps = int(np.ceil(len(Xf) / bs))
    opt = torch.optim.AdamW(model.parameters(), lr=hp["learning_rate"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, steps_per_epoch=steps, pct_start=hp["pct_start"],
                                                epochs=hp["train_epochs"], max_lr=hp["learning_rate"])
    crit = nn.MSELoss()
    rng = np.random.default_rng(seed)
    best, best_state, bad, hist = np.inf, None, 0, {"train_loss": [], "val_loss": []}

    def predict_t(X_t):
        model.eval(); outs = []
        with torch.no_grad():
            for s in range(0, len(X_t), 256):
                outs.append(model(X_t[s:s + 256], None, None, None)[0])
        return torch.cat(outs)

    for ep in range(hp["train_epochs"]):
        model.train(); perm = rng.permutation(len(Xf)); losses = []
        for s in range(0, len(Xf), bs):
            b = torch.as_tensor(perm[s:s + bs], device=dev)
            opt.zero_grad()
            out, attn = model(Xf_t[b], None, None, None)
            loss = crit(out, Yf_t[b]) + hp["l1_weight"] * attn[0]
            loss.backward(); opt.step(); sched.step(); losses.append(loss.item())
        vloss = crit(predict_t(Xv_t), Yv_t).item()
        hist["train_loss"].append(float(np.mean(losses))); hist["val_loss"].append(vloss)
        if vloss < best:
            best, best_state, bad = vloss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= hp["patience"]:
                break
    model.load_state_dict(best_state)

    def predict_fn(X):
        return predict_t(T(X)).cpu().numpy()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return predict_fn, {"best_epoch": int(np.argmin(hist["val_loss"])) + 1, "epochs_run": len(hist["val_loss"]),
                        "trainable_params": int(n_params), "device": str(dev), "history": hist}, model


def fit_simpletm(data: Data, channels, fit_end=None, hp=None, seed=SEED, anomaly=None) -> STFit:
    """Latih pada informasi yang tersedia di akhir training. Aturan sama dengan fit_predict di common.py:
    baris i dipakai hanya jika i < fit_end - H (7 label ke depan sudah diketahui); validasi = 15% terakhir dengan celah H baris;
    batas anomali dan StandardScaler hanya dari data harian sampai tanggal baris fit_end-1. Data testing tidak dipakai.
    anomaly=None -> data.anomaly."""
    hp = {**ST_HP, **(hp or {})}
    tech = data.anomaly if anomaly is None else anomaly
    fit_end = data.n_train if fit_end is None else fit_end
    st = STData(data, channels, hp["seq_len"])
    Bc = data.cleaned_base(fit_end, tech)[list(channels)].values.astype(float)
    Bc[:, st.ci] = np.expm1(Bc[:, st.ci])          # kanal target: return harian biasa
    sc = StandardScaler().fit(Bc[: st.pos[fit_end - 1] + 1])
    Xs = sc.transform(Bc)
    idx = st.valid_rows(np.arange(fit_end - H))
    n_val = max(int(len(idx) * VAL_FRACTION), 8)
    val_i, fit_i = idx[-n_val:], idx[:-(n_val + H)]
    assert fit_i.max() + H < val_i.min() and st.pos[val_i.max()] + H <= st.pos[fit_end - 1], "kebocoran label"
    Xf, Yf = st.windows(fit_i, Xs); Xv, Yv = st.windows(val_i, Xs)
    out = _fit_torch(len(channels), hp, Xf, Yf, Xv, Yv, seed)
    predict_fn, info = out[0], out[1]
    fit = STFit(st, sc, Xs, predict_fn, info, fit_i, val_i, tech, int(fit_end))
    fit.torch_model = out[2] if len(out) > 2 else None
    return fit


def anomaly_simulation_st(data: Data, channels, frac=SIM_FRAC, techniques=ANOMALY_TECHNIQUES, seed=SEED):
    """Simulasi teknik anomali untuk SimpleTM (tanpa tuning, hyperparameter tetap): 70% awal baris train berlabel untuk melatih, 30% terakhir
    untuk MAE pada harga; MAE terkecil dipilih. Sama dengan common.anomaly_simulation. Data test tidak disentuh."""
    n_known = data.n_train - H
    fit_end = int(round(n_known * (1 - frac)))
    va = np.arange(fit_end, n_known)
    rows = []
    for tech in techniques:
        f = fit_simpletm(data, channels, fit_end=fit_end, seed=seed, anomaly=tech)
        e = data.y_price[va] - f.predict_price(va)
        rows.append({"teknik": tech, "MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
                     "R2": float(1 - np.sum(e ** 2) / np.sum((data.y_price[va] - data.y_price[va].mean()) ** 2))})
    tab = pd.DataFrame(rows).set_index("teknik")
    tab["MAE relatif thd Asli"] = tab["MAE"] / tab.loc["Asli", "MAE"]
    tab["Rank MAE"] = tab["MAE"].rank(method="min").astype(int)
    info = {"frac_simulasi": frac, "baris_latih_simulasi": int(fit_end), "baris_pembanding": int(len(va))}
    return tab, str(tab["MAE"].idxmin()), info


def save_simpletm(fit: STFit, name, channels, hp=None):
    d = MODEL_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    if getattr(fit, "torch_model", None) is not None:
        import torch
        torch.save(fit.torch_model.state_dict(), d / "model.pt")
    joblib.dump(fit.scaler, d / "scaler.joblib")
    json.dump({"channels": list(channels), "hp": {**ST_HP, **(hp or {})}, "pred_len": H, "target": TARGET,
               "price_formula": "Close_t * (1 + r_hat)", "anomaly": fit.anomaly, "fit_end": fit.fit_end,
               "info": {k: v for k, v in fit.info.items() if k != "history"}}, open(d / "meta.json", "w"), indent=2, default=str)
    return d
