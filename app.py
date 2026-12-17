"""Dashboard Keuangan Kampanye Deposito Berjangka (Gradio).
Jalankan: pip install -r requirements.txt lalu python app.py
"""
import os
import sys
import tempfile

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from scipy.stats import chi2_contingency, pearsonr
from sklearn.model_selection import train_test_split, cross_val_predict, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix,
                             precision_recall_curve, average_precision_score)

KANDIDAT = ["bank-full.csv", "bank.csv",
            "https://raw.githubusercontent.com/pycaret/pycaret/master/datasets/bank.csv"]

def baca(sumber):
    d = pd.read_csv(sumber)
    if d.shape[1] == 1:                       # file asli UCI memakai pemisah ';'
        d = pd.read_csv(sumber, sep=";")
    return d

df = None
for s in KANDIDAT:
    if not s.startswith("http") and not os.path.exists(s):
        continue
    try:
        df = baca(s); print("Data dimuat dari:", s); break
    except Exception as e:
        print("Gagal membuka", s, "->", e)
if df is None:
    raise RuntimeError("Data tidak bisa dimuat. Upload bank-full.csv atau periksa koneksi internet.")

df = df.rename(columns={"y": "deposit"})
y_all = (df["deposit"] == "yes").astype(int)

FITUR_KAT = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]
KOL_NUM   = ["age", "balance", "day", "campaign", "pdays", "previous"]
RAW_COLS  = ["age", "job", "marital", "education", "default", "balance", "housing", "loan",
             "contact", "day", "month", "campaign", "pdays", "previous", "poutcome"]
BASE_RATE = y_all.mean()

print("Jumlah baris & kolom :", df.shape)
print("Rasio berlangganan    : {:.1%}".format(BASE_RATE))

KUALITAS = pd.DataFrame({
    "Variabel": RAW_COLS,
    "Sel kosong": [int(df[c].isna().sum()) for c in RAW_COLS],
    "Nilai unknown": [int((df[c] == "unknown").sum()) if c in FITUR_KAT else 0 for c in RAW_COLS],
})
KUALITAS["% unknown"] = (KUALITAS["Nilai unknown"] / len(df) * 100).round(1)
print("Baris duplikat:", int(df.duplicated().sum()))

BLN    = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
BLN_ID = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

_m = df["month"].map({b: i for i, b in enumerate(BLN)})
_tahun = 2008 + (_m.diff() < 0).cumsum()
PERIODE_IDX = ((_tahun - 2008) * 12 + _m).astype(int)      # 0 = Januari 2008

def label_periode(i):
    return f"{BLN_ID[i % 12]} {2008 + i // 12}"

URUT_WAKTU_SAH = (PERIODE_IDX.min() == 4) and (PERIODE_IDX.max() == 34)
print("Periode data:", label_periode(PERIODE_IDX.min()), "-", label_periode(PERIODE_IDX.max()))
if not URUT_WAKTU_SAH:
    print("PERINGATAN: file tidak berurutan menurut tanggal. Pakai bank-full.csv agar arus kas bulanan benar.")

def siapkan_fitur(raw, pakai_durasi=False):
    d = raw[FITUR_KAT + ["age", "day", "campaign", "pdays", "previous"]].copy()
    d["campaign"] = d["campaign"].clip(upper=20)
    d["previous"] = d["previous"].clip(upper=20)
    d["balance_log"] = np.sign(raw["balance"]) * np.log1p(raw["balance"].abs())
    d["pernah_kontak"] = (raw["pdays"] >= 0).astype(int)
    d["pdays"] = raw["pdays"].where(raw["pdays"] >= 0, 0)
    if pakai_durasi:
        d["duration_log"] = np.log1p(raw["duration"])
    return d

FITUR_NUM = ["age", "day", "campaign", "pdays", "previous", "balance_log", "pernah_kontak"]
FITUR = FITUR_NUM + FITUR_KAT

raw_train, raw_test, y_train, y_test = train_test_split(
    df, y_all, test_size=0.2, random_state=42, stratify=y_all)
X_train, X_test = siapkan_fitur(raw_train), siapkan_fitur(raw_test)

def buat_pipeline(estimator, num=FITUR_NUM, kat=FITUR_KAT):
    prep = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("kat", OneHotEncoder(handle_unknown="ignore"), kat),
    ])
    return Pipeline([("prep", prep), ("model", estimator)])

def rf(n=300):
    return RandomForestClassifier(n_estimators=n, min_samples_leaf=3, random_state=42, n_jobs=-1)

MODELS = {
    "Logistic Regression": buat_pipeline(LogisticRegression(max_iter=2000)),
    "KNN":                 buat_pipeline(KNeighborsClassifier(n_neighbors=25)),
    "Random Forest":       buat_pipeline(rf()),
}

PROBA_TEST, PROBA_CV = {}, {}
lipatan = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
for nama, pipe in MODELS.items():
    PROBA_CV[nama] = cross_val_predict(pipe, X_train, y_train, cv=lipatan, method="predict_proba")[:, 1]
    pipe.fit(X_train, y_train)
    PROBA_TEST[nama] = pipe.predict_proba(X_test)[:, 1]

AUC_CV = {n: roc_auc_score(y_train, p) for n, p in PROBA_CV.items()}
AUC = {n: roc_auc_score(y_test, p) for n, p in PROBA_TEST.items()}
AP  = {n: average_precision_score(y_test, p) for n, p in PROBA_TEST.items()}
MODEL_TERBAIK = max(AUC_CV, key=AUC_CV.get)   # dipilih dari data latih
BASELINE_AKURASI = 1 - y_test.mean()          # akurasi jika selalu menebak "tidak"

def tabel_metrik(ambang=0.5):
    baris = []
    for n, p in PROBA_TEST.items():
        pred = (p >= ambang).astype(int)
        baris.append({
            "Model": n,
            "Akurasi": accuracy_score(y_test, pred),
            "Presisi": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred),
            "F1-score": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": AUC[n],
        })
    return pd.DataFrame(baris)

print("ROC-AUC validasi silang:", {n: round(v, 3) for n, v in AUC_CV.items()}, "-> dipilih:", MODEL_TERBAIK)
print("Akurasi baseline (selalu 'tidak'): {:.1%}".format(BASELINE_AKURASI))

def auc_rf(tr, te, ytr, yte, num, kat, durasi=False):
    m = buat_pipeline(rf(200), num=num, kat=kat).fit(siapkan_fitur(tr, durasi), ytr)
    return roc_auc_score(yte, m.predict_proba(siapkan_fitur(te, durasi))[:, 1])

AUC_DURASI = auc_rf(raw_train, raw_test, y_train, y_test, FITUR_NUM + ["duration_log"], FITUR_KAT, True)
AUC_TANPA_KONTAK = auc_rf(raw_train, raw_test, y_train, y_test,
                          [c for c in FITUR_NUM if c not in ("campaign", "day")],
                          [c for c in FITUR_KAT if c not in ("contact", "month")])
_b = int(len(df) * 0.8)                        # 80% kontak paling awal untuk latih
AUC_WAKTU = auc_rf(df.iloc[:_b], df.iloc[_b:], y_all.iloc[:_b], y_all.iloc[_b:], FITUR_NUM, FITUR_KAT)
RATE_AWAL, RATE_AKHIR = y_all.iloc[:_b].mean(), y_all.iloc[_b:].mean()

print("ROC-AUC Random Forest (dipakai di dashboard) : {:.3f}".format(AUC["Random Forest"]))
print("1. dengan duration (bocor)                   : {:.3f}".format(AUC_DURASI))
print("2. tanpa info kontak terakhir                : {:.3f}".format(AUC_TANPA_KONTAK))
print("3. latih masa lalu, uji masa berikutnya      : {:.3f}".format(AUC_WAKTU))
print("   tingkat berlangganan periode awal vs akhir: {:.1%} vs {:.1%}".format(RATE_AWAL, RATE_AKHIR))

N_UJI, P_UJI = len(y_test), int(y_test.sum())

def _urutkan(proba, y, raw):
    o = np.argsort(-proba, kind="stable")
    return {"y": y.values[o], "kontak": raw["campaign"].values[o],
            "periode": PERIODE_IDX.loc[raw.index].values[o]}

UJI = {n: _urutkan(p, y_test, raw_test) for n, p in PROBA_TEST.items()}
CV  = {n: _urutkan(p, y_train, raw_train) for n, p in PROBA_CV.items()}

def nilai_pelanggan(nominal, margin, tenor):
    return nominal * margin / 100 * tenor / 12

def jumlah_kontak(d, riil):
    return d["kontak"] if riil else np.ones(len(d["kontak"]), dtype=int)

def hitung_keuangan(d, k, biaya, nilai, riil=True):
    """Metrik keuangan bila k nasabah dengan skor tertinggi dihubungi."""
    konv, kontak = int(d["y"][:k].sum()), int(jumlah_kontak(d, riil)[:k].sum())
    pendapatan, total_biaya = konv * nilai, kontak * biaya
    laba = pendapatan - total_biaya
    bagi = lambda a, b: a / b if b else np.nan
    return {"nasabah": k, "konversi": konv, "kontak": kontak, "pendapatan": pendapatan,
            "biaya": total_biaya, "laba": laba, "roi": bagi(laba, total_biaya),
            "margin": bagi(laba, pendapatan), "cac": bagi(total_biaya, konv),
            "respon": bagi(konv, k), "impas": bagi(total_biaya / k, nilai)}

def kurva_laba(d, biaya, nilai, riil=True):
    return np.cumsum(d["y"]) * nilai - np.cumsum(jumlah_kontak(d, riil)) * biaya

def persen_optimal(model, biaya, nilai, riil=True):
    """Persentase kontak dengan laba tertinggi, dipilih dari data latih (validasi silang), kelipatan 5%."""
    L = kurva_laba(CV[model], biaya, nilai, riil)
    pilihan = np.arange(5, 101, 5)
    return int(pilihan[np.argmax([L[int(round(len(L) * p / 100)) - 1] for p in pilihan])])

def ke_k(persen):
    return max(1, int(round(N_UJI * persen / 100)))

def arus_kas(d, k, biaya, nominal, margin, tenor, riil=True):
    awal, akhir = int(PERIODE_IDX.min()), int(PERIODE_IDX.max())
    tenor = int(tenor)
    n = akhir - awal + 1 + tenor
    keluar, masuk = np.zeros(n), np.zeros(n)
    per = d["periode"][:k] - awal
    np.add.at(keluar, per, jumlah_kontak(d, riil)[:k] * biaya)
    bunga = nominal * margin / 100 / 12
    for p in per[d["y"][:k] == 1]:
        masuk[p + 1:p + 1 + tenor] += bunga
    t = pd.DataFrame({"idx": np.arange(awal, awal + n), "masuk": masuk, "keluar": keluar})
    t["bersih"] = t["masuk"] - t["keluar"]
    t["kumulatif"] = t["bersih"].cumsum()
    return t

def bulan_balik_modal(t):
    """Bulan pertama saat kas kumulatif positif dan tidak pernah negatif lagi."""
    neg = np.where(t["kumulatif"].values < 0)[0]
    if len(neg) == 0: return 0
    return int(neg[-1] + 1) if neg[-1] + 1 < len(t) else None

def roi_bulanan(d, k, biaya, nilai, riil=True, minimal=10):
    t = pd.DataFrame({"idx": d["periode"][:k], "y": d["y"][:k], "kontak": jumlah_kontak(d, riil)[:k]})
    g = t.groupby("idx").agg(n=("y", "size"), konv=("y", "sum"), kontak=("kontak", "sum")).reset_index()
    g = g[g["n"] >= minimal]
    g["roi"] = (g["konv"] * nilai - g["kontak"] * biaya) / (g["kontak"] * biaya) if biaya else np.nan
    return g

# Asumsi awal: nominal EUR 3.000 x margin 2% x 12 bulan = EUR 60 per pelanggan
ASUMSI = dict(biaya=5.0, nominal=3000.0, margin=2.0, tenor=12)
NILAI_AWAL = nilai_pelanggan(ASUMSI["nominal"], ASUMSI["margin"], ASUMSI["tenor"])
PERSEN_AWAL = persen_optimal(MODEL_TERBAIK, ASUMSI["biaya"], NILAI_AWAL)

ringkas = pd.DataFrame({
    "Hubungi semua": hitung_keuangan(UJI[MODEL_TERBAIK], N_UJI, ASUMSI["biaya"], NILAI_AWAL),
    f"Model, {PERSEN_AWAL}% teratas": hitung_keuangan(UJI[MODEL_TERBAIK], ke_k(PERSEN_AWAL), ASUMSI["biaya"], NILAI_AWAL),
})

WARNA_MODEL = {"Logistic Regression": "#4F46E5", "KNN": "#F59E0B", "Random Forest": "#0EA5A4"}
C_TINGGI, C_SEDANG, C_RENDAH = "#10B981", "#F59E0B", "#94A3B8"
C_MASUK, C_KELUAR, C_GARIS = "#10B981", "#F87171", "#0B1F3A"
FONT = dict(family="Plus Jakarta Sans, Inter, sans-serif", color="#0B1F3A", size=13)

def rapikan(fig, tinggi=360, judul=None):
    fig.update_layout(
        template="plotly_white", height=tinggi, font=FONT, separators=",.",
        title=dict(text=judul, x=0.02, font=dict(size=16)) if judul else None,
        margin=dict(l=20, r=20, t=60 if judul else 20, b=30),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=-0.2))
    return fig

# ---------- format angka Indonesia (titik ribuan, koma desimal) ----------
def angka(x, des=0):
    if x is None or not np.isfinite(x): return "–"
    return f"{x:,.{des}f}".replace(",", "#").replace(".", ",").replace("#", ".")

def persen_id(x, des=1):
    return "–" if x is None or not np.isfinite(x) else angka(x * 100, des) + "%"

def euro(x, des=0):
    if x is None or not np.isfinite(x): return "–"
    return ("-" if round(x, des) < 0 else "") + "€" + angka(abs(x), des)

def kategori_prospek(p):
    if p >= 0.30: return "Prospek Tinggi", C_TINGGI
    if p >= 0.10: return "Prospek Sedang", C_SEDANG
    return "Prospek Rendah", C_RENDAH

REKOMENDASI = {
    "Prospek Tinggi": "Prioritaskan. Hubungi segera dengan penawaran deposito yang dipersonalisasi.",
    "Prospek Sedang": "Hubungi bila kuota masih ada, atau kirim materi lewat kanal murah (SMS atau email) terlebih dahulu.",
    "Prospek Rendah": "Bukan prioritas. Alihkan sumber daya ke prospek lain atau tunda ke kampanye berikutnya.",
}

JOB_CH = [("Administrasi", "admin."), ("Pekerja kerah biru", "blue-collar"), ("Wirausaha", "entrepreneur"),
          ("Asisten rumah tangga", "housemaid"), ("Manajemen", "management"), ("Pensiunan", "retired"),
          ("Wiraswasta", "self-employed"), ("Jasa", "services"), ("Pelajar/Mahasiswa", "student"),
          ("Teknisi", "technician"), ("Tidak bekerja", "unemployed"), ("Tidak diketahui", "unknown")]
MAR_CH = [("Menikah", "married"), ("Lajang", "single"), ("Cerai", "divorced")]
EDU_CH = [("Dasar (SD/SMP)", "primary"), ("Menengah (SMA)", "secondary"),
          ("Tinggi (Perguruan Tinggi)", "tertiary"), ("Tidak diketahui", "unknown")]
YT_CH  = [("Tidak", "no"), ("Ya", "yes")]
CON_CH = [("Seluler", "cellular"), ("Telepon rumah", "telephone"), ("Tidak diketahui", "unknown")]
MON_CH = list(zip(BLN_ID, BLN))
POUT_CH = [("Berhasil", "success"), ("Gagal", "failure"), ("Lainnya", "other"),
           ("Belum pernah / tidak diketahui", "unknown")]

LABEL = {"job": dict((v, k) for k, v in JOB_CH), "marital": dict((v, k) for k, v in MAR_CH),
         "education": dict((v, k) for k, v in EDU_CH), "contact": dict((v, k) for k, v in CON_CH),
         "month": dict(zip(BLN, BLN_ID)), "poutcome": dict((v, k) for k, v in POUT_CH),
         "housing": {"yes": "punya KPR", "no": "tanpa KPR"},
         "loan": {"yes": "punya pinjaman pribadi", "no": "tanpa pinjaman pribadi"},
         "default": {"yes": "ada kredit macet", "no": "tidak ada kredit macet"}}
NAMA_VAR = {"job": "Pekerjaan", "marital": "Status pernikahan", "education": "Pendidikan",
            "default": "Kredit macet", "housing": "KPR", "loan": "Pinjaman pribadi",
            "contact": "Jenis kontak", "month": "Bulan kontak", "poutcome": "Hasil kampanye lalu"}

# tingkat berlangganan historis per kategori (dipakai untuk "pola historis")
RATE = {c: df.assign(t=y_all).groupby(c)["t"].agg(["mean", "size"]) for c in NAMA_VAR}

def _kartu(nilai, ket, warna="#2563EB", warna_teks="#0B1F3A"):
    return (f'<div class="kpi2" style="border-top:6px solid {warna}">'
            f'<b style="color:{warna_teks}">{nilai}</b><span>{ket}</span></div>')

def _cek_asumsi(biaya, nominal, margin, tenor):
    nama = ["Biaya per kontak", "Nominal deposito", "Margin bunga", "Tenor"]
    v = [float(x or 0) for x in (biaya, nominal, margin, tenor)]
    for n, x in zip(nama, v):
        if x < 0: raise gr.Error(f"{n} tidak boleh negatif.")
    return v

def fig_gains(model, persen):
    x = np.linspace(0, 100, 101)
    fig = go.Figure()
    for n, d in UJI.items():
        cum = np.concatenate([[0], np.cumsum(d["y"])]) / P_UJI
        fig.add_scatter(x=x, y=cum[(x / 100 * N_UJI).round().astype(int)] * 100, mode="lines", name=n,
                        line=dict(color=WARNA_MODEL[n], width=4 if n == model else 2))
    fig.add_scatter(x=[0, 100], y=[0, 100], mode="lines", name="Acak", line=dict(color="#94A3B8", dash="dash"))
    fig.add_vline(x=persen, line_color=C_GARIS, line_dash="dot")
    fig.update_xaxes(title="% nasabah yang dihubungi (dari skor tertinggi)", ticksuffix="%")
    fig.update_yaxes(title="% prospek tertangkap", ticksuffix="%")
    return rapikan(fig, 400, "Kurva gains: makin melengkung, makin efisien")

def fig_laba(model, persen, rekom, biaya, nilai, riil):
    L = kurva_laba(UJI[model], biaya, nilai, riil)
    pct = np.arange(1, N_UJI + 1) / N_UJI * 100
    sel = np.linspace(0, N_UJI - 1, 200).astype(int)
    kr = ke_k(rekom) - 1
    fig = go.Figure()
    fig.add_scatter(x=pct[sel], y=L[sel], mode="lines", line=dict(color=WARNA_MODEL[model], width=3),
                    fill="tozeroy", fillcolor="rgba(14,165,164,.12)", name="Laba",
                    hovertemplate="%{x:.0f}% dihubungi<br>Laba €%{y:,.0f}<extra></extra>")
    fig.add_hline(y=0, line_color="#64748B", line_width=1)
    fig.add_vline(x=persen, line_color=C_GARIS, line_dash="dot")
    fig.add_scatter(x=[pct[kr]], y=[L[kr]], mode="markers+text", marker=dict(size=14, color="#F59E0B", symbol="star"),
                    text=[f"rekomendasi {rekom}%"], textposition="top right", name="Rekomendasi",
                    hovertemplate="Laba €%{y:,.0f}<extra></extra>")
    fig.update_xaxes(title="% nasabah yang dihubungi", ticksuffix="%")
    fig.update_yaxes(title="Laba (€)", tickformat=",.0f", range=[min(L.min(), 0) * 1.05, max(L.max(), 1) * 1.35])
    fig.update_layout(showlegend=False)
    return rapikan(fig, 400, "Laba menurut jumlah nasabah yang dihubungi")

def fig_arus_kas(t):
    x = [label_periode(i) for i in t["idx"]]
    fig = go.Figure()
    fig.add_bar(x=x, y=t["masuk"], name="Kas masuk (margin bunga)", marker_color=C_MASUK)
    fig.add_bar(x=x, y=-t["keluar"], name="Kas keluar (biaya kontak)", marker_color=C_KELUAR)
    fig.add_scatter(x=x, y=t["kumulatif"], name="Kas kumulatif", mode="lines", line=dict(color=C_GARIS, width=3))
    fig.update_traces(hovertemplate="%{x}: €%{y:,.0f}<extra>%{fullData.name}</extra>")
    fig.update_layout(barmode="relative")
    fig.update_xaxes(tickangle=-45, nticks=22)
    fig.update_yaxes(title="€", tickformat=",.0f")
    rapikan(fig, 440, "Arus kas bulanan dan kumulatif")
    return fig.update_layout(legend=dict(orientation="h", y=-0.32))

def fig_roi_bulanan(g):
    fig = go.Figure()
    fig.add_bar(x=[label_periode(i) for i in g["idx"]], y=g["roi"], customdata=g["n"],
                marker_color=[C_MASUK if v >= 0 else C_KELUAR for v in g["roi"]],
                hovertemplate="%{x}<br>ROI %{y:.0%}<br>%{customdata} nasabah dihubungi<extra></extra>")
    if len(g):
        fig.add_hline(y=g["roi"].mean(), line_dash="dash", line_color=C_GARIS)
    fig.update_xaxes(tickangle=-45, type="category")
    fig.update_yaxes(title="ROI", tickformat=".0%")
    rata = f", rata-rata {persen_id(g['roi'].mean(), 0)} (garis putus)" if len(g) else ""
    return rapikan(fig, 420, "ROI per bulan kontak" + rata)

def fig_sensitivitas(d, k, biaya, nominal, margin, tenor, riil):
    f = [0.5, 0.75, 1, 1.25, 1.5]
    z = np.array([[hitung_keuangan(d, k, biaya * a, nilai_pelanggan(nominal, margin * b, tenor), riil)["laba"]
                   for b in f] for a in f])
    m = max(abs(z).max(), 1)
    fig = go.Figure(go.Heatmap(
        z=z, x=[angka(margin * b, 2) + "%" for b in f], y=["€" + angka(biaya * a, 2) for a in f],
        zmin=-m, zmax=m, colorscale=[[0, "#F87171"], [0.5, "#FFFFFF"], [1, "#10B981"]], showscale=False,
        text=[[euro(v) for v in r] for r in z], texttemplate="%{text}",
        hovertemplate="Biaya per kontak %{y}<br>Margin bunga %{x}<br>Laba %{text}<extra></extra>"))
    fig.update_xaxes(title="Margin bunga per tahun", type="category")
    fig.update_yaxes(title="Biaya per kontak", type="category")
    return rapikan(fig, 420, "Sensitivitas laba terhadap asumsi")

def tabel_skenario(model, persen, rekom, biaya, nilai, riil):
    d = UJI[model]
    baris = []
    skenario = [("Hubungi semua nasabah", 100), (f"Rekomendasi model ({rekom}%)", rekom)]
    if persen not in (100, rekom):
        skenario.insert(1, (f"Pilihan kamu ({persen:.0f}%)", persen))
    for nama, p in skenario:
        h = hitung_keuangan(d, ke_k(p), biaya, nilai, riil)
        baris.append({"Skenario": nama, "Nasabah": angka(h["nasabah"]), "Kontak": angka(h["kontak"]),
                      "Berlangganan": angka(h["konversi"]), "Pendapatan": euro(h["pendapatan"]),
                      "Biaya": euro(h["biaya"]), "Laba": euro(h["laba"]), "ROI": persen_id(h["roi"], 0),
                      "Margin laba": persen_id(h["margin"], 0), "CAC": euro(h["cac"], 2)})
    return pd.DataFrame(baris)

def analisis(model, persen, biaya, riil, nominal, margin, tenor):
    biaya, nominal, margin, tenor = _cek_asumsi(biaya, nominal, margin, tenor)
    nilai = nilai_pelanggan(nominal, margin, tenor)
    d, k = UJI[model], ke_k(persen)
    h = hitung_keuangan(d, k, biaya, nilai, riil)
    semua = hitung_keuangan(d, N_UJI, biaya, nilai, riil)
    rekom = persen_optimal(model, biaya, nilai, riil)
    t = arus_kas(d, k, biaya, nominal, margin, tenor, riil)
    g = roi_bulanan(d, k, biaya, nilai, riil)
    vol = g["roi"].std() if len(g) > 1 else np.nan
    bm = bulan_balik_modal(t)
    tutup = t["kumulatif"].min()
    selisih = h["laba"] - semua["laba"]
    wl = "#059669" if h["laba"] >= 0 else "#DC2626"
    aman = h["respon"] >= h["impas"] if np.isfinite(h["impas"]) else False

    kpi = f'''
    <div class="kpis kpis4">
      {_kartu(euro(h["pendapatan"]), f"pendapatan: {angka(h['konversi'])} pelanggan × {euro(nilai, 2)}", "#10B981")}
      {_kartu(euro(h["biaya"]), f"biaya: {angka(h['kontak'])} kontak ke {angka(k)} nasabah", "#F87171")}
      {_kartu(euro(h["laba"]), f"laba ({'+' if selisih >= 0 else '-'}{euro(abs(selisih))} vs hubungi semua)", wl, wl)}
      {_kartu(persen_id(h["roi"], 0), "ROI: laba dibagi biaya", "#7C3AED")}
      {_kartu(persen_id(h["margin"], 0), "margin laba: laba dibagi pendapatan", "#7C3AED")}
      {_kartu(euro(h["cac"], 2), "biaya akuisisi per pelanggan (CAC)", "#2563EB")}
      {_kartu(persen_id(h["respon"]), f"konversi, {'di atas' if aman else 'di bawah'} titik impas {persen_id(h['impas'])}", wl)}
      {_kartu(persen_id(h["konversi"] / P_UJI, 0), f"prospek tertangkap ({angka(h['konversi'])} dari {angka(P_UJI)})", "#2563EB")}
    </div>'''
    balik = ("tidak balik modal" if bm is None else
             "sejak awal" if bm == 0 else f"bulan ke-{bm + 1}")
    ket_balik = "" if not bm else f" ({label_periode(int(t['idx'].iloc[bm]))})"
    kpi_kas = f'''
    <div class="kpis kpis3">
      {_kartu(balik, "kas kumulatif kembali positif" + ket_balik, "#2563EB")}
      {_kartu(euro(min(tutup, 0)), "posisi kas terendah, yaitu modal yang harus disiapkan", "#F87171")}
      {_kartu(angka(vol * 100, 0) + " poin" if np.isfinite(vol) else "–", "volatilitas: simpangan baku ROI bulanan (poin persen)", "#7C3AED")}
    </div>'''
    saran = (f"**Rekomendasi:** dengan asumsi ini, hubungi **{rekom}%** nasabah berskor tertinggi. "
             f"Persentase dipilih dari data latih, lalu hasilnya dihitung pada {angka(N_UJI)} nasabah data uji.")
    if hitung_keuangan(d, ke_k(rekom), biaya, nilai, riil)["laba"] <= 0:
        saran = "**Dengan asumsi ini kampanye tidak menghasilkan laba**, bahkan pada persentase terbaik. Tinjau biaya atau margin."
    return (kpi, saran, tabel_skenario(model, persen, rekom, biaya, nilai, riil),
            fig_gains(model, persen), fig_laba(model, persen, rekom, biaya, nilai, riil),
            kpi_kas, fig_arus_kas(t), fig_roi_bulanan(g),
            fig_sensitivitas(d, k, biaya, nominal, margin, tenor, riil))

def nama_cantik(f):
    f = f.split("__", 1)[-1]
    peta = {"age": "Usia", "day": "Tanggal kontak", "campaign": "Jumlah kontak kampanye ini",
            "pdays": "Hari sejak kontak terakhir", "previous": "Jumlah kontak sebelumnya",
            "balance_log": "Saldo rata-rata", "pernah_kontak": "Pernah dihubungi sebelumnya"}
    if f in peta: return peta[f]
    for c in NAMA_VAR:
        if f.startswith(c + "_"): return NAMA_VAR[c]
    return f

def kartu_kpi():
    h = hitung_keuangan(UJI[MODEL_TERBAIK], ke_k(PERSEN_AWAL), ASUMSI["biaya"], NILAI_AWAL)
    return f'''
    <div class="kpis">
      <div class="kpi"><b>{angka(len(df))}</b><span>nasabah, {persen_id(BASE_RATE)} berlangganan deposito</span></div>
      <div class="kpi"><b>{euro(h["laba"])}</b><span>laba bila menghubungi {PERSEN_AWAL}% nasabah teratas (data uji)</span></div>
      <div class="kpi"><b>{persen_id(h["roi"], 0)}</b><span>ROI pada asumsi awal</span></div>
      <div class="kpi"><b>{angka(AUC[MODEL_TERBAIK], 3)}</b><span>ROC-AUC model terpilih ({MODEL_TERBAIK})</span></div>
    </div>'''

def _bar_rate(labels, rate, count, judul, tinggi=340, horizontal=False):
    kw = dict(marker=dict(color=rate, colorscale=[[0, "#CBD5E1"], [0.4, "#14B8A6"], [1, "#059669"]],
                          cmin=0, cmax=max(rate.max(), 0.01)),
              customdata=count, text=[f"{v:.0%}" for v in rate], textposition="outside",
              hovertemplate="%{y}<br>Berlangganan: %{x:.1%}<br>Jumlah: %{customdata:,}<extra></extra>"
              if horizontal else "%{x}<br>Berlangganan: %{y:.1%}<br>Jumlah: %{customdata:,}<extra></extra>")
    fig = go.Figure(go.Bar(y=labels, x=rate, orientation="h", **kw) if horizontal
                    else go.Bar(x=labels, y=rate, **kw))
    if horizontal:
        fig.update_xaxes(tickformat=".0%", range=[0, rate.max() * 1.2])
    else:
        fig.update_yaxes(tickformat=".0%", range=[0, rate.max() * 1.2], title="Tingkat berlangganan")
    return rapikan(fig, tinggi, judul)

def fig_komposisi():
    n1 = int(y_all.sum()); n0 = len(y_all) - n1
    fig = go.Figure(go.Pie(labels=["Tidak berlangganan", "Berlangganan"], values=[n0, n1], hole=0.62,
                           marker=dict(colors=["#CBD5E1", "#10B981"]), textinfo="label+percent", sort=False))
    fig.add_annotation(text=f"<b>{angka(len(df))}</b><br>nasabah", showarrow=False, font=dict(size=16))
    fig.update_layout(showlegend=False)
    return rapikan(fig, 340, "Komposisi nasabah")

def fig_poutcome():
    g = RATE["poutcome"].reindex(["success", "other", "failure", "unknown"])
    return _bar_rate([LABEL["poutcome"][i] if i != "unknown" else "Belum pernah" for i in g.index],
                     g["mean"], g["size"], "Hasil kampanye sebelumnya vs berlangganan")

def fig_job():
    g = RATE["job"].sort_values("mean")
    return _bar_rate([LABEL["job"][i] for i in g.index], g["mean"], g["size"],
                     "Pekerjaan vs berlangganan", 400, horizontal=True)

def _volume_vs_hasil(x, g, judul, nama, warna, tinggi):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=x, y=g["size"], name=nama, marker_color=warna, secondary_y=False)
    fig.add_scatter(x=x, y=g["mean"], name="Tingkat berlangganan", mode="lines+markers",
                    line=dict(color="#10B981", width=3), marker=dict(size=8), secondary_y=True)
    fig.update_yaxes(title=nama, tickformat=",.0f", secondary_y=False)
    fig.update_yaxes(tickformat=".0%", title="Tingkat berlangganan", rangemode="tozero", showgrid=False, secondary_y=True)
    return rapikan(fig, tinggi, judul)

def fig_waktu():
    g = y_all.groupby(PERIODE_IDX).agg(["mean", "size"])
    fig = _volume_vs_hasil([label_periode(i) for i in g.index], g,
                           "Perjalanan kampanye: volume besar di awal, konversi tinggi di akhir",
                           "Nasabah dihubungi", "#BFDBFE", 420)
    fig.update_xaxes(tickangle=-45, type="category")
    return fig.update_layout(legend=dict(orientation="h", y=-0.32))

def fig_usia():
    k = pd.cut(df["age"], [17, 24, 29, 34, 39, 49, 59, 100],
               labels=["18-24", "25-29", "30-34", "35-39", "40-49", "50-59", "60+"])
    g = y_all.groupby(k, observed=True).agg(["mean", "size"])
    return _volume_vs_hasil(g.index.astype(str), g, "Kelompok usia", "Jumlah nasabah", "#C7D2FE", 400)

def fig_saldo():
    k = pd.cut(df["balance"], [-1e9, 0, 500, 1500, 5000, 1e9],
               labels=["≤ 0", "1-500", "501-1.500", "1.501-5.000", "> 5.000"])
    g = y_all.groupby(k, observed=True).agg(["mean", "size"])
    return _bar_rate(g.index.astype(str), g["mean"], g["size"], "Saldo rata-rata tahunan (€) vs berlangganan")

# ---------- Prediksi satu nasabah ----------
def fig_gauge(p, warna):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100,
        number=dict(suffix="%", valueformat=".1f", font=dict(size=46, color=warna)),
        gauge=dict(axis=dict(range=[0, 100], ticksuffix="%"),
                   bar=dict(color=warna, thickness=0.3), borderwidth=0,
                   steps=[dict(range=[0, 10], color="#E2E8F0"),
                          dict(range=[10, 30], color="#FEF3C7"),
                          dict(range=[30, 100], color="#D1FAE5")],
                   threshold=dict(line=dict(color="#0B1F3A", width=3), thickness=0.8,
                                  value=BASE_RATE * 100))))
    rapikan(fig, 260)
    return fig.update_layout(margin=dict(l=35, r=35, t=30, b=10))

def fig_bandingkan(semua):
    nama = list(semua.keys()); nilai = [semua[n] for n in nama]
    fig = go.Figure(go.Bar(y=nama, x=nilai, orientation="h",
                           marker_color=[WARNA_MODEL[n] for n in nama],
                           text=[f"{v:.0%}" for v in nilai], textposition="outside"))
    fig.add_vline(x=BASE_RATE, line_dash="dash", line_color="#64748B",
                  annotation_text="rata-rata", annotation_position="top")
    fig.update_xaxes(range=[0, max(0.6, max(nilai) * 1.25)], tickformat=".0%")
    return rapikan(fig, 260, "Peluang berlangganan per model")

def pola_historis(baris):
    kandidat = []
    for c in NAMA_VAR:
        r, n = RATE[c].loc[baris[c], "mean"], RATE[c].loc[baris[c], "size"]
        if n >= 200:
            kandidat.append((r - BASE_RATE, f"{NAMA_VAR[c]}: {LABEL[c][baris[c]]}", r))
    pos = sorted([k for k in kandidat if k[0] > 0.02], reverse=True)[:3]
    neg = sorted([k for k in kandidat if k[0] < -0.02])[:3]
    return pos, neg

def kartu_hasil(p, model, baris):
    kat, warna = kategori_prospek(p)
    pos, neg = pola_historis(baris)
    li = lambda xs, c: "".join(
        f'<li style="color:{c}">{t} <span style="color:#64748B">({r:.0%} berlangganan secara historis)</span></li>'
        for _, t, r in xs) or '<li style="color:#64748B">Tidak ada pola menonjol</li>'
    harapan = p * NILAI_AWAL - baris["campaign"] * ASUMSI["biaya"]
    return f'''
    <div class="hasil" style="border-top:8px solid {warna}">
      <span class="badge" style="background:{warna}">{kat}</span>
      <div class="skor" style="color:{warna}">{p:.0%}</div>
      <div class="ket">peluang berlangganan deposito menurut <b>{model}</b>,
        sekitar <b>{angka(p / BASE_RATE, 1)}×</b> rata-rata nasabah ({persen_id(BASE_RATE)})</div>
      <div class="rek">{REKOMENDASI[kat]}<br><b>Perkiraan laba: {euro(harapan, 2)}</b>
        ({persen_id(p)} × {euro(NILAI_AWAL)} dikurangi {baris["campaign"]} kontak × {euro(ASUMSI["biaya"])}, asumsi awal)</div>
      <div class="dua">
        <div><h4>Pola historis yang mendukung</h4><ul>{li(pos, "#047857")}</ul></div>
        <div><h4>Pola historis yang menghambat</h4><ul>{li(neg, "#B45309")}</ul></div>
      </div>
    </div>'''

HARI_MAKS = dict(zip(BLN, [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]))

def periksa_nasabah(b):
    """Tolak input yang mustahil atau saling bertentangan."""
    salah = []
    if any(b[c] is None for c in RAW_COLS):
        salah.append("semua kolom harus diisi")
    else:
        if b["day"] > HARI_MAKS[b["month"]]:
            salah.append(f"bulan {LABEL['month'][b['month']]} tidak memiliki tanggal {b['day']:.0f}")
        if b["campaign"] < 1: salah.append("jumlah kontak di kampanye ini minimal 1")
        if b["previous"] < 0: salah.append("jumlah kontak sebelumnya tidak boleh negatif")
        if b["pdays"] != -1 and b["pdays"] < 1:
            salah.append("hari sejak kontak terakhir harus -1 (belum pernah) atau minimal 1")
        if b["pdays"] == -1 and (b["previous"] > 0 or b["poutcome"] != "unknown"):
            salah.append("hari sejak kontak terakhir = -1 berarti belum pernah dihubungi, jadi jumlah kontak "
                         "sebelumnya harus 0 dan hasil kampanye sebelumnya harus 'Belum pernah'")
        if b["pdays"] >= 1 and b["previous"] == 0:
            salah.append("nasabah pernah dihubungi, jadi jumlah kontak sebelumnya minimal 1")
    if salah:
        raise gr.Error("Periksa input: " + "; ".join(salah) + ".")

def prediksi_satu(model_pilihan, age, job, marital, education, default, balance,
                  housing, loan, contact, day, month, campaign, pdays, previous, poutcome):
    baris = dict(zip(RAW_COLS, [age, job, marital, education, default, balance, housing, loan,
                                contact, day, month, campaign, pdays, previous, poutcome]))
    periksa_nasabah(baris)
    X = siapkan_fitur(pd.DataFrame([baris]).astype({c: float for c in KOL_NUM}))[FITUR]
    semua = {n: float(m.predict_proba(X)[0, 1]) for n, m in MODELS.items()}
    p = semua[model_pilihan]
    return kartu_hasil(p, model_pilihan, baris), fig_gauge(p, kategori_prospek(p)[1]), fig_bandingkan(semua)

# urutan mengikuti RAW_COLS
CONTOH_KUAT  = [26, "student", "single", "tertiary", "no", 2500, "no", "no", "cellular", 15, "mar", 1, 90, 2, "success"]
CONTOH_LEMAH = [45, "blue-collar", "married", "primary", "no", 150, "yes", "yes", "unknown", 15, "may", 6, -1, 0, "unknown"]

# ---------- Prediksi CSV ----------
KATEGORI = {c: set(df[c].unique()) for c in FITUR_KAT}
MODUS    = {c: df[c].mode()[0] for c in FITUR_KAT}
MEDIAN   = {c: float(df[c].median()) for c in KOL_NUM}
RENTANG  = {"age": (18, 120), "day": (1, 31), "campaign": (1, np.inf), "pdays": (-1, np.inf),
            "previous": (0, np.inf), "balance": (-np.inf, np.inf)}

def bersihkan_csv(d):
    """Perbaiki nilai kosong/tidak valid dan catat setiap perbaikan per baris."""
    b, catatan = d[RAW_COLS].copy(), [[] for _ in range(len(d))]
    for c in KOL_NUM:
        v = pd.to_numeric(b[c], errors="coerce").astype(float)
        lo, hi = RENTANG[c]
        rusak = ~(v.between(lo, hi) & np.isfinite(v))
        b[c] = v.where(~rusak, MEDIAN[c])
        for i in np.where(rusak)[0]: catatan[i].append(f"{c} diisi {MEDIAN[c]:g}")
    for c in FITUR_KAT:
        v = b[c].astype("string").str.strip().str.lower()
        rusak = ~v.isin(KATEGORI[c]).fillna(False).astype(bool)
        isi = "unknown" if "unknown" in KATEGORI[c] else MODUS[c]
        b[c] = v.where(~rusak, isi).astype(object)
        for i in np.where(rusak)[0]: catatan[i].append(f"{c} diisi {isi}")
    return b, ["; ".join(x) for x in catatan]

def prediksi_banyak(file, model_pilihan, ambang):
    if file is None:
        raise gr.Error("Silakan upload file CSV terlebih dahulu.")
    try:
        d = baca(file if isinstance(file, str) else file.name)
    except Exception:
        raise gr.Error("File tidak bisa dibaca. Pastikan formatnya CSV dan tidak kosong.")
    d.columns = [str(c).strip().lower() for c in d.columns]
    kurang = [c for c in RAW_COLS if c not in d.columns]
    if kurang:
        raise gr.Error("Kolom berikut tidak ada di CSV: " + ", ".join(kurang))
    if len(d) == 0:
        raise gr.Error("CSV hanya berisi judul kolom, belum ada data nasabah.")
    d = d.reset_index(drop=True)
    b, catatan = bersihkan_csv(d)
    p = MODELS[model_pilihan].predict_proba(siapkan_fitur(b)[FITUR])[:, 1]
    out = d.copy()
    out["peluang_berlangganan"] = p.round(4)
    out["kategori_prospek"] = [kategori_prospek(v)[0] for v in p]
    out["keputusan"] = np.where(p >= ambang, "Hubungi", "Tidak prioritas")
    out["catatan_data"] = catatan
    out = out.sort_values("peluang_berlangganan", ascending=False)
    path = os.path.join(tempfile.mkdtemp(), "hasil_prediksi_pemasaran.csv")
    out.to_csv(path, index=False)

    n = len(out); n_t = int((out["kategori_prospek"] == "Prospek Tinggi").sum())
    n_h = int((out["keputusan"] == "Hubungi").sum()); n_c = sum(bool(x) for x in catatan)
    info = (f'<div class="callout"><b>{angka(n_c)} baris memiliki data kosong atau tidak dikenali.</b> '
            'Nilainya diganti median, modus, atau <code>unknown</code> agar tetap bisa diprediksi. '
            'Rinciannya ada di kolom <code>catatan_data</code>, jadi periksa dulu sebelum skornya dipakai.</div>') if n_c else ""
    ringkas = f'''
    <div class="kpis kpis3">
      {_kartu(angka(n), "nasabah diproses")}
      {_kartu(angka(n_t), f"prospek tinggi ({persen_id(n_t / n)})", C_TINGGI)}
      {_kartu(angka(n_h), f"direkomendasikan dihubungi pada ambang {angka(ambang, 2)}", "#7C3AED")}
    </div>{info}'''
    awal = ["peluang_berlangganan", "kategori_prospek", "keputusan", "catatan_data"]
    return (ringkas, out[awal + [c for c in out.columns if c not in awal]].head(500),
            path, gr.update(visible=True))

_pos = raw_test[y_test.values == 1].sample(15, random_state=1)
_neg = raw_test[y_test.values == 0].sample(35, random_state=1)
pd.concat([_pos, _neg]).sample(frac=1, random_state=2)[RAW_COLS].to_csv("contoh_nasabah.csv", index=False)

# ---------- Perbandingan model ----------
def fig_roc():
    fig = go.Figure()
    for n, p in PROBA_TEST.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{n} (AUC {angka(AUC[n], 3)})",
                        line=dict(color=WARNA_MODEL[n], width=3))
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Acak", line=dict(color="#94A3B8", dash="dash"))
    fig.update_xaxes(title="False positive rate"); fig.update_yaxes(title="True positive rate")
    return rapikan(fig, 400, "Kurva ROC")

def fig_pr():
    fig = go.Figure()
    for n, p in PROBA_TEST.items():
        pr, rc, _ = precision_recall_curve(y_test, p)
        fig.add_scatter(x=rc, y=pr, mode="lines", name=f"{n} (AP {angka(AP[n], 3)})",
                        line=dict(color=WARNA_MODEL[n], width=3))
    fig.add_hline(y=y_test.mean(), line_dash="dash", line_color="#94A3B8",
                  annotation_text="acak", annotation_position="top right")
    fig.update_xaxes(title="Recall"); fig.update_yaxes(title="Presisi", range=[0, 1.02])
    return rapikan(fig, 400, "Kurva Precision-Recall")

def fig_metrik(t):
    metrik = ["Akurasi", "Presisi", "Recall", "F1-score", "ROC-AUC"]
    fig = go.Figure()
    for _, r in t.iterrows():
        fig.add_bar(name=r["Model"], x=metrik, y=[r[m] for m in metrik], marker_color=WARNA_MODEL[r["Model"]],
                    text=[f"{r[m] * 100:.0f}" for m in metrik], textposition="outside", textangle=0)
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1.1], tickformat=".0%")
    return rapikan(fig, 400, "Perbandingan metrik (%)")

def fig_confusion(ambang):
    fig = make_subplots(rows=1, cols=3, subplot_titles=list(PROBA_TEST.keys()))
    for i, (n, p) in enumerate(PROBA_TEST.items(), 1):
        cm = confusion_matrix(y_test, (p >= ambang).astype(int))
        fig.add_trace(go.Heatmap(
            z=cm, x=["Tidak", "Ya"], y=["Tidak", "Ya"],
            colorscale=[[0, "#FFFFFF"], [1, WARNA_MODEL[n]]], showscale=False,
            text=[[angka(v) for v in r] for r in cm], texttemplate="%{text}", textfont=dict(size=18),
            hovertemplate="Aktual %{y}<br>Prediksi %{x}<br>%{text}<extra></extra>"), row=1, col=i)
        fig.update_yaxes(autorange="reversed", row=1, col=i)
        fig.update_xaxes(title="Prediksi", row=1, col=i)
    fig.update_yaxes(title="Aktual", col=1)
    fig = rapikan(fig, 380)
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=30))
    return fig

def perbarui_perbandingan(ambang):
    t = tabel_metrik(ambang)
    tampil = t.copy()
    for c in tampil.columns[1:]:
        tampil[c] = tampil[c].map(lambda v: angka(v, 3) if c == "ROC-AUC" else persen_id(v))
    f1 = t.loc[t["F1-score"].idxmax()]; rec = t.loc[t["Recall"].idxmax()]
    teks = (f"**Pada ambang {angka(ambang, 2)}:** F1 tertinggi **{f1['Model']}** ({persen_id(f1['F1-score'])}), "
            f"recall tertinggi **{rec['Model']}** ({persen_id(rec['Recall'])}). "
            f"Sebagai pembanding, menebak \"tidak\" untuk semua nasabah menghasilkan akurasi {persen_id(BASELINE_AKURASI)}, "
            f"jadi akurasi di atas angka itu baru bermakna bila recall dan presisi juga memadai.")
    return teks, tampil, fig_metrik(t), fig_confusion(ambang)

def kartu_ketahanan():
    baris = [("Dipakai di dashboard", AUC["Random Forest"], "Pembagian acak, tanpa <code>duration</code>."),
             ("Ditambah <code>duration</code>", AUC_DURASI, "Naik semu. Lama telepon baru diketahui setelah panggilan selesai, jadi kolom ini tidak dipakai."),
             ("Tanpa info kontak terakhir", AUC_TANPA_KONTAK, "Kemampuan model sebelum bulan, tanggal, jenis, dan jumlah kontak diketahui."),
             ("Latih masa lalu, uji masa berikutnya", AUC_WAKTU,
              f"Lebih rendah karena kondisi kampanye berubah: {persen_id(RATE_AWAL)} berlangganan di periode awal, {persen_id(RATE_AKHIR)} di periode akhir.")]
    isi = "".join(f"<tr><td>{a}</td><td><b>{angka(b, 3)}</b></td><td>{c}</td></tr>" for a, b, c in baris)
    return f'''<div class="callout"><b>Seberapa tahan model ini?</b> (ROC-AUC Random Forest)
      <table class="uji"><tr><th>Pengujian</th><th>AUC</th><th>Arti</th></tr>{isi}</table>
      Kesimpulan: model perlu dilatih ulang secara berkala bila dipakai pada kampanye nyata.</div>'''

# ---------- Faktor penentu ----------
def fig_importance():
    s = IMPORTANCE.head(12).iloc[::-1]
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=WARNA_MODEL["Random Forest"]))
    fig.update_xaxes(title="Importance (kategori digabung per variabel)")
    return rapikan(fig, 460, "Random Forest: 12 faktor terpenting")

def fig_koefisien():
    pipe = MODELS["Logistic Regression"]
    asli = pipe.named_steps["prep"].get_feature_names_out()
    koef = pipe.named_steps["model"].coef_[0]
    pairs = [(nama_cantik(f), c) for f, c in zip(asli, koef) if f.startswith("num__")]
    s = pd.Series([c for _, c in pairs], index=[n for n, _ in pairs]).sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h",
                           marker_color=[C_RENDAH if v < 0 else C_TINGGI for v in s.values]))
    fig.update_xaxes(title="Koefisien terstandarisasi")
    return rapikan(fig, 440, "Logistic Regression: arah pengaruh faktor numerik")

def _importance():
    pipe = MODELS["Random Forest"]
    nm = [nama_cantik(f) for f in pipe.named_steps["prep"].get_feature_names_out()]
    s = pd.Series(pipe.named_steps["model"].feature_importances_, index=nm).groupby(level=0).sum()
    return s.sort_values(ascending=False)

IMPORTANCE = _importance()
FAKTOR_12 = list(IMPORTANCE.index[:12])
_X = siapkan_fitur(df)
_KOLOM = {**{nama_cantik(c): c for c in FITUR_NUM}, **{v: k for k, v in NAMA_VAR.items()}}

def data_faktor(nama):
    """Kembalikan (nilai, apakah_kategori). Kolom ya/tidak diperlakukan sebagai 1/0."""
    c = _KOLOM[nama]
    if c not in FITUR_KAT:
        return _X[c].astype(float), False
    if set(_X[c].unique()) <= {"yes", "no"}:
        return (_X[c] == "yes").astype(float), False
    return _X[c], True

def cramers_v(a, b):
    t = pd.crosstab(a, b)
    chi2, p = chi2_contingency(t, correction=False)[:2]
    return np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1))), p

def rasio_korelasi(kat, x):
    rata = x.groupby(kat).transform("mean")
    return np.sqrt(((rata - x.mean()) ** 2).sum() / ((x - x.mean()) ** 2).sum())

def korelasi(a, kat_a, b, kat_b):
    if kat_a and kat_b: return cramers_v(a, b)[0]
    if kat_a: return rasio_korelasi(a, b)
    if kat_b: return rasio_korelasi(b, a)
    return pearsonr(a, b)[0]

def kekuatan(r):
    r = abs(r)
    return "Sangat lemah" if r < 0.1 else "Lemah" if r < 0.3 else "Sedang" if r < 0.5 else "Kuat"

def hitung_korelasi_target():
    baris = []
    for n in FAKTOR_12:
        v, kat = data_faktor(n)
        if kat:
            r, p = cramers_v(v, y_all)
            per_kat = {k: pearsonr((v == k).astype(float), y_all)[0] for k in v.unique()}
            k = max(per_kat, key=lambda z: abs(per_kat[z]))
            ket = f"{LABEL[_KOLOM[n]][k]} ({'+' if per_kat[k] > 0 else '-'}{angka(abs(per_kat[k]), 3)})"
            jenis, arah = "Cramér's V", "Tanpa arah"
        else:
            r, p = pearsonr(v, y_all)
            jenis, arah, ket = "Pearson r", "Positif" if r > 0 else "Negatif", "–"
        baris.append({"Faktor": n, "Koefisien": r, "Jenis": jenis, "Arah": arah, "Kekuatan": kekuatan(r),
                      "p": p, "Kategori paling berpengaruh (r)": ket, "Importance": IMPORTANCE[n]})
    t = pd.DataFrame(baris)
    return t.loc[t["Koefisien"].abs().sort_values(ascending=False).index].reset_index(drop=True)

KORELASI = hitung_korelasi_target()

_d = {n: data_faktor(n) for n in FAKTOR_12}
MATRIKS_KORELASI = pd.DataFrame(
    [[1.0 if a == b else korelasi(*_d[a], *_d[b]) for b in FAKTOR_12] for a in FAKTOR_12],
    index=FAKTOR_12, columns=FAKTOR_12)

def fig_korelasi_target():
    t = KORELASI.iloc[::-1]
    warna = [WARNA_MODEL["Logistic Regression"] if j != "Pearson r" else C_TINGGI if r > 0 else C_KELUAR
             for r, j in zip(t["Koefisien"], t["Jenis"])]
    fig = go.Figure(go.Bar(
        x=t["Koefisien"], y=t["Faktor"], orientation="h", marker_color=warna, customdata=t["Jenis"],
        text=[("+" if r > 0 and j == "Pearson r" else "-" if r < 0 else "") + angka(abs(r), 3)
              for r, j in zip(t["Koefisien"], t["Jenis"])], textposition="outside",
        hovertemplate="%{y}<br>%{customdata}: %{x:.3f}<extra></extra>"))
    m = t["Koefisien"].abs().max()
    fig.update_xaxes(title="Koefisien korelasi dengan deposito", range=[min(t["Koefisien"].min(), 0) - m * .25, m * 1.2],
                     zeroline=True, zerolinecolor="#64748B")
    return rapikan(fig, 460, "Korelasi 12 faktor dengan keputusan berlangganan")

def fig_matriks_korelasi():
    M = MATRIKS_KORELASI
    fig = go.Figure(go.Heatmap(
        z=M.values, x=M.columns, y=M.index, zmin=-1, zmax=1,
        colorscale=[[0, "#F87171"], [0.5, "#FFFFFF"], [1, "#2563EB"]], colorbar=dict(title="", thickness=12),
        text=[[("-" if round(v, 2) < 0 else "") + angka(abs(v), 2) for v in r] for r in M.values],
        texttemplate="%{text}", textfont=dict(size=12),
        hovertemplate="%{y} × %{x}<br>%{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed"); fig.update_xaxes(tickangle=-40)
    return rapikan(fig, 620, "Matriks korelasi antar 12 faktor")

def tabel_korelasi():
    t = KORELASI.copy()
    t["Koefisien"] = [("-" if r < 0 else "") + angka(abs(r), 3) for r in t["Koefisien"]]
    t["p-value"] = ["< 0,001" if p < 0.001 else angka(p, 3) for p in t["p"]]
    t["Importance"] = [angka(v, 3) for v in t["Importance"]]
    return t[["Faktor", "Koefisien", "Jenis", "Arah", "Kekuatan", "p-value",
              "Kategori paling berpengaruh (r)", "Importance"]]

def kartu_temuan_korelasi():
    a = KORELASI.iloc[0]
    M = MATRIKS_KORELASI.abs().where(np.triu(np.ones(MATRIKS_KORELASI.shape), 1).astype(bool)).stack()
    (p, q), v = M.idxmax(), M.max()
    n_lemah = int((KORELASI["Koefisien"].abs() < 0.3).sum())
    usia = KORELASI.set_index("Faktor").loc["Usia"] if "Usia" in FAKTOR_12 else None
    butir = [f"<b>{a['Faktor']}</b> paling kuat hubungannya dengan berlangganan ({angka(abs(a['Koefisien']), 3)}, {a['Kekuatan'].lower()}).",
             f"<b>{n_lemah} dari 12 faktor</b> berkorelasi di bawah 0,3. Tidak ada satu faktor yang cukup sendirian, sehingga model "
             "yang menggabungkan semuanya diperlukan.",
             f"<b>{p}</b> dan <b>{q}</b> saling tumpang tindih ({angka(v, 2)}), jadi pengaruh keduanya tidak boleh dibaca terpisah."]
    if usia is not None:
        butir.append(f"<b>Usia</b> korelasinya hanya {angka(usia['Koefisien'], 3)} tetapi importance-nya {angka(usia['Importance'], 3)}. Hubungannya "
                     "tidak lurus: usia muda dan 60+ sama-sama lebih sering berlangganan, dan pola seperti ini tidak tertangkap korelasi linear.")
    return '<div class="callout"><b>Temuan utama</b><ul style="margin:6px 0 0;padding-left:18px">' + "".join(f"<li>{b}</li>" for b in butir) + "</ul></div>"

CSS = '''
.gradio-container{max-width:1280px !important;margin:auto !important;background:#F3F6FA !important}
footer{display:none !important}
.hero{background:linear-gradient(120deg,#0B1F3A 0%,#2563EB 52%,#14B8A6 100%);border-radius:22px;padding:30px 34px;color:#fff;margin-bottom:6px}
.hero h1{margin:0 0 8px;font-size:32px;font-weight:800;letter-spacing:-.5px;color:#fff}
.hero p{margin:0;opacity:.93;font-size:15px;max-width:800px;line-height:1.55;color:#fff}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:22px}
.kpis3{grid-template-columns:repeat(3,1fr);margin:6px 0 12px}
.kpis4{margin:6px 0 12px}
.kpi{background:rgba(255,255,255,.15);border:1px solid rgba(255,255,255,.28);border-radius:14px;padding:13px 17px}
.kpi b{display:block;font-size:26px;font-weight:800;color:#fff}
.kpi span{font-size:12.5px;opacity:.92;color:#fff}
.kpi2{background:#fff;border-radius:14px;padding:14px 18px;box-shadow:0 2px 12px rgba(11,31,58,.07)}
.kpi2 b{display:block;font-size:26px;font-weight:800;color:#0B1F3A}
.kpi2 span{font-size:12.5px;color:#64748B}
button[role=tab]{font-weight:700 !important;font-size:15px !important}
button[role=tab][aria-selected=true]{color:#2563EB !important;border-color:#2563EB !important}
button.primary{background:linear-gradient(90deg,#2563EB,#7C3AED) !important;border:none !important;color:#fff !important;font-weight:700 !important;border-radius:12px !important}
.panel{background:#fff !important;border-radius:18px !important;padding:16px 18px !important;box-shadow:0 2px 14px rgba(11,31,58,.07) !important;border:none !important}
.sec{font-size:17px;font-weight:800;color:#0B1F3A;margin:2px 0 6px}
.hasil{background:#fff;border-radius:18px;padding:22px 24px;box-shadow:0 2px 14px rgba(11,31,58,.08)}
.hasil .badge{display:inline-block;color:#fff;font-weight:700;font-size:13px;padding:5px 14px;border-radius:999px}
.hasil .skor{font-size:64px;font-weight:800;line-height:1.05;margin:10px 0 0}
.hasil .ket{color:#64748B;font-size:14px;margin-bottom:12px}
.hasil .rek{background:#F1F5F9;border-radius:12px;padding:11px 14px;color:#0B1F3A;font-size:14px;line-height:1.5;margin-bottom:12px}
.hasil .dua{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.hasil h4{margin:0 0 4px;font-size:14px;color:#0B1F3A}
.hasil ul{margin:0;padding-left:18px;font-size:13px;line-height:1.6}
.kosong{background:#fff;border-radius:18px;padding:40px 24px;text-align:center;color:#64748B;box-shadow:0 2px 14px rgba(11,31,58,.07)}
.callout{background:#FFFBEB;border-left:6px solid #F59E0B;border-radius:12px;padding:14px 18px;color:#0B1F3A;font-size:14px;line-height:1.6;margin-top:6px}
.uji{width:100%;border-collapse:collapse;margin:8px 0;font-size:13px}
.uji th,.uji td{text-align:left;padding:6px 8px;border:none !important;border-bottom:1px solid #FDE68A !important;vertical-align:top;color:#0B1F3A}
.legenda{font-size:13px;color:#0B1F3A;padding:0 4px}
.legenda i{display:inline-block;width:12px;height:12px;border-radius:3px;margin:0 6px 0 14px;vertical-align:-1px}
.foot{text-align:center;color:#64748B;font-size:12.5px;padding:14px 0 4px}
@media (max-width:760px){.kpis,.kpis4{grid-template-columns:repeat(2,1fr)}.kpis3{grid-template-columns:1fr}.hasil .dua{grid-template-columns:1fr}}
'''
HEAD = '''
<script>
(function(){var u=new URL(window.location.href);
if(u.searchParams.get("__theme")!=="light"){u.searchParams.set("__theme","light");window.location.replace(u.toString());}})();
</script>
'''
TEMA = gr.themes.Soft(
    primary_hue=gr.themes.colors.blue, secondary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Plus Jakarta Sans"), "ui-sans-serif", "sans-serif"])

HERO = f'''
<div class="hero">
  <h1>Dashboard Keuangan Kampanye Deposito</h1>
  <p>Pantau pendapatan, biaya, laba, dan arus kas kampanye deposito berjangka, lalu gunakan model prediksi
  untuk menentukan nasabah mana yang layak dihubungi agar anggaran tidak terbuang.</p>
  {kartu_kpi()}
</div>'''

KOSONG = '<div class="kosong">Isi data nasabah di sebelah kiri, lalu klik <b>Prediksi prospek</b>.<br>Atau coba tombol contoh nasabah di atas.</div>'

def panel_plot(fig=None):
    with gr.Column(elem_classes="panel"):
        return gr.Plot(fig, show_label=False)

with gr.Blocks(title="Dashboard Keuangan Kampanye Deposito") as demo:
    gr.HTML(HERO)

    with gr.Tabs():
        # ---------------- Tab 1: analisis keuangan ----------------
        with gr.Tab("Analisis Keuangan"):
            with gr.Column(elem_classes="panel"):
                gr.Markdown(f"Hasil dihitung pada {angka(N_UJI)} nasabah data uji yang tidak dipakai melatih model. "
                            "**Biaya, nominal, margin, dan tenor adalah asumsi**, silakan sesuaikan.")
                with gr.Row():
                    model_sim = gr.Radio(list(MODELS.keys()), value=MODEL_TERBAIK, label="Model")
                    persen = gr.Slider(5, 100, value=PERSEN_AWAL, step=5, label="Persentase nasabah yang dihubungi")
                with gr.Row():
                    biaya = gr.Number(value=ASUMSI["biaya"], label="Biaya per kontak (€)")
                    nominal = gr.Number(value=ASUMSI["nominal"], label="Nominal deposito rata-rata (€)")
                    margin = gr.Number(value=ASUMSI["margin"], label="Margin bunga bersih per tahun (%)")
                    tenor = gr.Slider(1, 36, value=ASUMSI["tenor"], step=1, label="Tenor (bulan)")
                riil = gr.Checkbox(value=True, label=f"Hitung semua kontak yang benar-benar terjadi (rata-rata {angka(df['campaign'].mean(), 2)} "
                                                     "per nasabah). Bila dimatikan, dihitung 1 kontak per nasabah.")
            kpi_sim = gr.HTML()
            saran = gr.Markdown()
            with gr.Tabs():
                with gr.Tab("Laba dan target"):
                    tabel_sken = gr.Dataframe(interactive=False, label="Perbandingan skenario", wrap=True)
                    with gr.Row():
                        plot_gains = panel_plot()
                        plot_laba = panel_plot()
                with gr.Tab("Arus kas dan risiko"):
                    kpi_kas = gr.HTML()
                    plot_kas = panel_plot()
                    with gr.Row():
                        plot_roi = panel_plot()
                        plot_sens = panel_plot()
                    gr.Markdown("Biaya keluar pada bulan kontak, margin bunga masuk merata selama tenor mulai bulan berikutnya. "
                                "Grafik ROI hanya memuat bulan dengan minimal 10 nasabah. Belum termasuk pajak, gaji tetap, dan penarikan deposito sebelum jatuh tempo.")
            masukan_sim = [model_sim, persen, biaya, riil, nominal, margin, tenor]
            keluaran_sim = [kpi_sim, saran, tabel_sken, plot_gains, plot_laba, kpi_kas, plot_kas, plot_roi, plot_sens]
            gr.on([k.change for k in masukan_sim] + [demo.load], analisis, masukan_sim, keluaran_sim,
                  show_progress="hidden", trigger_mode="always_last")

        # ---------------- Tab 2: ringkasan data ----------------
        with gr.Tab("Ringkasan Data"):
            with gr.Row():
                panel_plot(fig_komposisi())
                panel_plot(fig_poutcome())
            panel_plot(fig_waktu())
            with gr.Row():
                panel_plot(fig_job())
                panel_plot(fig_usia())
            with gr.Row():
                panel_plot(fig_saldo())
                with gr.Column(elem_classes="panel"):
                    gr.HTML('<div class="sec">Kualitas data</div>')
                    gr.Markdown(f"Tidak ada sel kosong dan {int(df.duplicated().sum())} baris duplikat. Nilai `unknown` "
                                "dipertahankan sebagai kategori sendiri.")
                    _q = KUALITAS[KUALITAS["Nilai unknown"] > 0].copy()
                    _q["% unknown"] = _q["% unknown"].map(lambda v: angka(v, 1) + "%")
                    _q["Nilai unknown"] = _q["Nilai unknown"].map(angka)
                    gr.Dataframe(_q, interactive=False, show_label=False)

        # ---------------- Tab 3: prediksi satu nasabah ----------------
        with gr.Tab("Prediksi Nasabah"):
            with gr.Row():
                b_kuat = gr.Button("Isi contoh prospek kuat", size="sm")
                b_lemah = gr.Button("Isi contoh prospek lemah", size="sm")
            with gr.Row(equal_height=False):
                with gr.Column(scale=5, elem_classes="panel"):
                    gr.HTML('<div class="sec">Model</div>')
                    model_pilihan = gr.Radio(list(MODELS.keys()), value=MODEL_TERBAIK,
                                             label="Model untuk keputusan utama", container=False)
                    gr.HTML('<div class="sec">Profil nasabah</div>')
                    with gr.Row():
                        age = gr.Slider(18, 95, value=40, step=1, label="Usia")
                        job = gr.Dropdown(JOB_CH, value="management", label="Pekerjaan")
                    with gr.Row():
                        marital = gr.Dropdown(MAR_CH, value="married", label="Status pernikahan")
                        education = gr.Dropdown(EDU_CH, value="secondary", label="Pendidikan")
                    gr.HTML('<div class="sec">Kondisi keuangan</div>')
                    with gr.Row():
                        balance = gr.Number(value=1500, precision=0, label="Saldo rata-rata tahunan (€)")
                        default = gr.Radio(YT_CH, value="no", label="Ada kredit macet?")
                    with gr.Row():
                        housing = gr.Radio(YT_CH, value="yes", label="Punya KPR?")
                        loan = gr.Radio(YT_CH, value="no", label="Punya pinjaman pribadi?")
                    gr.HTML('<div class="sec">Kontak kampanye ini</div>')
                    with gr.Row():
                        contact = gr.Dropdown(CON_CH, value="cellular", label="Jenis kontak")
                        month = gr.Dropdown(MON_CH, value="may", label="Bulan kontak")
                    with gr.Row():
                        day = gr.Slider(1, 31, value=15, step=1, label="Tanggal kontak")
                        campaign = gr.Number(value=2, precision=0, label="Jumlah kontak di kampanye ini")
                    gr.HTML('<div class="sec">Riwayat kampanye sebelumnya</div>')
                    with gr.Row():
                        pdays = gr.Number(value=-1, precision=0, label="Hari sejak kontak terakhir", info="-1 = belum pernah")
                        previous = gr.Number(value=0, precision=0, label="Jumlah kontak sebelumnya", info="0 = belum pernah")
                    poutcome = gr.Dropdown(POUT_CH, value="unknown", label="Hasil kampanye sebelumnya")
                    tombol = gr.Button("Prediksi prospek", variant="primary", size="lg")

                with gr.Column(scale=6):
                    hasil_html = gr.HTML(KOSONG)
                    with gr.Column(visible=False) as hasil_plot:
                        hasil_gauge = panel_plot()
                        hasil_bandingkan = panel_plot()

            semua_input = [age, job, marital, education, default, balance, housing, loan,
                           contact, day, month, campaign, pdays, previous, poutcome]
            tombol.click(lambda *a: (*prediksi_satu(*a), gr.update(visible=True)),
                         inputs=[model_pilihan] + semua_input,
                         outputs=[hasil_html, hasil_gauge, hasil_bandingkan, hasil_plot], api_name="prediksi_satu")
            b_kuat.click(lambda: CONTOH_KUAT, outputs=semua_input)
            b_lemah.click(lambda: CONTOH_LEMAH, outputs=semua_input)

        # ---------------- Tab 4: perbandingan model ----------------
        with gr.Tab("Perbandingan Model"):
            with gr.Column(elem_classes="panel"):
                ambang = gr.Slider(0.05, 0.60, value=0.20, step=0.05,
                                   label="Ambang keputusan (nasabah dianggap prospek jika peluang ≥ ambang)")
                ket_ambang = gr.Markdown()
                tabel_out = gr.Dataframe(interactive=False, show_label=False)
            with gr.Row():
                plot_metrik = panel_plot()
                panel_plot(fig_roc())
            with gr.Row():
                panel_plot(fig_pr())
                with gr.Column(elem_classes="panel"):
                    gr.HTML(kartu_ketahanan())
            plot_cm = panel_plot()
            gr.on([ambang.change, demo.load], perbarui_perbandingan, ambang,
                  [ket_ambang, tabel_out, plot_metrik, plot_cm], show_progress="hidden")

        # ---------------- Tab 5: faktor penentu ----------------
        with gr.Tab("Faktor dan Korelasi"):
            gr.Markdown("**Importance** menunjukkan seberapa besar peran faktor di dalam model. **Koefisien korelasi** menunjukkan "
                        "kuat dan arah hubungan langsung tiap faktor dengan keputusan berlangganan. "
                        "Keduanya menunjukkan hubungan, bukan sebab-akibat.")
            with gr.Row():
                panel_plot(fig_importance())
                with gr.Column(elem_classes="panel"):
                    gr.Plot(fig_korelasi_target(), show_label=False)
                    gr.HTML('<div class="legenda"><i style="background:#10B981"></i>positif<i style="background:#F87171"></i>negatif'
                            '<i style="background:#4F46E5"></i>kategori (Cramér&#39;s V, 0 sampai 1, tanpa arah)</div>')
            gr.HTML(kartu_temuan_korelasi())
            gr.Dataframe(tabel_korelasi(), interactive=False, label="Koefisien korelasi 12 faktor dengan deposito", wrap=True,
                         max_height=700, column_widths=["18%", "10%", "10%", "10%", "12%", "9%", "21%", "10%"])
            panel_plot(fig_matriks_korelasi())
            gr.Markdown("Matriks memakai Pearson *r* untuk angka dan ya/tidak, Cramér's V untuk pasangan kategori, dan rasio korelasi (eta) "
                        "untuk kategori dengan angka. Nilai minus hanya mungkin muncul pada Pearson *r*. "
                        "Batas kekuatan mengikuti Cohen (1988): 0,1 lemah, 0,3 sedang, 0,5 kuat.")
            panel_plot(fig_koefisien())

        # ---------------- Tab 6: CSV ----------------
        with gr.Tab("Prediksi Banyak (CSV)"):
            with gr.Column(elem_classes="panel"):
                gr.Markdown("Upload CSV berisi kolom: `" + "`, `".join(RAW_COLS) + "`. "
                            "Hasil diurutkan dari prospek terbaik dan bisa diunduh. "
                            "Isi kategori memakai istilah asli data (misalnya `management`, `may`). "
                            "Belum punya file? Unduh contoh di samping.")
                with gr.Row():
                    file_in = gr.File(label="Upload CSV", file_types=[".csv"])
                    gr.File(value="contoh_nasabah.csv", label="Contoh CSV (50 nasabah)")
                with gr.Row():
                    model_batch = gr.Dropdown(list(MODELS.keys()), value=MODEL_TERBAIK, label="Model")
                    ambang_batch = gr.Slider(0.05, 0.60, value=0.20, step=0.05, label="Ambang keputusan")
                tombol_batch = gr.Button("Prediksi semua nasabah", variant="primary")
            with gr.Column(visible=False) as hasil_batch:
                ringkas_out = gr.HTML()
                tabel_batch = gr.Dataframe(label="Hasil prediksi (500 baris teratas)", interactive=False)
                file_out = gr.File(label="Unduh hasil lengkap")
            tombol_batch.click(prediksi_banyak, [file_in, model_batch, ambang_batch],
                               [ringkas_out, tabel_batch, file_out, hasil_batch])

    gr.HTML('<div class="foot">Data: Moro, S., Rita, P., &amp; Cortez, P. (2014). Bank Marketing [Dataset]. '
            'UCI Machine Learning Repository. https://doi.org/10.24432/C5K306 (CC BY 4.0; bank di Portugal, 2008-2010). '
            'Data statis. Hasil bersifat pendukung keputusan, bukan satu-satunya dasar keputusan.</div>')

DI_COLAB = "google.colab" in sys.modules
if __name__ == "__main__":
    demo.launch(share=DI_COLAB, debug=DI_COLAB, theme=TEMA, css=CSS, head=HEAD)
