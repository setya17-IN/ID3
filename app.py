import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import streamlit as st
from sklearn import tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

FITUR = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]

st.set_page_config(page_title="ID3 Iris", page_icon="🌳", layout="wide")


@st.cache_resource
def muat():
    """Memuat model ID3 yang sudah dilatih (tanpa training ulang)."""
    paket = joblib.load("id3_iris_model.joblib")
    df = pd.read_csv("Iris.csv")
    return df, paket


df, paket = muat()
tree_clf = paket["model"]
x_test, y_test = paket["x_test"], paket["y_test"]
tabel = paket["tabel_skenario"]
y_pred = tree_clf.predict(x_test)

st.title("🌳 Pohon Keputusan ID3 – Dataset Iris")

tab_eval, tab_pred = st.tabs(["Evaluasi Model", "Prediksi Data Baru"])

# ---------------- TAB 2: PERBANDINGAN SKENARIO ----------------
with tab_eval:
    st.subheader("Akurasi ID3 pada Tiap Skenario Train:Test")
    st.dataframe(tabel, width="stretch", hide_index=True)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(tabel["Skenario"], tabel["Akurasi (%)"], color="seagreen")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Akurasi (%)")
    ax.set_xlabel("Skenario (Train:Test)")
    for i, v in enumerate(tabel["Akurasi (%)"]):
        ax.text(i, v + 1, f"{v}", ha="center")
    ax.grid(axis="y", alpha=0.3)
    st.pyplot(fig)
    st.info("Model yang dipakai di aplikasi: skenario **80:20** "
            "(`criterion='entropy'`, `random_state=0`).")

# ---------------- TAB 3: EVALUASI ----------------
with tab_eval:
    st.divider()
    st.subheader("Evaluasi Model (Train:Test = 80:20)")
    st.metric("Akurasi Test", f"{accuracy_score(y_test, y_pred) * 100:.2f}%")

    kelas = tree_clf.classes_
    cm = confusion_matrix(y_test, y_pred, labels=kelas)
    fig2, ax2 = plt.subplots(figsize=(5.5, 4.5))
    ax2.imshow(cm, cmap="Blues")
    ax2.set_xticks(range(len(kelas)))
    ax2.set_yticks(range(len(kelas)))
    ax2.set_xticklabels(kelas, rotation=20)
    ax2.set_yticklabels(kelas)
    for i in range(len(kelas)):
        for j in range(len(kelas)):
            ax2.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax2.set_xlabel("Prediksi")
    ax2.set_ylabel("Aktual")
    ax2.set_title("Confusion Matrix")
    st.pyplot(fig2)

    st.subheader("Classification Report")
    laporan = classification_report(y_test, y_pred, zero_division=0, output_dict=True)
    st.dataframe(pd.DataFrame(laporan).T.round(2), width="stretch")

# ---------------- TAB 4: POHON ----------------
with tab_eval:
    st.divider()
    st.subheader("Visualisasi Decision Tree (criterion = entropy)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Kedalaman pohon", tree_clf.get_depth())
    c2.metric("Jumlah daun", tree_clf.get_n_leaves())
    c3.metric("Kriteria", tree_clf.criterion)

    fig3 = plt.figure(figsize=(16, 9))
    tree.plot_tree(tree_clf, feature_names=FITUR, class_names=list(tree_clf.classes_),
                   filled=True, ax=fig3.gca())
    st.pyplot(fig3)

    st.subheader("Aturan Pohon (teks)")
    st.code(tree.export_text(tree_clf, feature_names=FITUR))

    st.subheader("Tingkat Kepentingan Fitur")
    imp = pd.Series(tree_clf.feature_importances_, index=FITUR).sort_values()
    fig4, ax4 = plt.subplots(figsize=(7, 3))
    ax4.barh(imp.index, imp.values, color="seagreen")
    ax4.set_xlabel("Importance")
    st.pyplot(fig4)

# ---------------- TAB 5: PREDIKSI ----------------
with tab_pred:
    st.subheader("Prediksi Data Baru")
    st.write("Atur ukuran bunga, lalu lihat prediksi spesies dan jalur keputusannya.")
    kolom = st.columns(4)
    nilai = {}
    for kol, f in zip(kolom, FITUR):
        nilai[f] = kol.slider(f, float(df[f].min()), float(df[f].max()),
                              float(round(df[f].mean(), 1)), 0.1)
    data_baru = pd.DataFrame([nilai])[FITUR]
    hasil = tree_clf.predict(data_baru.values)[0]
    st.success(f"Prediksi spesies: **{hasil}**")
    st.dataframe(data_baru, width="stretch", hide_index=True)

    st.subheader("Jalur Keputusan")
    node_ids = tree_clf.decision_path(data_baru.values).indices
    t = tree_clf.tree_
    langkah = []
    for n in node_ids:
        if t.children_left[n] == t.children_right[n]:      # daun
            langkah.append(f"➡️ Daun: **{hasil}**")
        else:
            f = FITUR[t.feature[n]]
            v = data_baru[f].iloc[0]
            tanda = "≤" if v <= t.threshold[n] else ">"
            langkah.append(f"{f} = {v} {tanda} {t.threshold[n]:.2f}")
    for i, s in enumerate(langkah, 1):
        st.markdown(f"{i}. {s}")
