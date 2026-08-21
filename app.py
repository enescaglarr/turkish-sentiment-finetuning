"""Türkçe Duygu Analizi — Streamlit web arayüzü.

    streamlit run app.py

Sekmeler: canlı demo · veri seti keşfi (EDA) · encoder / decoder / encoder-decoder karşılaştırması.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from data import load_clean, load_raw, split, top_words

RESULTS_PATH = Path(__file__).parent / "results" / "results.json"
DEMO_MODEL = "savasy/bert-base-turkish-sentiment-cased"

st.set_page_config(page_title="Türkçe Duygu Analizi", layout="wide")
st.title("Türkçe Duygu Analizi")
st.caption("Encoder vs. Decoder vs. Encoder-Decoder — Türkçe film yorumları üzerinde fine-tuning karşılaştırması")

tab_demo, tab_data, tab_results = st.tabs(["Canlı Demo", "Veri Seti", "Model Karşılaştırması"])


# --------------------------------------------------------------------------- cached loaders
@st.cache_resource(show_spinner=False)
def load_pipeline():
    from transformers import pipeline
    return pipeline("sentiment-analysis", model=DEMO_MODEL)


@st.cache_data
def load_dataset():
    raw = load_raw()
    df = load_clean()
    train_df, dev_df, test_df = split(df)
    return raw, df, len(train_df), len(dev_df), len(test_df)


@st.cache_data
def load_results() -> pd.DataFrame:
    rows = json.loads(RESULTS_PATH.read_text())["experiments"]
    df = pd.DataFrame(rows).rename(columns={
        "architecture": "Mimari", "experiment": "Deney", "lr": "Learning Rate", "epochs": "Epoch",
        "batch_size": "Batch", "weight_decay": "Weight Decay", "test_f1": "Test F1", "test_accuracy": "Test Acc",
    })
    return df.sort_values("Test F1", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- 1) demo
with tab_demo:
    st.markdown(
        f"Girdiğiniz metnin duygusunu **BERTurk** tabanlı `{DEMO_MODEL}` modeliyle tahmin eder. "
        "İlk çalıştırmada model indirilir (~450 MB)."
    )
    text = st.text_area(
        "Analiz edilecek metin",
        placeholder="Örneğin: Bu ürünün kargo hızı harika, kesinlikle tavsiye ederim.",
        height=140,
    )
    if st.button("Duyguyu Analiz Et", type="primary"):
        if not text.strip():
            st.warning("Lütfen önce bir metin girin.")
        else:
            try:
                with st.spinner("Model yükleniyor / metin inceleniyor..."):
                    pred = load_pipeline()(text)[0]
            except Exception as e:  # noqa: BLE001
                st.error(f"Model yüklenemedi: {e}")
                st.stop()
            label, score = pred["label"].lower(), pred["score"]
            if label == "positive":
                st.success("### SONUÇ: OLUMLU")
                st.progress(score, text=f"Olumluluk oranı: %{score * 100:.2f}")
            else:
                st.error("### SONUÇ: OLUMSUZ")
                st.progress(score, text=f"Olumsuzluk oranı: %{score * 100:.2f}")
            with st.expander("Teknik detaylar"):
                st.write(f"**Model:** `{DEMO_MODEL}`  \n**Ham etiket:** `{pred['label']}`  \n**Güven:** `{score:.4f}`")
    st.info(
        "Bu demo, bu çalışmada fine-tune edilen ağırlıklar değil, Hugging Face'te hazır bulunan ayrı bir "
        "BERTurk duygu modeli kullanır. Kendi deneylerinin sonuçları *Model Karşılaştırması* sekmesinde.",
    )


# --------------------------------------------------------------------------- 2) dataset / EDA
with tab_data:
    raw, df, n_train, n_dev, n_test = load_dataset()
    st.markdown(
        "**Turkish Movie Sentiment** — Demirtaş & Pechenizkiy (2013). Beyazperde film yorumları, "
        "olumlu / olumsuz etiketli, mükemmel dengeli."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ham örnek", f"{len(raw):,}")
    c2.metric("Temiz örnek", f"{len(df):,}", delta=f"{len(df) - len(raw)} elendi")
    c3.metric("Olumlu / Olumsuz", f"{int(df['label'].sum()):,} / {int((df['label'] == 0).sum()):,}")
    c4.metric("Train / Dev / Test", f"{n_train} / {n_dev} / {n_test}")

    st.caption("Temizlik: boş ya da sadece noktalama/sayı içeren satırlar atıldı. Bölme: stratified 70/15/15, random_state=42.")

    with st.expander("Örnek satırlar"):
        st.dataframe(df.sample(8, random_state=0)[["text", "label"]], width='stretch', hide_index=True)

    st.subheader("Uzunluk dağılımı")
    st.dataframe(
        df.groupby("label")[["char_length", "word_length"]].describe().round(1).rename(index={0: "olumsuz", 1: "olumlu"}),
        width='stretch',
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, (lab, name) in zip(axes, [(1, "Olumlu"), (0, "Olumsuz")]):
        ax.hist(df[df["label"] == lab]["word_length"], bins=40)
        ax.set_title(f"{name} — kelime sayısı")
        ax.set_xlabel("kelime")
    axes[0].set_ylabel("frekans")
    fig.tight_layout()
    st.pyplot(fig, width='stretch')

    st.subheader("En sık kelimeler")
    pos_top = top_words(df[df["label"] == 1]["text"])
    neg_top = top_words(df[df["label"] == 0]["text"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, top, name in zip(axes, [pos_top, neg_top], ["Olumlu", "Olumsuz"]):
        words, counts = zip(*top)
        ax.bar(words, counts)
        ax.set_title(f"{name} yorumlar")
        ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    st.pyplot(fig, width='stretch')
    common = {w for w, _ in pos_top} & {w for w, _ in neg_top}
    st.caption(f"Her iki sınıfta da sık geçen kelimeler (stopword niteliğinde): {', '.join(sorted(common))}")


# --------------------------------------------------------------------------- 3) results
with tab_results:
    res = load_results()
    st.markdown(
        "Aynı veri, aynı ön işleme, üç mimari, her biri için 3 hiperparametre konfigürasyonu — "
        "toplam **9 fine-tuning deneyi**, held-out test setinde F1 ile karşılaştırıldı."
    )
    best = res.iloc[0]
    c1, c2, c3 = st.columns(3)
    for col, arch in zip((c1, c2, c3), ["Encoder (BERTurk)", "Decoder (GPT-2)", "Enc-Dec (mBART-50)"]):
        sub = res[res["Mimari"] == arch]
        if sub.empty:
            col.metric(arch, "—")
            continue
        top = sub.iloc[0]
        col.metric(
            arch, f"F1 {top['Test F1']:.4f}",
            delta=f"{(top['Test F1'] - best['Test F1']) * 100:+.2f} puan" if top.name != best.name else "en iyi",
            delta_color="normal" if top.name != best.name else "off",
        )

    st.dataframe(
        res.style.highlight_max(subset=["Test F1"], props="font-weight:bold;background-color:#d4edda;color:#155724;")
        .format({"Learning Rate": "{:.0e}", "Test F1": "{:.4f}", "Test Acc": "{:.4f}"}),
        width='stretch', hide_index=True,
    )

    fig, ax = plt.subplots(figsize=(9, 3.4))
    colors = {"Encoder (BERTurk)": "#1f77b4", "Decoder (GPT-2)": "#ff7f0e", "Enc-Dec (mBART-50)": "#2ca02c"}
    labels = res["Mimari"].str.extract(r"\((.*)\)")[0] + " " + res["Deney"]
    ax.barh(labels[::-1], res["Test F1"][::-1], color=[colors[a] for a in res["Mimari"][::-1]])
    ax.set_xlim(0.85, 0.95)
    ax.set_xlabel("Test F1")
    for i, v in enumerate(res["Test F1"][::-1]):
        ax.text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=8)
    fig.tight_layout()
    st.pyplot(fig, width='stretch')

    with st.expander("Mimariye özgü uyarlamalar"):
        st.markdown(
            """
- **BERTurk** (`dbmdz/bert-base-turkish-cased`) — `AutoModelForSequenceClassification` + `Trainer`, ek bir uyarlama gerekmedi.
- **GPT-2** (`ytu-ce-cosmos/turkish-gpt2-medium`) — pad token tanımlı değil: `pad_token = eos_token`, `padding_side = "left"`. Sınıflandırma başlığı son token'dan okunduğu için soldan padding şart.
- **mBART-50** (`facebook/mbart-large-50`) — doğal bir sınıflandırıcı değil; görev metinden-metne çevrildi: girdi `"Sınıflandırma: {yorum}"`, hedef `"olumlu"` / `"olumsuz"`, `Seq2SeqTrainer` + `predict_with_generate`. En ağır model: küçük batch ve deneyler arası GPU bellek temizliği gerekti.

**Sonuç:** Encoder-only BERTurk her konfigürasyonda diğer iki mimarinin hepsini geçti (en iyi 0.9395 F1). Sınıflandırma için mimari tercihi, hiperparametre ayarından daha belirleyici oldu.
            """
        )
    st.caption(
        "sonuçlar deneylerin Google Colab A100 üzerindeki orijinal koşusundan. "
        "Yeniden üretmek için: `python train.py --model all` (sonuçlar `results/results.json`'a yazılır, bu sayfa otomatik güncellenir)."
    )
