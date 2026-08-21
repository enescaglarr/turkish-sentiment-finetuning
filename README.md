# Türkçe Duygu Analizi — Encoder vs. Decoder vs. Encoder-Decoder

Türkçe film yorumları üzerinde üç transformer mimarisinin (**BERTurk** · **GPT-2** · **mBART-50**)
duygu sınıflandırması için fine-tune edilip karşılaştırıldığı çalışma ve onu sunan Streamlit web uygulaması.

| Mimari | Model | En iyi Test F1 |
|---|---|---|
| Encoder-only | `dbmdz/bert-base-turkish-cased` | **0.9395** |
| Encoder-decoder | `facebook/mbart-large-50` | 0.9117 |
| Decoder-only | `ytu-ce-cosmos/turkish-gpt2-medium` | 0.9114 |

Her mimari için 3 hiperparametre konfigürasyonu (öğrenme oranı × epoch), toplam 9 deney.
Encoder-only BERTurk tüm konfigürasyonlarda diğer iki mimariyi geçti.

## Çalıştırma

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Uygulama üç sekmeden oluşur:

- **Canlı Demo** — girilen metni `savasy/bert-base-turkish-sentiment-cased` ile sınıflandırır (ilk açılışta ~450 MB indirir)
- **Veri Seti** — sınıf dengesi, uzunluk dağılımları, en sık kelimeler
- **Model Karşılaştırması** — 9 deneyin sonuç tablosu ve grafiği (`results/results.json`)

## Deneyleri yeniden üretme

```bash
python train.py --model berturk              # 3 BERTurk deneyi
python train.py --model gpt2 --exp Exp2      # tek deney
python train.py --model all                  # 9 deney
```

Sonuçlar `results/results.json`'a yazılır; web sayfası bunu okur. Orijinal koşu Google Colab A100 üzerinde yapıldı
(~1 saat); mBART-50 CPU'da pratik değildir.

## Dosyalar

```
app.py            Streamlit arayüzü
data.py           Veri yükleme, temizleme, stratified 70/15/15 split (random_state=42)
train.py          Üç mimarinin fine-tuning kodu
data/             tr_polarity.pos / .neg (ham veri, ISO-8859-9)
results/          results.json — deney sonuçları
```

## Veri seti

Turkish Movie Sentiment — 5331 olumlu + 5331 olumsuz Beyazperde film yorumu.
Erkin Demirtaş & Mykola Pechenizkiy, *Cross-Lingual Polarity Detection with Machine Translation*, WISDOM @ KDD 2013.
Kaynak: <https://mpechen.win.tue.nl/projects/smm/Turkish_Movie_Sentiment.zip>

## Not

Canlı demodaki model, bu çalışmada eğitilen ağırlıklar değil, Hugging Face'te hazır bulunan ayrı bir BERTurk
duygu modelidir. Bu çalışmanın kendi fine-tune sonuçları *Model Karşılaştırması* sekmesindedir.
