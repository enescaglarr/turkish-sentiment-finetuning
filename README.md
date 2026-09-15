# Turkish Sentiment Architectures — Encoder vs. Decoder vs. Encoder-Decoder

**Live demo:** https://enescaglar.com/#/demo/turkish-sentiment — on my [portfolio](https://enescaglar.com).

Three transformer architecture families — **BERTurk** (encoder-only), **Turkish GPT-2** (decoder-only) and
**mBART-50** (encoder-decoder) — fine-tuned head-to-head for sentiment classification on Turkish movie reviews,
plus a Streamlit web app that presents the results and serves a live demo.

| Architecture | Model | Best Test F1 |
|---|---|---|
| Encoder-only | `dbmdz/bert-base-turkish-cased` | **0.9395** |
| Encoder-decoder | `facebook/mbart-large-50` | 0.9117 |
| Decoder-only | `ytu-ce-cosmos/turkish-gpt2-medium` | 0.9114 |

3 hyperparameter configurations (learning rate × epochs) per architecture, 9 experiments in total, all evaluated
on the same held-out test split. The encoder-only BERTurk beat both other architectures in every configuration —
architecture choice mattered more than hyperparameter tuning.

## Quick start

```bash
git clone https://github.com/enescaglarr/Turkish-Sentiment-Architectures.git
cd Turkish-Sentiment-Architectures
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. No training is required — the demo model is downloaded from
Hugging Face on first launch (~450 MB).

The app has three tabs:

- **Live Demo** — classifies any Turkish text with `savasy/bert-base-turkish-sentiment-cased`
- **Dataset** — class balance, length distributions, most frequent words per class
- **Model Comparison** — results table and chart for all 9 experiments (read from `results/results.json`)

Real input/output pairs from the demo, with English translations, are collected in [demo.md](demo.md).

## Reproducing the experiments

```bash
python train.py --model berturk              # 3 BERTurk experiments
python train.py --model gpt2 --exp Exp2      # a single experiment
python train.py --model all                  # all 9 experiments
```

Results are written to `results/results.json`, which the web app reads automatically. The original runs were
done on a Google Colab A100 (~1 hour total); mBART-50 is not practical on CPU.

### Architecture-specific adaptations

- **BERTurk** — standard `AutoModelForSequenceClassification` + `Trainer`, no special handling needed.
- **GPT-2** — has no pad token by default: `pad_token = eos_token` and `padding_side = "left"`, since the
  classification head reads the last token of a causal model.
- **mBART-50** — not a native classifier, so the task was reframed as text-to-text: input
  `"Sınıflandırma: {review}"`, target `"olumlu"` / `"olumsuz"`, trained with `Seq2SeqTrainer` and
  `predict_with_generate`. The heaviest model by far; needed small batches and GPU memory cleanup between runs.

## Project layout

```
app.py            Streamlit web app
data.py           Data loading, cleaning, stratified 70/15/15 split (random_state=42)
train.py          Fine-tuning code for all three architectures
data/             tr_polarity.pos / .neg — raw reviews (ISO-8859-9)
results/          results.json — experiment results
demo.md           Real demo inputs/outputs with English translations
```

## Dataset

Turkish Movie Sentiment — 5,331 positive and 5,331 negative movie reviews from Beyazperde.
After removing empty and punctuation-only entries, 10,656 reviews remain (5,328 per class),
split 70/15/15 into train / dev / test with stratified sampling.

Erkin Demirtaş & Mykola Pechenizkiy, *Cross-Lingual Polarity Detection with Machine Translation*,
WISDOM @ KDD 2013. Source: <https://mpechen.win.tue.nl/projects/smm/Turkish_Movie_Sentiment.zip>

## Note on the demo model

The live demo uses `savasy/bert-base-turkish-sentiment-cased`, a separately pretrained Turkish BERT sentiment
model available on Hugging Face — not the checkpoints fine-tuned in this project. Both are BERTurk-family
encoder models, but not the same weights. This project's own fine-tuning results are in the *Model Comparison* tab.
