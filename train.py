"""Üç mimariyi (encoder / decoder / encoder-decoder) Türkçe film yorumu duygu analizinde
fine-tune eder ve test sonuçlarını results/results.json'a yazar.

Kullanım:
    python train.py --model berturk            # 3 deneyi de koşar
    python train.py --model gpt2 --exp Exp2    # tek deney
    python train.py --model all                # 9 deney (GPU şart, Colab A100'de ~1 saat)

Not: Orijinal çalışma Google Colab A100 üzerinde yapıldı. CPU/Apple Silicon'da mBART-50 pratik
değildir; BERTurk tek deney için bile on dakikalar sürer.
"""
from __future__ import annotations

import argparse
import gc
import json
import warnings
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    DataCollatorWithPadding,
    MBartForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    Trainer,
    TrainingArguments,
    set_seed,
)

from data import load_clean, split

warnings.filterwarnings("ignore")

RESULTS_PATH = Path(__file__).parent / "results" / "results.json"
OUTPUT_DIR = Path(__file__).parent / "checkpoints"
MAX_LENGTH = 128

MODELS = {
    "berturk": {
        "architecture": "Encoder (BERTurk)",
        "name": "dbmdz/bert-base-turkish-cased",
        "experiments": [
            {"experiment": "Exp1", "lr": 2e-5, "epochs": 3, "batch_size": 16, "weight_decay": 0.0},
            {"experiment": "Exp2", "lr": 1e-5, "epochs": 5, "batch_size": 16, "weight_decay": 0.01},
            {"experiment": "Exp3", "lr": 3e-5, "epochs": 3, "batch_size": 32, "weight_decay": 0.0},
        ],
    },
    "gpt2": {
        "architecture": "Decoder (GPT-2)",
        "name": "ytu-ce-cosmos/turkish-gpt2-medium",
        "experiments": [
            {"experiment": "Exp1", "lr": 2e-5, "epochs": 3, "batch_size": 8, "weight_decay": 0.01},
            {"experiment": "Exp2", "lr": 3e-5, "epochs": 4, "batch_size": 16, "weight_decay": 0.01},
            {"experiment": "Exp3", "lr": 5e-5, "epochs": 3, "batch_size": 8, "weight_decay": 0.01},
        ],
    },
    "mbart": {
        "architecture": "Enc-Dec (mBART-50)",
        "name": "facebook/mbart-large-50",
        "experiments": [
            {"experiment": "Exp1", "lr": 5e-5, "epochs": 1, "batch_size": 4, "weight_decay": 0.01},
            {"experiment": "Exp2", "lr": 1e-4, "epochs": 2, "batch_size": 4, "weight_decay": 0.05},
            {"experiment": "Exp3", "lr": 3e-5, "epochs": 3, "batch_size": 4, "weight_decay": 0.01},
        ],
    },
}


def device_name() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def classification_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds), "f1": f1_score(labels, preds)}


def common_args(cls, exp: dict, out_dir: Path, **extra):
    return cls(
        output_dir=str(out_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        learning_rate=exp["lr"],
        per_device_train_batch_size=exp["batch_size"],
        per_device_eval_batch_size=exp["batch_size"],
        num_train_epochs=exp["epochs"],
        weight_decay=exp["weight_decay"],
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=torch.cuda.is_available(),
        report_to="none",
        **extra,
    )


# --------------------------------------------------------------------------- encoder / decoder
def run_classifier(key: str, exp: dict, train_df, dev_df, test_df) -> dict:
    """BERTurk ve GPT-2: AutoModelForSequenceClassification + Trainer."""
    cfg = MODELS[key]
    tokenizer = AutoTokenizer.from_pretrained(cfg["name"])
    if key == "gpt2":
        # GPT-2'nin pad token'ı yok; EOS'u pad yap ve decoder-only için soldan pad'le.
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

    def tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)

    to_ds = lambda df: Dataset.from_pandas(df[["text", "label"]], preserve_index=False).map(tok, batched=True)
    train_ds, dev_ds, test_ds = to_ds(train_df), to_ds(dev_df), to_ds(test_df)

    model = AutoModelForSequenceClassification.from_pretrained(cfg["name"], num_labels=2)
    if key == "gpt2":
        model.config.pad_token_id = tokenizer.pad_token_id

    trainer = Trainer(
        model=model,
        args=common_args(TrainingArguments, exp, OUTPUT_DIR / f"{key}_{exp['experiment']}"),
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=classification_metrics,
    )
    trainer.train()
    metrics = trainer.evaluate(test_ds)
    del trainer, model
    return metrics


# --------------------------------------------------------------------------- encoder-decoder
def run_seq2seq(key: str, exp: dict, train_df, dev_df, test_df) -> dict:
    """mBART-50: sınıflandırma, metinden-metne göreve çevrilir ("Sınıflandırma: ..." -> "olumlu"/"olumsuz")."""
    cfg = MODELS[key]
    tokenizer = AutoTokenizer.from_pretrained(cfg["name"], src_lang="tr_TR", tgt_lang="tr_TR")

    def to_ds(df):
        return Dataset.from_dict({
            "text": [f"Sınıflandırma: {t}" for t in df["text"]],
            "target": ["olumlu" if l == 1 else "olumsuz" for l in df["label"]],
        })

    def tok(batch):
        enc = tokenizer(batch["text"], max_length=MAX_LENGTH, truncation=True)
        enc["labels"] = tokenizer(text_target=batch["target"], max_length=8, truncation=True)["input_ids"]
        return enc

    train_ds, dev_ds, test_ds = (to_ds(d).map(tok, batched=True) for d in (train_df, dev_df, test_df))

    def metrics_fn(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        y_pred = [1 if "olumlu" in p.lower() else 0 for p in tokenizer.batch_decode(preds, skip_special_tokens=True)]
        y_true = [1 if "olumlu" in l.lower() else 0 for l in tokenizer.batch_decode(labels, skip_special_tokens=True)]
        return {"accuracy": accuracy_score(y_true, y_pred), "f1": f1_score(y_true, y_pred)}

    model = MBartForConditionalGeneration.from_pretrained(cfg["name"])
    trainer = Seq2SeqTrainer(
        model=model,
        args=common_args(
            Seq2SeqTrainingArguments, exp, OUTPUT_DIR / f"{key}_{exp['experiment']}",
            predict_with_generate=True, generation_max_length=8,
        ),
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        compute_metrics=metrics_fn,
    )
    trainer.train()
    metrics = trainer.evaluate(test_ds)
    del trainer, model
    return metrics


# --------------------------------------------------------------------------- results
def save_result(key: str, exp: dict, metrics: dict) -> None:
    data = json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else {"experiments": []}
    cfg = MODELS[key]
    row = {
        "architecture": cfg["architecture"],
        "model": cfg["name"],
        **exp,
        "test_f1": round(metrics["eval_f1"], 4),
        "test_accuracy": round(metrics["eval_accuracy"], 4),
    }
    data["experiments"] = [
        r for r in data["experiments"]
        if not (r["model"] == row["model"] and r["experiment"] == row["experiment"])
    ] + [row]
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=[*MODELS, "all"], required=True)
    parser.add_argument("--exp", choices=["Exp1", "Exp2", "Exp3"], help="Sadece bu deneyi koş")
    args = parser.parse_args()

    set_seed(42)
    print(f"Cihaz: {device_name()}")
    train_df, dev_df, test_df = split(load_clean())
    print(f"Split: train={len(train_df)} dev={len(dev_df)} test={len(test_df)}")

    keys = list(MODELS) if args.model == "all" else [args.model]
    for key in keys:
        for exp in MODELS[key]["experiments"]:
            if args.exp and exp["experiment"] != args.exp:
                continue
            print(f"\n>>> {MODELS[key]['architecture']} {exp['experiment']}  lr={exp['lr']} epochs={exp['epochs']}")
            runner = run_seq2seq if key == "mbart" else run_classifier
            metrics = runner(key, exp, train_df, dev_df, test_df)
            print(f"    Test  Acc={metrics['eval_accuracy']:.4f}  F1={metrics['eval_f1']:.4f}")
            save_result(key, exp, metrics)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"\nSonuçlar kaydedildi: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
