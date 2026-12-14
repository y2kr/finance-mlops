from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

import mlflow
import mlflow.transformers
import torch
import torch.nn.functional as F
import transformers
from mlflow import MlflowClient
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from finance_mlops.baseline import (
    ALL_AGREE,
    DATA_DIR,
    MODEL_NAME,
    SEVENTYFIVE_AGREE,
    SIXTYSIX_AGREE,
    TRACKING_URI,
    evaluate,
    load_phrasebank,
)

log = logging.getLogger("finetune")

BASE_MODEL = os.environ.get("FINETUNE_BASE_MODEL", "FacebookAI/roberta-large")
REVISION = os.environ.get("FINETUNE_REVISION", "722cf37b1afa9454edce342e7895e588b6ff1d59")
HF_REPO = os.environ.get("HF_REPO_ID")
MAX_LEN = 128
SEED = 42
BATCH_SIZE = 16
LEARNING_RATE = 1e-5
EPOCHS = 6
WARMUP_RATIO = 0.15
WEIGHT_DECAY = 0.01
LABEL_SMOOTHING = 0.05
VAL_SIZE = 0.15
GATE_MACRO = 0.692
GATE_BEARISH = 0.525
LABELS = ("bearish", "bullish", "neutral")
LABEL2ID = {label: i for i, label in enumerate(LABELS)}


class HeadlineDataset(torch.utils.data.Dataset):
    def __init__(self, texts: list[str], labels: list[str], tokenizer):
        enc = tokenizer(texts, truncation=True, max_length=MAX_LEN)
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = [LABEL2ID[label] for label in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict:
        return {
            "input_ids": self.input_ids[i],
            "attention_mask": self.attention_mask[i],
            "labels": self.labels[i],
        }


def finetune_split(
    data_dir: Path,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    eval_rows = load_phrasebank(data_dir / ALL_AGREE)
    held_out = {t for t, _ in eval_rows}
    rows_75 = [r for r in load_phrasebank(data_dir / SEVENTYFIVE_AGREE) if r[0] not in held_out]
    tr_idx, va_idx = train_test_split(
        range(len(rows_75)),
        test_size=VAL_SIZE,
        stratify=[y for _, y in rows_75],
        random_state=SEED,
    )
    train_rows = [rows_75[i] for i in tr_idx]
    val_rows = [rows_75[i] for i in va_idx]
    sixtysix = data_dir / SIXTYSIX_AGREE
    if sixtysix.exists():
        seen_75 = {t for t, _ in rows_75}
        train_rows += [
            r for r in load_phrasebank(sixtysix) if r[0] not in held_out and r[0] not in seen_75
        ]
    return train_rows, val_rows, eval_rows


def loss_fn(label_smoothing: float = LABEL_SMOOTHING):
    def compute(outputs, labels, num_items_in_batch=None):
        return F.cross_entropy(outputs.logits, labels, label_smoothing=label_smoothing)

    return compute


def metrics_fn(eval_pred) -> dict:
    preds = eval_pred.predictions.argmax(-1)
    y_pred = [LABELS[i] for i in preds]
    y_true = [LABELS[i] for i in eval_pred.label_ids]
    scores = evaluate(y_true, y_pred)
    return {"macro_f1": scores["macro_f1"], "bearish_f1": scores["bearish_f1"]}


def model_card(repo_id: str, metrics: dict, n_train: int, n_val: int, n_eval: int) -> str:
    scores = metrics["scores"]
    return f"""---
language:
  - en
license: mit
base_model: {BASE_MODEL}
pipeline_tag: text-classification
tags:
  - finance
  - sentiment-analysis
  - financial-phrasebank
  - roberta
model-index:
  - name: {repo_id}
    results:
      - task:
          type: text-classification
          name: Financial Sentiment Analysis
        dataset:
          name: Financial PhraseBank (AllAgree)
          type: financial_phrasebank
        metrics:
          - type: f1
            name: Macro F1
            value: {metrics["macro_f1"]:.4f}
          - type: accuracy
            name: Accuracy
            value: {scores["accuracy"]:.4f}
          - type: f1
            name: Bearish F1
            value: {metrics["bearish_f1"]:.4f}
          - type: f1
            name: Bullish F1
            value: {scores["bullish"]["f1-score"]:.4f}
          - type: f1
            name: Neutral F1
            value: {scores["neutral"]["f1-score"]:.4f}
---

# {repo_id}

Three-class financial news headline sentiment classifier (`bearish`, `bullish`, `neutral`)
fine-tuned from [`{BASE_MODEL}`](https://huggingface.co/{BASE_MODEL}) for `finance-mlops`.

## Evaluation (Frozen Financial PhraseBank `AllAgree`, n={n_eval})

Leak-free split: `Sentences_AllAgree.txt` is strictly held out for evaluation only. Training uses
`Sentences_66Agree \\ Sentences_AllAgree` ({n_train} rows) with a stratified validation split from
`Sentences_75Agree \\ Sentences_AllAgree` ({n_val} rows).

| Metric | Score |
|---|---|
| Macro F1 | **{metrics["macro_f1"]:.4f}** |
| Accuracy | **{scores["accuracy"]:.4f}** |
| Bearish F1 | {metrics["bearish_f1"]:.4f} |
| Bullish F1 | {scores["bullish"]["f1-score"]:.4f} |
| Neutral F1 | {scores["neutral"]["f1-score"]:.4f} |

```text
{metrics["report"].strip()}
```

## Training Setup

- Base model: `{BASE_MODEL}` (`{REVISION}`)
- Max sequence length: {MAX_LEN} (dynamic batch padding)
- Optimizer: AdamW (`lr={LEARNING_RATE}`, `weight_decay={WEIGHT_DECAY}`, cosine,
  `warmup_ratio={WARMUP_RATIO}`, `max_grad_norm=1.0`)
- Loss: cross-entropy with `label_smoothing={LABEL_SMOOTHING}`
- Batch size: {BATCH_SIZE}, up to {EPOCHS} epochs, bf16, best checkpoint by val macro-F1

## Usage

```python
from transformers import pipeline

clf = pipeline("text-classification", model="{repo_id}", top_k=None)
print(clf("Company profits beat analyst forecasts"))
```
"""


def publish_hub(
    model,
    tokenizer,
    metrics: dict,
    repo_id: str,
    n_train: int,
    n_val: int,
    n_eval: int,
) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    model.push_to_hub(repo_id)
    tokenizer.push_to_hub(repo_id)
    api.upload_file(
        path_or_fileobj=model_card(repo_id, metrics, n_train, n_val, n_eval).encode(),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
    )
    url = f"https://huggingface.co/{repo_id}"
    log.info("published model to %s", url)
    return url


def run(
    data_dir: Path = DATA_DIR,
    hf_repo: str | None = HF_REPO,
    track_mlflow: bool | None = None,
) -> dict:
    assert torch.cuda.is_available(), "no CUDA device — refusing to fine-tune on CPU"
    set_seed(SEED)
    train_rows, val_rows, eval_rows = finetune_split(data_dir)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=REVISION)
    train_ds = HeadlineDataset([t for t, _ in train_rows], [y for _, y in train_rows], tokenizer)
    val_ds = HeadlineDataset([t for t, _ in val_rows], [y for _, y in val_rows], tokenizer)
    eval_ds = HeadlineDataset([t for t, _ in eval_rows], [y for _, y in eval_rows], tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        revision=REVISION,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id=LABEL2ID,
    )

    with tempfile.TemporaryDirectory() as out_dir:
        args = TrainingArguments(
            output_dir=out_dir,
            bf16=True,
            per_device_train_batch_size=BATCH_SIZE,
            per_device_eval_batch_size=64,
            learning_rate=LEARNING_RATE,
            num_train_epochs=EPOCHS,
            warmup_ratio=WARMUP_RATIO,
            weight_decay=WEIGHT_DECAY,
            lr_scheduler_type="cosine",
            max_grad_norm=1.0,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            save_only_model=True,
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            seed=SEED,
            report_to="none",
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=DataCollatorWithPadding(tokenizer),
            compute_loss_func=loss_fn(),
            compute_metrics=metrics_fn,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        )
        trainer.train()
        preds = trainer.predict(eval_ds).predictions.argmax(-1)

    y_pred = [LABELS[i] for i in preds]
    y_true = [y for _, y in eval_rows]
    metrics = evaluate(y_true, y_pred)
    log.info("\n%s", metrics["report"])
    log.info("AllAgree macro-F1 %.3f bearish-F1 %.3f", metrics["macro_f1"], metrics["bearish_f1"])

    should_track = not os.environ.get("SKIP_MLFLOW") if track_mlflow is None else track_mlflow
    if should_track:
        track(model, tokenizer, train_rows, val_rows, eval_rows, metrics)
    passed = gate(metrics)
    if hf_repo and passed:
        publish_hub(
            model, tokenizer, metrics, hf_repo, len(train_rows), len(val_rows), len(eval_rows)
        )
    return metrics


def track(model, tokenizer, train_rows, val_rows, eval_rows, metrics) -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(MODEL_NAME)
    with mlflow.start_run(run_name="finetune-roberta-large") as active:
        mlflow.log_params(
            {
                "base_model": BASE_MODEL,
                "revision": REVISION,
                "max_seq_len": MAX_LEN,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "epochs": EPOCHS,
                "warmup_ratio": WARMUP_RATIO,
                "weight_decay": WEIGHT_DECAY,
                "label_smoothing": LABEL_SMOOTHING,
                "seed": SEED,
                "n_train": len(train_rows),
                "n_val": len(val_rows),
                "n_eval": len(eval_rows),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
            }
        )
        scores = metrics["scores"]
        mlflow.log_metrics(
            {
                "macro_f1": metrics["macro_f1"],
                "bearish_f1": metrics["bearish_f1"],
                "bullish_f1": scores["bullish"]["f1-score"],
                "neutral_f1": scores["neutral"]["f1-score"],
                "accuracy": scores["accuracy"],
            }
        )
        mlflow.log_text(metrics["report"], "classification_report.txt")
        mlflow.transformers.log_model(
            {"model": model, "tokenizer": tokenizer},
            name="model",
            task="text-classification",
            model_config={"top_k": None},
            pip_requirements=["torch", "transformers"],
        )
        uri = f"runs:/{active.info.run_id}/model"
    version = mlflow.register_model(uri, MODEL_NAME).version
    MlflowClient().set_registered_model_alias(MODEL_NAME, "challenger", version)
    log.info("registered %s v%s as @challenger", MODEL_NAME, version)


def gate(metrics: dict) -> bool:
    passed = metrics["macro_f1"] >= GATE_MACRO and metrics["bearish_f1"] >= GATE_BEARISH
    log.info(
        "GATE %s — macro-F1 %.3f (>=%.3f), bearish-F1 %.3f (>=%.3f)",
        "PASS" if passed else "FAIL",
        metrics["macro_f1"],
        GATE_MACRO,
        metrics["bearish_f1"],
        GATE_BEARISH,
    )
    if passed:
        log.info(
            "promote by hand: MlflowClient().set_registered_model_alias(%r, 'champion', <v>)",
            MODEL_NAME,
        )
    return passed


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run()


if __name__ == "__main__":
    main()
