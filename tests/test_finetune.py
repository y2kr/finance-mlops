from finance_mlops import baseline, finetune


def test_finetune_split_excludes_allagree_from_train_and_val(tmp_path):
    (tmp_path / baseline.ALL_AGREE).write_text(
        "Eval1@positive\nEval2@negative\n", encoding="latin-1"
    )
    rows_75 = (
        [f"A{i}@positive" for i in range(10)]
        + [f"B{i}@negative" for i in range(10)]
        + [f"C{i}@neutral" for i in range(10)]
    )
    (tmp_path / baseline.SEVENTYFIVE_AGREE).write_text(
        "\n".join(["Eval1@positive", "Eval2@negative", *rows_75]), encoding="latin-1"
    )
    (tmp_path / baseline.SIXTYSIX_AGREE).write_text(
        "\n".join(["Eval1@positive", *rows_75, "Extra66@negative"]), encoding="latin-1"
    )
    train_rows, val_rows, eval_rows = finetune.finetune_split(tmp_path)
    eval_texts = {t for t, _ in eval_rows}
    train_texts = {t for t, _ in train_rows}
    val_texts = {t for t, _ in val_rows}
    assert eval_texts == {"Eval1", "Eval2"}
    assert eval_texts.isdisjoint(train_texts)
    assert eval_texts.isdisjoint(val_texts)
    assert train_texts.isdisjoint(val_texts)
    assert "Extra66" in train_texts


def test_model_card_embeds_metrics_and_repo():
    metrics = baseline.evaluate(
        ["bearish", "bullish", "neutral"], ["bearish", "bullish", "neutral"]
    )
    card = finetune.model_card("user/finance-sentiment", metrics, 100, 20, 30)
    assert "user/finance-sentiment" in card
    assert "Macro F1" in card
    assert "1.0000" in card
