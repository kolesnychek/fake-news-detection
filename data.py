# -*- coding: utf-8 -*-
"""
data.py
Завантаження, очищення та розбиття датасетів для порівняльного аналізу
моделей виявлення фейкових новин.

Реалізує:
 - видалення витокоутворювальних артефактів (агентство/місто-префікси Reuters)
 - видалення дублікатів у межах класу та між класами
 - перевірку перетину між train/val/test (leakage check)
 - стратифікований поділ 70/15/15 з фіксованим seed
"""
import re
import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split

# Патерн "СІТІ, Штат (Reuters) -" / "CITY (Reuters) -" на початку тексту.
# Приклади реальних випадків: "WASHINGTON (Reuters) - ...",
# "WEST PALM BEACH, Fla./WASHINGTON (Reuters) - ...",
# "SEATTLE/WASHINGTON (Reuters) - ..."
REUTERS_PREFIX_RE = re.compile(
    r"^[A-Z][A-Za-z\.\,/\s]{1,60}\(Reuters\)\s*-\s*"
)
# більш загальний патерн на випадок "(AP) -", "(AFP) -" тощо (про всяк випадок)
WIRE_PREFIX_RE = re.compile(
    r"^[A-Z][A-Za-z\.\,/\s]{1,60}\((Reuters|AP|AFP)\)\s*-\s*"
)


def strip_wire_prefix(text: str) -> str:
    """Видаляє префікс інформагентства на початку тексту (джерело витоку)."""
    text = str(text)
    text = WIRE_PREFIX_RE.sub("", text, count=1)
    return text


def basic_clean(text: str) -> str:
    text = str(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_fake_real_news(data_dir="data_en", log=print):
    """
    Experiment B / C (EN): завантаження Fake.csv + True.csv.
    label: 1 = Fake, 0 = Real (True).
    Вхід моделі: title + " " + text (після очищення від wire-префіксів).
    subject і date НЕ використовуються як ознаки (за вимогою спеціфікації).
    """
    fake = pd.read_csv(os.path.join(data_dir, "Fake.csv"))
    true = pd.read_csv(os.path.join(data_dir, "True.csv"))
    report = {"source_rows": {"fake": len(fake), "true": len(true)}}

    fake["label"] = 1
    true["label"] = 0
    df = pd.concat([fake[["title", "text", "label"]], true[["title", "text", "label"]]],
                    ignore_index=True)

    # 1) видалення wire-префіксів (анти-витік: "(Reuters)" майже ідеально
    #    корелює з класом Real у сирих даних — 99.2% True проти 0.04% Fake)
    before_has_reuters_true = true["text"].str.contains(r"\(Reuters\)", na=False).sum()
    before_has_reuters_fake = fake["text"].str.contains(r"\(Reuters\)", na=False).sum()
    df["text"] = df["text"].map(strip_wire_prefix)
    after_has_reuters = df["text"].str.contains(r"\(Reuters\)", na=False).sum()
    report["reuters_prefix"] = {
        "true_with_prefix_before": int(before_has_reuters_true),
        "fake_with_prefix_before": int(before_has_reuters_fake),
        "remaining_after_strip": int(after_has_reuters),
    }

    # 2) об'єднання title + text, базове очищення
    df["title"] = df["title"].fillna("")
    df["text_full"] = (df["title"] + " " + df["text"]).map(basic_clean)

    # 3) видалення порожніх/надто коротких текстів
    n_before = len(df)
    df = df[df["text_full"].str.len() > 20].reset_index(drop=True)
    report["removed_empty_or_short"] = int(n_before - len(df))

    # 4) видалення дублікатів у межах класу
    n_before = len(df)
    df = df.drop_duplicates(subset=["text_full", "label"]).reset_index(drop=True)
    report["removed_duplicates_within_class"] = int(n_before - len(df))

    # 5) видалення дублікатів МІЖ класами (один і той самий текст з різними мітками —
    #    суперечність у розмітці, прибираємо обидва входження)
    dup_text_counts = df["text_full"].value_counts()
    texts_in_both = dup_text_counts[dup_text_counts > 1].index
    # перевіряємо, чи справді мітки різні для цих текстів
    cross_label_texts = []
    for t in texts_in_both:
        labels = df.loc[df["text_full"] == t, "label"].unique()
        if len(labels) > 1:
            cross_label_texts.append(t)
    n_before = len(df)
    df = df[~df["text_full"].isin(cross_label_texts)].reset_index(drop=True)
    report["removed_cross_class_duplicates"] = int(n_before - len(df))

    report["final_rows"] = len(df)
    report["final_label_dist"] = df["label"].value_counts().to_dict()
    if log:
        log("=== Очищення Fake and Real News Dataset ===")
        log(json.dumps(report, indent=2, ensure_ascii=False))
    return df[["text_full", "label"]].rename(columns={"text_full": "text"}), report


def load_ukrainian_news(csv_path="data_ua/data_set_4.csv", log=print):
    """
    Experiment A / C (UA): завантаження Ukrainian Fake and True News.
    Колонки реального файлу: Unnamed: 0, Link, Text, Label (True/False).
    label: 1 = Fake (Label == 'False'), 0 = Real (Label == 'True').
    """
    df = pd.read_csv(csv_path)
    report = {"source_rows": len(df)}
    df = df.rename(columns={"Text": "text", "Label": "label_raw"})
    df["label"] = (df["label_raw"].astype(str) == "False").astype(int)
    df["text"] = df["text"].astype(str).map(basic_clean)

    n_before = len(df)
    df = df[df["text"].str.len() > 10].reset_index(drop=True)
    report["removed_empty_or_short"] = int(n_before - len(df))

    n_before = len(df)
    df = df.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
    report["removed_duplicates_within_class"] = int(n_before - len(df))

    dup_counts = df["text"].value_counts()
    cross = dup_counts[dup_counts > 1].index
    cross_label_texts = [t for t in cross if df.loc[df["text"] == t, "label"].nunique() > 1]
    n_before = len(df)
    df = df[~df["text"].isin(cross_label_texts)].reset_index(drop=True)
    report["removed_cross_class_duplicates"] = int(n_before - len(df))

    report["final_rows"] = len(df)
    report["final_label_dist"] = df["label"].value_counts().to_dict()
    if log:
        log("=== Очищення Ukrainian Fake and True News ===")
        log(json.dumps(report, indent=2, ensure_ascii=False))
    return df[["text", "label"]], report


def stratified_split(df, seed=42, ratios=(0.70, 0.15, 0.15), log=print):
    """70/15/15 стратифікований поділ. Повертає train, val, test DataFrame."""
    assert abs(sum(ratios) - 1.0) < 1e-9
    train, temp = train_test_split(
        df, test_size=(ratios[1] + ratios[2]), random_state=seed, stratify=df["label"]
    )
    val_ratio_of_temp = ratios[1] / (ratios[1] + ratios[2])
    val, test = train_test_split(
        temp, test_size=(1 - val_ratio_of_temp), random_state=seed, stratify=temp["label"]
    )
    # leakage check: перетин текстів між вибірками
    overlap_tv = set(train["text"]) & set(val["text"])
    overlap_tt = set(train["text"]) & set(test["text"])
    overlap_vt = set(val["text"]) & set(test["text"])
    report = {
        "train": len(train), "val": len(val), "test": len(test),
        "overlap_train_val": len(overlap_tv),
        "overlap_train_test": len(overlap_tt),
        "overlap_val_test": len(overlap_vt),
    }
    if log:
        log("=== Перевірка витоку між train/val/test ===")
        log(json.dumps(report, indent=2, ensure_ascii=False))
    assert len(overlap_tv) == 0 and len(overlap_tt) == 0 and len(overlap_vt) == 0, \
        "Виявлено витік даних між вибірками!"
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True), report
