# -*- coding: utf-8 -*-
"""
fake_news_demo.py — повний експеримент + демонстраційна програма.

Що робить (одним запуском у Google Colab з GPU):
  1. Готує обидва набори даних тим самим очищенням і поділом 70/15/15 (seed = 42), що й у роботі.
  2. Навчає 5 моделей ОКРЕМО на українському (UA) і на англійському (EN) наборах:
     Logistic Regression, Random Forest, XGBoost, DistilBERT, BERT
     (трансформери — багатомовні чекпоінти, щоб одна модель могла читати обидві мови).
  3. Кожну навчену модель перевіряє на тестових вибірках ОБОХ наборів:
     UA→UA, EN→EN, UA→EN, EN→UA. Результати -> results_demo/all_results.json
  4. Запускає програму з полем для введення новини: моделі, навчені на UA (вкладка «Українська новина»)
     або на EN (вкладка «English news»), показують ймовірність фейку і висновок.

Запуск у Colab (у папці проєкту, де лежать data.py, data_ua/, data_en/):
    %run fake_news_demo.py
"""
import os, sys, json, time, pickle, html
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else ".")
from data import load_ukrainian_news, load_fake_real_news, stratified_split, basic_clean, strip_wire_prefix

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, matthews_corrcoef

# ---------------- налаштування ----------------
SEEDS = [42, 43, 44]                 # класичні моделі
TR_SEED = 42                         # трансформери
TR = {"DistilBERT": "distilbert-base-multilingual-cased", "BERT": "bert-base-multilingual-cased"}
EPOCHS, BATCH, MAXLEN, LR = 3, 16, 128, 2e-5
RUN_TRANSFORMERS = os.environ.get("RUN_TRANSFORMERS", "1") == "1"
OUT = "results_demo"
MODEL_DIR = os.environ.get("MODEL_DIR", "/content/drive/MyDrive/fake_news_models" if os.path.isdir("/content/drive/MyDrive") else "saved_models")
UA_EXAMPLES = [os.environ.get("UA_NEWS", "Відкрили аеропорт в Україні")]
EN_EXAMPLES = [os.environ.get("EN_NEWS", "Ukraine reopened its airports for civilian flights")]
os.makedirs(OUT, exist_ok=True); os.makedirs(MODEL_DIR, exist_ok=True)
CLASSIC = ["Logistic Regression", "Random Forest", "XGBoost"]
ALL = CLASSIC + ["DistilBERT", "BERT"]


def metrics(y, pred, proba):
    y = np.asarray(y); pred = np.asarray(pred); proba = np.asarray(proba)
    try: auc = roc_auc_score(y, proba)
    except ValueError: auc = float("nan")
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
                roc_auc=auc, mcc=matthews_corrcoef(y, pred), confusion_matrix=confusion_matrix(y, pred, labels=[0, 1]).tolist())


# ---------------- 1. дані ----------------
q = lambda *a, **k: None
ua, _ = load_ukrainian_news("data_ua/data_set_4.csv", log=q)
en, _ = load_fake_real_news("data_en", log=q)
SPL = {}
for name, df in [("UA", ua), ("EN", en)]:
    tr, va, te, _ = stratified_split(df, seed=42, log=q)
    SPL[name] = dict(train=tr, val=va, test=te)
    print(f"{name}: train={len(tr)} val={len(va)} test={len(te)}  (Fake у тесті: {int(te.label.sum())})")

RES = {m: {"UA": {}, "EN": {}} for m in ALL}     # RES[модель][навчено на][тест на]
MODELS = {"UA": {}, "EN": {}}                    # для програми: моделі seed=42


# ---------------- 2. класичні моделі ----------------
def make_xgb(seed):
    try:
        from xgboost import XGBClassifier
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, tree_method="hist",
                             device=dev, eval_metric="logloss", random_state=seed, n_jobs=-1)
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier
        print("xgboost недоступний — використано HistGradientBoostingClassifier")
        return None

def fit_classic(name, X, y, seed):
    if name == "Logistic Regression":
        m = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
    elif name == "Random Forest":
        m = RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=seed)
    else:
        m = make_xgb(seed)
        if m is None:  # запасний варіант без xgboost (локальна перевірка)
            from sklearn.decomposition import TruncatedSVD
            from sklearn.ensemble import HistGradientBoostingClassifier
            from sklearn.pipeline import make_pipeline
            m = make_pipeline(TruncatedSVD(300, random_state=seed), HistGradientBoostingClassifier(max_iter=300, random_state=seed))
    t0 = time.time(); m.fit(X, y); return m, time.time() - t0

for tr_name in ["UA", "EN"]:
    d = SPL[tr_name]
    vec = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    Xtr = vec.fit_transform(d["train"].text)
    Xte = {t: vec.transform(SPL[t]["test"].text) for t in ["UA", "EN"]}
    MODELS[tr_name]["vectorizer"] = vec
    for name in CLASSIC:
        runs = {"UA": [], "EN": []}; times = []
        for seed in SEEDS:
            m, tt = fit_classic(name, Xtr, d["train"].label.values, seed); times.append(tt)
            for te_name in ["UA", "EN"]:
                t0 = time.time(); proba = m.predict_proba(Xte[te_name])[:, 1]; it = time.time() - t0
                r = metrics(SPL[te_name]["test"].label, (proba >= 0.5).astype(int), proba)
                r["infer_time_per_1000_s"] = it / Xte[te_name].shape[0] * 1000
                runs[te_name].append(r)
            if seed == 42: MODELS[tr_name][name] = m
        for te_name in ["UA", "EN"]:
            rr = runs[te_name]; agg = {}
            for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "mcc", "infer_time_per_1000_s"]:
                v = [x[k] for x in rr]; agg[k] = float(np.mean(v)); agg[k + "_std"] = float(np.std(v))
            agg["confusion_matrix"] = rr[0]["confusion_matrix"]; agg["train_time_s"] = float(np.mean(times)); agg["seeds"] = SEEDS
            RES[name][tr_name][te_name] = agg
            print(f"  {name:20s} навч. {tr_name} → тест {te_name}: F1={agg['f1']:.4f}  Acc={agg['accuracy']:.4f}")
json.dump(RES, open(f"{OUT}/all_results.json", "w"), ensure_ascii=False, indent=1)


# ---------------- 3. трансформери ----------------
if RUN_TRANSFORMERS:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if DEV.type == "cpu": print("УВАГА: GPU не знайдено — Runtime → Change runtime type → T4 GPU")

    def batches(tok, texts, labels=None, bs=32, shuffle=False, seed=42):
        idx = np.arange(len(texts))
        if shuffle: np.random.default_rng(seed).shuffle(idx)
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]
            enc = tok([texts[k] for k in j], truncation=True, padding="max_length", max_length=MAXLEN, return_tensors="pt")
            if labels is not None: enc["labels"] = torch.tensor([labels[k] for k in j], dtype=torch.long)
            yield {k: v.to(DEV) for k, v in enc.items()}

    @torch.no_grad()
    def tr_proba(model, tok, texts):
        model.eval(); out = []
        for b in batches(tok, list(texts), bs=64):
            out.append(torch.softmax(model(**b).logits, dim=1)[:, 1].float().cpu().numpy())
        return np.concatenate(out) if out else np.array([])

    for name, ckpt in TR.items():
        for tr_name in ["UA", "EN"]:
            path = f"{MODEL_DIR}/{name}_{tr_name}"
            d = SPL[tr_name]
            if os.path.isfile(f"{path}/config.json"):
                print(f"\n=== {name}, навчено на {tr_name}: завантажую збережену модель ===")
                tok = AutoTokenizer.from_pretrained(path); model = AutoModelForSequenceClassification.from_pretrained(path).to(DEV)
                ttime = json.load(open(f"{path}/train_time.json"))["train_time_s"]
            else:
                print(f"\n=== {name} ({ckpt}), навчання на {tr_name} ===")
                torch.manual_seed(TR_SEED); np.random.seed(TR_SEED)
                tok = AutoTokenizer.from_pretrained(ckpt)
                model = AutoModelForSequenceClassification.from_pretrained(ckpt, num_labels=2).to(DEV)
                texts, labels = list(d["train"].text), list(d["train"].label)
                steps = EPOCHS * ((len(texts) + BATCH - 1) // BATCH)
                opt = torch.optim.AdamW(model.parameters(), lr=LR)
                sch = get_linear_schedule_with_warmup(opt, num_warmup_steps=0, num_training_steps=steps)
                t0 = time.time(); model.train()
                for ep in range(EPOCHS):
                    for s, b in enumerate(batches(tok, texts, labels, bs=BATCH, shuffle=True, seed=TR_SEED + ep)):
                        opt.zero_grad(); loss = model(**b).loss; loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
                        if s % 100 == 0: print(f"  epoch {ep+1}/{EPOCHS} step {s} loss={loss.item():.4f}")
                ttime = time.time() - t0
                model.save_pretrained(path); tok.save_pretrained(path)
                json.dump({"train_time_s": ttime}, open(f"{path}/train_time.json", "w"))
                del opt, sch
            for te_name in ["UA", "EN"]:
                te = SPL[te_name]["test"]; t0 = time.time(); p = tr_proba(model, tok, te.text); it = time.time() - t0
                r = metrics(te.label, (p >= 0.5).astype(int), p)
                r.update(train_time_s=ttime, infer_time_per_1000_s=it / len(te) * 1000, checkpoint=ckpt, seeds=[TR_SEED])
                RES[name][tr_name][te_name] = r
                print(f"  {name:20s} навч. {tr_name} → тест {te_name}: F1={r['f1']:.4f}  Acc={r['accuracy']:.4f}")
            MODELS[tr_name][name] = (model, tok)
            json.dump(RES, open(f"{OUT}/all_results.json", "w"), ensure_ascii=False, indent=1)
            if DEV.type == "cuda": torch.cuda.empty_cache()


# ---------------- 4. прогноз для довільної новини ----------------
def predict_all(text, lang):
    """lang = 'UA' (моделі, навчені на UA) або 'EN' (моделі, навчені на EN)."""
    clean = basic_clean(strip_wire_prefix(text)) if lang == "EN" else basic_clean(text)
    M = MODELS[lang]; rows = []
    x = M["vectorizer"].transform([clean])
    for name in CLASSIC:
        rows.append((name, float(M[name].predict_proba(x)[0, 1])))
    for name in ["DistilBERT", "BERT"]:
        if name in M:
            model, tok = M[name]; rows.append((name, float(tr_proba(model, tok, [clean])[0])))
    return rows

def table_html(text, lang):
    rows = predict_all(text, lang)
    ds = "Ukrainian Fake and True News" if lang == "UA" else "Fake and Real News Dataset"
    h = [f"<div style='font-family:Arial;font-size:15px'><p><b>Новина:</b> {html.escape(text)}</p>",
         f"<p><b>Моделі навчено на:</b> {ds}</p>",
         "<table style='border-collapse:collapse;min-width:520px'><tr style='background:#eef2f8'>"
         "<th style='padding:8px;border:1px solid #ccd'>Модель</th><th style='padding:8px;border:1px solid #ccd'>Ймовірність фейку</th>"
         "<th style='padding:8px;border:1px solid #ccd'>Висновок</th></tr>"]
    for name, p in rows:
        verdict = "ФЕЙК" if p >= 0.5 else "ПРАВДА"; col = "#c0392b" if p >= 0.5 else "#1e7e34"
        h.append(f"<tr><td style='padding:8px;border:1px solid #ccd'>{name}</td>"
                 f"<td style='padding:8px;border:1px solid #ccd;text-align:center'>{p:.3f}</td>"
                 f"<td style='padding:8px;border:1px solid #ccd;text-align:center;color:{col};font-weight:bold'>{verdict}</td></tr>")
    votes = sum(p >= 0.5 for _, p in rows)
    h.append(f"</table><p><b>Голосування моделей:</b> {votes} із {len(rows)} вважають новину фейком.</p></div>")
    return "".join(h)

def show_predictions(text, lang):
    """Запасний варіант без вебінтерфейсу: таблиця прямо в Colab."""
    from IPython.display import display, HTML
    display(HTML(table_html(text, lang)))

# прогнози для прикладів -> файл (щоб передати точні числа)
ex = {"UA": {t: predict_all(t, "UA") for t in UA_EXAMPLES}, "EN": {t: predict_all(t, "EN") for t in EN_EXAMPLES}}
json.dump(ex, open(f"{OUT}/demo_predictions.json", "w"), ensure_ascii=False, indent=1)
LOG = f"{OUT}/demo_log.json"

def ui_predict(text, lang):
    if not text or not text.strip(): return "<p>Введіть текст новини.</p>"
    rows = predict_all(text, lang)
    log = json.load(open(LOG)) if os.path.isfile(LOG) else []
    log.append({"lang": lang, "text": text, "predictions": rows}); json.dump(log, open(LOG, "w"), ensure_ascii=False, indent=1)
    return table_html(text, lang)

print("\nГОТОВО. Результати: results_demo/all_results.json, results_demo/demo_predictions.json")
try:
    import gradio as gr
    with gr.Blocks(title="Виявлення фейкових новин") as demo:
        gr.Markdown("## Виявлення фейкових новин: порівняння 5 моделей\nВведіть текст новини та натисніть «Перевірити».")
        with gr.Tab("Українська новина (моделі, навчені на UA)"):
            t1 = gr.Textbox(label="Текст новини", value=UA_EXAMPLES[0], lines=3); b1 = gr.Button("Перевірити"); o1 = gr.HTML()
            b1.click(lambda t: ui_predict(t, "UA"), t1, o1)
        with gr.Tab("English news (моделі, навчені на EN)"):
            t2 = gr.Textbox(label="News text", value=EN_EXAMPLES[0], lines=3); b2 = gr.Button("Check"); o2 = gr.HTML()
            b2.click(lambda t: ui_predict(t, "EN"), t2, o2)
    if os.environ.get("NO_UI") != "1":
        demo.launch(share=True)
except ImportError:
    print("gradio не встановлено: виконайте !pip install -q gradio або використайте show_predictions('текст', 'UA')")
