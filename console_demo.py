# Консольна перевірка новини всіма моделями (запуск: %run -i console_demo.py)
DS = {"UA": "Ukrainian Fake and True News", "EN": "Fake and Real News Dataset"}

def check_news(lang="UA"):
    text = input("Введіть текст новини: " if lang == "UA" else "Enter news text: ")
    rows = predict_all(text, lang)
    w = [22, 12, 10]
    line = lambda l, m, r: l + m.join("─" * (x + 2) for x in w) + r
    print()
    print(f"Новина : {text}")
    print(f"Моделі навчено на наборі: {DS[lang]}")
    print(line("┌", "┬", "┐"))
    print(f"│ {'Модель':<{w[0]}} │ {'P(фейк)':>{w[1]}} │ {'Прогноз':^{w[2]}} │")
    print(line("├", "┼", "┤"))
    for name, p in rows:
        print(f"│ {name:<{w[0]}} │ {p:>{w[1]}.4f} │ {('ФЕЙК' if p >= 0.5 else 'ПРАВДА'):^{w[2]}} │")
    print(line("└", "┴", "┘"))
    votes = sum(p >= 0.5 for _, p in rows)
    print(f"Фейком вважають {votes} з {len(rows)} моделей (поріг 0,5)")
    log = json.load(open(LOG)) if os.path.isfile(LOG) else []
    log.append({"lang": lang, "text": text, "predictions": rows})
    json.dump(log, open(LOG, "w"), ensure_ascii=False, indent=1)
