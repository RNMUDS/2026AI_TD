"""Ⅱ：グループ内プレゼンの聞き手シートを確かめて results/c2_dN_peer.csv に書く．"""
import csv

from . import RESULTS

MARKS = {"○", "△", "×"}
VIEWS = ["数値の根拠", "判断の理由", "分かりやすさ"]
MIN_Q = 15


def save_peer(rows, my_q, my_a, day):
    wrong = []
    filled = [r for r in rows if any(str(v).strip() for v in r.values())]
    if not filled:
        wrong.append("聞いた発表を 1 行以上書く")
    for i, r in enumerate(filled, 1):
        if not str(r.get("発表者", "")).strip():
            wrong.append(f"{i} 行目：発表者が空")
        if len(str(r.get("質問", "")).strip()) < MIN_Q:
            wrong.append(f"{i} 行目：質問は {MIN_Q} 文字以上（相手の数値を問う）")
        bad = [v for v in VIEWS if str(r.get(v, "")).strip() not in MARKS]
        if bad:
            wrong.append(f"{i} 行目：{'・'.join(bad)} は ○・△・× のどれか")
    if len(my_q.strip()) < 10 or len(my_a.strip()) < 20:
        wrong.append("もらった質問（10 文字以上）とその答え（20 文字以上）を書く")
    if wrong:
        raise RuntimeError("　".join(wrong))
    path = RESULTS / f"c2_{day}_peer.csv"
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["種類", "発表者", "質問", *VIEWS, "答え"])
        w.writeheader()
        for r in filled:
            w.writerow({"種類": "聞いた", **{k: str(r.get(k, "")).strip() for k in ["発表者", "質問", *VIEWS]}})
        w.writerow({"種類": "もらった", "質問": my_q.strip(), "答え": my_a.strip()})
    print(f"→ {path} に {len(filled)} 人分を書いた")
