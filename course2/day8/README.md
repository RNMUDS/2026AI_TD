# Ⅱ第8回：評価用の写真を先に決める ― 自分の課題と基準値

授業ページ：https://rnmuds.github.io/2026AI_TD/aitd2_week_8.html

## 準備（最初に）

```bash
cd ~/AI_TD
git fetch origin
git checkout origin/main -- course2/day8 common setup requirements.txt .gitignore
source .venv/bin/activate
uv pip install -r requirements.txt     # Ⅱで使うライブラリ（約 500MB）
python setup/download_weights.py       # 計 約 1.9GB（第5回の分を含む）
code .
```

**事前課題**：写真は `assets/c2photos/train/<クラス名>/`（1 クラス 40 枚）と `assets/c2photos/eval/<クラス名>/`（20 枚・別の部屋と照明）に入れる．3 クラス以上．最低 学習用 20・評価用 10 枚．無い人は `python setup/download_assets_c2.py`（犬 3 種）．

## ファイル

| ファイル | 使う場面 |
|---|---|
| `ex1.ipynb` | 演習1：学習用と評価用の似ている組を探し（TODO 1：コサイン類似度），点検表を書いて評価用を固定する |
| `ex2.ipynb` | 演習2：ラベル文を 3 通り書き（TODO 1），学習用で正解率を出して（TODO 2）1 つ選ぶ．選んだ文で評価用を 1 回だけ測り，基準値にする |

| `peer.ipynb` | グループ内プレゼンの聞き手シート：発表を聞いた人ごとに質問 1 つと評価（○△×）．もらった質問への答え |

## 提出（全員が個人で）

Open-LMS の「第8回 課題提出」へ `c2_d8_slides.pdf`（スライド 3 枚）・`peer.ipynb`・`ex1.ipynb`・`ex2.ipynb` と `results/c2_d8_peer.csv`・`c2_d8_ex1.csv`・`c2_d8_ex2.csv`・`c2_split.csv`．
