"""Unsupervised (lexicon-based) sentiment analysis with VADER.

Usage: python vader_analysis.py INPUT.csv TEXT_COLUMN OUTPUT_DIR [DATE_COLUMN]
"""
import re, sys, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from wordcloud import WordCloud

inp, text_col, out = sys.argv[1], sys.argv[2], sys.argv[3]
date_col = sys.argv[4] if len(sys.argv) > 4 else None
os.makedirs(out, exist_ok=True)
df = pd.read_csv(inp, encoding="utf-8-sig")

# ---------- 1. Light cleaning (VADER needs punctuation, caps and emojis, so keep them) ----------
def light_clean(t):
    t = str(t)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)          # markdown images
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)       # markdown links -> keep link text
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)         # raw URLs
    t = re.sub(r"[>*_~`#\\]", " ", t)                    # markdown symbols
    return re.sub(r"\s+", " ", t).strip()

df["text_vader"] = df[text_col].apply(light_clean)
df = df[df["text_vader"].str.split().str.len() >= 1].copy()   # drop only empty rows (short app reviews like "good app" are valid)

# ---------- 2. VADER with a few domain / Malay terms added ----------
sia = SentimentIntensityAnalyzer()
ADDED = {  # only clear Malay / informal terms; never overrides an existing VADER entry
    "lambat": -1.8, "tipu": -2.5, "penipu": -2.8, "rosak": -2.0, "kecewa": -2.2, "teruk": -2.2,
    "bagus": 2.2, "murah": 1.2, "laju": 1.5, "puas": 1.8, "scammed": -2.8, "scammer": -2.8, "scam": -2.8,
    "legit": 1.5}
added = {w: sc for w, sc in ADDED.items() if w not in sia.lexicon}
sia.lexicon.update(added)
pd.DataFrame({"word": list(added), "score": list(added.values())}).to_csv(f"{out}/added_lexicon_words.csv", index=False)
print("Added to VADER lexicon:", added)
def score(t):
    """Average VADER compound over sentences, so long posts don't saturate towards +1."""
    parts = [x for x in re.split(r"(?<=[.!?])\s+|\n+", t) if len(x.split()) >= 2] or [t]
    return sum(sia.polarity_scores(x)["compound"] for x in parts) / len(parts)
df["compound"] = df["text_vader"].apply(score)
df["sentiment"] = pd.cut(df["compound"], [-1.01, -0.05, 0.05, 1.01],
                         labels=["Negative", "Neutral", "Positive"])
df = df.drop(columns=["text_vader"]).assign(text_vader=df["text_vader"])
df.to_csv(f"{out}/vader_results.csv", index=False, encoding="utf-8-sig")

# ---------- 3. Numbers for the report ----------
dist = df["sentiment"].value_counts().reindex(["Positive", "Neutral", "Negative"])
pct = (dist / dist.sum() * 100).round(1)
summary = pd.DataFrame({"count": dist, "percent": pct})
summary.to_csv(f"{out}/sentiment_distribution.csv")
print(summary, "\nTotal analysed:", len(df), "| mean compound:", round(df["compound"].mean(), 3))
for g in ["type", "record_type", "platform", "subreddit"]:
    if g in df.columns:
        tab = pd.crosstab(df[g], df["sentiment"], normalize="index").mul(100).round(1)[["Positive", "Neutral", "Negative"]]
        tab["n"] = df[g].value_counts()
        print(f"\nBy {g} (%):\n", tab)
        tab.to_csv(f"{out}/sentiment_by_{g}.csv")

COL = {"Positive": "#2a7f62", "Neutral": "#8a8f98", "Negative": "#c8493a"}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})

# Figure 1: distribution
fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(summary.index, summary["count"], color=[COL[i] for i in summary.index])
for b, c, p in zip(bars, summary["count"], summary["percent"]):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{c}\n({p}%)", ha="center", va="bottom", fontsize=10)
ax.set_ylabel("Number of reviews, posts and comments"); ax.set_ylim(0, summary["count"].max() * 1.2)
ax.set_title("Sentiment distribution of Shopee text, all platforms (VADER)")
fig.tight_layout(); fig.savefig(f"{out}/fig1_sentiment_distribution.png", dpi=200); plt.close(fig)

# Figure 2: compound score histogram
fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(df["compound"], bins=30, color="#4b6fa5", edgecolor="white")
ax.axvline(-0.05, color="#555", ls="--", lw=1); ax.axvline(0.05, color="#555", ls="--", lw=1)
ax.set_xlabel("VADER compound score"); ax.set_ylabel("Frequency")
ax.set_title("Distribution of compound scores (dashed = neutral band)")
fig.tight_layout(); fig.savefig(f"{out}/fig2_compound_histogram.png", dpi=200); plt.close(fig)

if "platform" in df.columns:
    t = pd.crosstab(df["platform"], df["sentiment"], normalize="index").mul(100)[["Positive", "Neutral", "Negative"]]
    t = t.loc[df["platform"].value_counts().index[::-1]]
    fig, ax = plt.subplots(figsize=(7, 4)); left = 0 * t["Positive"]
    for sname in t.columns:
        ax.barh(t.index, t[sname], left=left, color=COL[sname], label=sname); left += t[sname]
    ax.set_xlabel("% of text"); ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.set_yticklabels([f"{p} (n={n})" for p, n in zip(t.index, df["platform"].value_counts()[t.index])])
    fig.tight_layout(); fig.savefig(f"{out}/fig6_sentiment_by_platform.png", dpi=200); plt.close(fig)

# ---------- 4. Keywords / themes (stop words removed ONLY here) ----------
STOP = set(ENGLISH_STOP_WORDS) | {
    "shopee", "shoppee", "shope", "just", "like", "get", "got", "one", "im", "dont", "ive", "also", "even",
    "yang", "dan", "di", "ke", "ini", "itu", "tak", "tapi", "untuk", "dengan", "ada", "aku", "saya", "nak",
    "ni", "tu", "la", "lah", "pun", "dah", "je", "lagi", "kat", "dia", "kita", "boleh", "x", "rm", "amp", "com",
    "https", "http", "www", "don", "didn", "doesn", "isn", "wasn", "couldn", "won", "ve", "ll", "would", "can", "will", "really", "much", "still", "know", "think", "want", "going"}
def tokens(t):
    return [w for w in re.findall(r"[a-z]{3,}", t.lower()) if w not in STOP]
rows = {}
for s in ["Positive", "Negative"]:
    cnt = Counter(w for t in df.loc[df["sentiment"] == s, "text_vader"] for w in tokens(t))
    rows[s] = cnt
    top = cnt.most_common(15)[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh([w for w, _ in top], [c for _, c in top], color=COL[s])
    ax.set_xlabel("Frequency"); ax.set_title(f"Top 15 keywords in {s.lower()} text")
    fig.tight_layout(); fig.savefig(f"{out}/fig3_keywords_{s.lower()}.png", dpi=200); plt.close(fig)
    wc = WordCloud(width=1200, height=700, background_color="white", colormap="Greens" if s == "Positive" else "Reds",
                   stopwords=STOP, max_words=100).generate(" ".join(w for w in cnt.elements()))
    wc.to_file(f"{out}/fig4_wordcloud_{s.lower()}.png")
pd.DataFrame({s: pd.Series(dict(c.most_common(25))) for s, c in rows.items()}).to_csv(f"{out}/top_keywords.csv")

# ---------- 5. Optional: sentiment over time ----------
if date_col and date_col in df.columns:
    d = pd.to_datetime(df[date_col], errors="coerce", utc=True)
    m = df.assign(month=d.dt.strftime("%Y-%m")).dropna(subset=["month"])
    t = pd.crosstab(m["month"], m["sentiment"], normalize="index").mul(100)[["Positive", "Neutral", "Negative"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    for s in t.columns: ax.plot(t.index, t[s], marker="o", color=COL[s], label=s)
    ax.set_ylabel("% of text in month"); ax.legend(frameon=False); ax.set_title("Sentiment by month")
    fig.tight_layout(); fig.savefig(f"{out}/fig5_sentiment_by_month.png", dpi=200); plt.close(fig)

# ---------- 6. Anonymised examples + questionable cases (for the discussion and limitations) ----------
def anon(t):
    t = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[email]", str(t))
    t = re.sub(r"(?<!\d)(?:\+?6?0)?1\d[-\s]?\d{3,4}[-\s]?\d{4}(?!\d)", "[phone]", t)
    t = re.sub(r"@\w+", "[user]", t)
    return t[:300]
d3 = df[df["text_vader"].str.split().str.len() >= 8]
ex = pd.concat([d3[d3["sentiment"] == s].sample(4, random_state=7) for s in ["Positive", "Neutral", "Negative"]])
ex = ex.assign(text=ex["text_vader"].apply(anon))[[c for c in ["platform"] if c in ex] + ["text", "compound", "sentiment"]]
ex.to_csv(f"{out}/examples_anonymised.csv", index=False, encoding="utf-8-sig")
neg_cue = r"\b(scam|scammer|worst|never|useless|terrible|cheat|waste|banned|lambat|tipu)\b"
pos_cue = r"\b(great|best|love|good|nice|easy|fast|recommend)\b"
cases = {
 "Positive but has strong negative word": df[(df["sentiment"] == "Positive") & df["text_vader"].str.contains(neg_cue, case=False)],
 "Negative but has positive word": df[(df["sentiment"] == "Negative") & df["text_vader"].str.contains(pos_cue, case=False)],
 "Neutral (score exactly 0) on 15+ words": df[(df["compound"] == 0) & (df["text_vader"].str.split().str.len() >= 15)]}
rows = []
for k, v in cases.items():
    print(f"{k}: {len(v)}")
    for _, r in v.sample(min(6, len(v)), random_state=3).iterrows():
        rows.append({"case": k, "platform": r.get("platform", ""), "text": anon(r["text_vader"]), "compound": round(r["compound"], 2), "sentiment": r["sentiment"]})
pd.DataFrame(rows).to_csv(f"{out}/questionable_cases.csv", index=False, encoding="utf-8-sig")
nw = df["text_vader"].str.split().str.len()
pd.DataFrame({"all": df["sentiment"].value_counts(normalize=True).mul(100).round(1),
              "3+ words": df[nw >= 3]["sentiment"].value_counts(normalize=True).mul(100).round(1),
              "under 3 words": df[nw < 3]["sentiment"].value_counts(normalize=True).mul(100).round(1)}).to_csv(f"{out}/sentiment_by_text_length.csv")
print("Zero-score rows:", int((df["compound"] == 0).sum()), "| short (<3 words):", int((nw < 3).sum()))
print("\nDone. Files in", out)
