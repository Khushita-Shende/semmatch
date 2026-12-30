# %% [markdown]
# # Semantic Transaction Matching Across Corporate Actions and Deal Management Platforms
# Run cell-by-cell (`Run Cell` on `# %%`) in VS Code to view each step's output and graphs inline,
# or run the full file (`Run Python File`) to display every graph interactively.

# %%
# ==============================================================================
# STEP 0: Imports & Configuration
# ==============================================================================
import os
import re
import random
from datetime import datetime, timedelta

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    brier_score_loss,
    confusion_matrix,
)
import lightgbm as lgb
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_CSV_PATH = os.path.join(BASE_DIR, "dataset", "raw_corporate_actions.csv")

sns.set_theme(style="whitegrid", font="DejaVu Sans")

print("STEP 0 COMPLETE: Environment Initialized")
print("Dataset Path:", RAW_CSV_PATH)

# %%
# ==============================================================================
# STEP 1: Import Raw Dataset & Exploratory Data Analysis (EDA)
# ==============================================================================
raw_df = pd.read_csv(RAW_CSV_PATH)
_s = raw_df["ex_date"].astype(str).str.strip()
_parsed = pd.to_datetime(_s, format="%Y-%m-%d", errors="coerce")
_mask = _parsed.isna()
if _mask.any():
    _parsed.loc[_mask] = pd.to_datetime(_s[_mask], dayfirst=True, format="mixed", errors="coerce")
raw_df["ex_date"] = _parsed.dt.strftime("%Y-%m-%d")

print("\n" + "=" * 80)
print("STEP 1: Raw Dataset Imported")
print("=" * 80)
print(f"Total Rows       : {len(raw_df):,}")
print(f"Columns ({len(raw_df.columns)})     : {list(raw_df.columns)}")
print(f"Unique Companies : {raw_df['ticker'].nunique()}")
print(f"Date Range       : {raw_df['ex_date'].min()} to {raw_df['ex_date'].max()}")
print("\nEvent Type Counts:\n", raw_df["event_type"].value_counts().to_string())
print("\nCurrency Counts:\n", raw_df["currency"].value_counts().to_string())
print("\nMissing Values:\n", raw_df.isnull().sum().to_string())
print("\nSample 5 Raw Rows:")
print(raw_df.head(5).to_string(index=False))

# Step 1 - Graph 1: Event Type & Currency Distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ct = pd.crosstab(raw_df["event_type"], raw_df["currency"])
ct.plot(kind="bar", ax=axes[0], color=["#1E40AF", "#F59E0B"], edgecolor="black", linewidth=0.5)
axes[0].set_title("Corporate Actions by Event Type & Currency", fontsize=11, fontweight="bold")
axes[0].set_xlabel("Event Type")
axes[0].set_ylabel("Event Count")
axes[0].tick_params(axis="x", rotation=0)
for c in axes[0].containers:
    axes[0].bar_label(c, fontsize=8, padding=2)

top_companies = raw_df["company_name"].value_counts().head(10).sort_values()
axes[1].barh(top_companies.index, top_companies.values, color="#2563EB", edgecolor="black", linewidth=0.5)
axes[1].set_title("Top 10 Companies by Event Count", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Number of Corporate Actions")
plt.tight_layout()
plt.show()

# Step 1 - Graph 2: Yearly Trend of Corporate Actions (2010-2026)
raw_df["year"] = pd.to_datetime(raw_df["ex_date"]).dt.year
yearly_counts = raw_df.groupby(["year", "event_type"]).size().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(11, 4.2))
yearly_counts.plot(kind="bar", stacked=True, ax=ax, color=["#2563EB", "#EA580C"], edgecolor="black", linewidth=0.4)
ax.set_title("Yearly Distribution of Corporate Actions (2010–2026)", fontsize=11, fontweight="bold")
ax.set_xlabel("Year")
ax.set_ylabel("Number of Events")
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.show()

# %%
# ==============================================================================
# STEP 2: Cross-System Data Modeling & Labeled Pair Construction
# ==============================================================================
COMPANY_ALIASES = {
    "Apple Inc.": ["Apple", "Apple Corp", "AAPL US", "Apple Computers"],
    "Microsoft Corporation": ["Microsoft", "Microsoft Corp", "MSFT US", "MS Corp"],
    "Alphabet Inc.": ["Alphabet", "Google / Alphabet", "Alphabet Class A"],
    "NVIDIA Corporation": ["NVIDIA", "Nvidia Corp", "NVDA"],
    "Meta Platforms, Inc.": ["Meta Platforms", "Meta", "Facebook / Meta"],
    "JPMorgan Chase & Co.": ["JPMorgan", "JPMorgan Chase", "JPMC", "JP Morgan"],
    "Bank of America Corporation": ["Bank of America", "BofA", "BAC"],
    "The Goldman Sachs Group, Inc.": ["Goldman Sachs", "Goldman", "GS Group"],
    "Wells Fargo & Company": ["Wells Fargo", "WFC"],
    "Citigroup Inc.": ["Citigroup", "Citi", "Citi Corp"],
    "Morgan Stanley": ["Morgan Stanley", "MS"],
    "BlackRock, Inc.": ["BlackRock", "BLK"],
    "Visa Inc.": ["Visa", "Visa Inc"],
    "Mastercard Incorporated": ["Mastercard", "MA Inc"],
    "Johnson & Johnson": ["J&J", "Johnson and Johnson", "JNJ"],
    "The Procter & Gamble Company": ["Procter & Gamble", "P&G", "PG"],
    "The Coca-Cola Company": ["Coca-Cola", "Coca Cola", "Coke"],
    "PepsiCo, Inc.": ["PepsiCo", "Pepsi"],
    "Walmart Inc.": ["Walmart", "Wal-Mart", "WMT"],
    "International Business Machines Corporation": ["IBM", "IBM Corp", "Intl Business Machines"],
    "Reliance Industries Limited": ["Reliance Industries", "Reliance", "RIL"],
    "Tata Consultancy Services Limited": ["Tata Consultancy Services", "TCS", "TCS Ltd"],
    "Infosys Limited": ["Infosys", "Infosys Ltd", "INFY"],
    "HDFC Bank Limited": ["HDFC Bank", "HDFC", "HDFCBANK"],
    "ICICI Bank Limited": ["ICICI Bank", "ICICI"],
    "State Bank of India": ["SBI", "State Bank of India"],
    "ITC Limited": ["ITC", "ITC Ltd"],
    "Wipro Limited": ["Wipro", "Wipro Ltd"],
    "Larsen & Toubro Limited": ["Larsen & Toubro", "L&T", "L and T"],
    "Bharti Airtel Limited": ["Bharti Airtel", "Airtel"],
    "Taiwan Semiconductor Manufacturing Company Limited": ["TSMC", "Taiwan Semiconductor"],
}


def simplify_name(name):
    if name in COMPANY_ALIASES:
        return random.choice(COMPANY_ALIASES[name])
    for suffix in [", Inc.", " Inc.", " Corporation", " Corp.", " Limited", " Ltd.", " Company", " Group", " plc", " p.l.c.", " SE", " Incorporated"]:
        name = name.replace(suffix, "")
    return name.strip(" ,.")


def format_amount_human(amount, curr):
    sym = {"USD": "$", "INR": "Rs. "}.get(curr, f"{curr} ")
    r = random.random()
    if curr == "USD" and amount < 1.0 and r < 0.30:
        cents = round(amount * 100, 2)
        return f"{int(cents) if cents == int(cents) else cents:.2f} cents/sh" if cents != int(cents) else f"{int(cents)} cents/sh"
    if r < 0.55:
        return f"{sym}{amount:.2f}"
    if r < 0.80:
        return f"{curr} {amount:.2f}/share"
    return f"{sym}{amount:.4f}".rstrip("0").rstrip(".")


def format_split_human(ratio):
    if ratio >= 1:
        r_int = int(ratio) if ratio == int(ratio) else round(ratio, 2)
        return random.choice([f"{r_int}-for-1 stock split", f"{r_int}:1 share split", f"Stock split ({r_int}x)"])
    inv = round(1.0 / ratio, 2)
    return f"1-for-{int(inv) if inv == int(inv) else inv} reverse stock split"


sys_a_rows, sys_b_rows, event_map = [], [], {}

for idx, row in raw_df.iterrows():
    evt_id = row["event_id"]
    ticker_clean = row["ticker"].replace(".NS", "")
    company = row["company_name"]
    curr = row["currency"]
    ex_dt = datetime.strptime(row["ex_date"], "%Y-%m-%d")
    pay_dt = ex_dt + timedelta(days=random.choice([2, 3, 4, 5, 10, 14]))

    a_id = f"CA-{10000 + idx}"
    b_id = f"DL-{50000 + idx}"
    event_map[evt_id] = (a_id, b_id, row["ticker"], row["ex_date"])

    ca_code = "DVCA" if row["event_type"] == "CASH_DIVIDEND" else "SPLF"
    if ca_code == "DVCA":
        raw_msg = f"MT564 :22F::CAEV//DVCA | {company.upper()} ({ticker_clean}) | {curr} {row['amount']:.4f} | EXDT:{ex_dt:%Y%m%d} PAYDT:{pay_dt:%Y%m%d}"
    else:
        raw_msg = f"MT564 :22F::CAEV//SPLF | {company.upper()} ({ticker_clean}) | RATIO:{row['split_ratio']}:1 | EXDT:{ex_dt:%Y%m%d} EFFDT:{pay_dt:%Y%m%d}"

    sys_a_rows.append({
        "sys_a_id": a_id,
        "event_code": ca_code,
        "ticker": ticker_clean if random.random() > 0.15 else "",
        "issuer_name": company.upper() if random.random() > 0.30 else company,
        "currency": curr,
        "value_or_ratio": row["amount"] if ca_code == "DVCA" else row["split_ratio"],
        "ex_date": row["ex_date"],
        "pay_date": pay_dt.strftime("%Y-%m-%d"),
        "raw_message": raw_msg,
    })

    alias = simplify_name(company)
    r_lag = random.random()
    if r_lag < 0.60:
        settle_shift = random.randint(-2, 4)
    elif r_lag < 0.80:
        settle_shift = random.randint(5, 25)
    else:
        settle_shift = random.randint(30, 95)
    settle_dt = pay_dt + timedelta(days=settle_shift)
    settle_str = settle_dt.strftime(random.choice(["%d %b %Y", "%b %d, %Y", "%d-%m-%Y", "%Y/%m/%d"]))
    quarter = f"Q{((ex_dt.month - 1) // 3) + 1} {ex_dt.year}"

    counterparty_disp = alias if random.random() > 0.18 else random.choice(["Custody Escrow Account", "Client Securities Wire", "Corporate Treasury Pool"])

    if row["event_type"] == "CASH_DIVIDEND":
        r_amt = random.random()
        if r_amt < 0.22:
            amt_h = "Rate TBD"
            terms = ""
        elif r_amt < 0.42:
            disp_amt = row["amount"] * random.choice([0.70, 0.80, 0.85, 1.15, 1.30])
            amt_h = format_amount_human(disp_amt, curr)
            terms = amt_h
        else:
            amt_h = format_amount_human(row["amount"], curr)
            terms = amt_h

        desc = random.choice([
            f"{counterparty_disp} {quarter} Cash Dividend Payout - {amt_h} - Value Dt {settle_str}",
            f"Client distribution for {counterparty_disp} ordinary dividend ({amt_h}), settle {settle_str}",
            f"Dividend settlement | {counterparty_disp} | {amt_h} | Ref Pay Date {settle_str}",
            f"{counterparty_disp} - Quarterly Div Escrow Credit ({amt_h}) due {settle_str}",
        ])
    else:
        spl_h = format_split_human(row["split_ratio"])
        desc = random.choice([
            f"{counterparty_disp} Corporate Event: {spl_h} effective {settle_str}",
            f"Share adjustment booking for {counterparty_disp} - {spl_h} - Val Dt {settle_str}",
            f"{counterparty_disp} Equity Split Settlement ({spl_h}) around {settle_str}",
        ])
        terms = spl_h

    sys_b_rows.append({
        "sys_b_id": b_id,
        "counterparty_name": counterparty_disp,
        "ticker_hint": ticker_clean if random.random() > 0.65 else "",
        "currency": curr if random.random() > 0.15 else "",
        "amount_or_terms": terms,
        "settlement_date": settle_dt.strftime("%Y-%m-%d"),
        "ops_description": desc,
    })

sys_a_df = pd.DataFrame(sys_a_rows)
sys_b_df = pd.DataFrame(sys_b_rows).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

by_tkr, by_ym = {}, {}
for eid, (aid, bid, tkr, exd) in event_map.items():
    by_tkr.setdefault(tkr, []).append(eid)
    by_ym.setdefault(exd[:7], []).append(eid)

pairs = []
for eid, (aid, bid, tkr, exd) in event_map.items():
    yr = int(exd[:4])
    split = "train" if yr <= 2021 else ("val" if yr <= 2023 else "test")
    pairs.append({"sys_a_id": aid, "sys_b_id": bid, "label": 1, "pair_type": "positive_match", "split": split})

    others_same = [e for e in by_tkr[tkr] if e != eid]
    if others_same:
        cur_dt = datetime.strptime(exd, "%Y-%m-%d")
        nearest_same = min(
            others_same,
            key=lambda e: abs((datetime.strptime(event_map[e][3], "%Y-%m-%d") - cur_dt).days),
        )
        pairs.append({"sys_a_id": aid, "sys_b_id": event_map[nearest_same][1], "label": 0, "pair_type": "hard_neg_same_company_diff_date", "split": split})

    others_ym = [e for e in by_ym[exd[:7]] if event_map[e][2] != tkr]
    if others_ym:
        pairs.append({"sys_a_id": aid, "sys_b_id": event_map[random.choice(others_ym)][1], "label": 0, "pair_type": "hard_neg_same_month_diff_company", "split": split})

pairs_df = pd.DataFrame(pairs).drop_duplicates(subset=["sys_a_id", "sys_b_id"]).reset_index(drop=True)

print("\n" + "=" * 80)
print("STEP 2: Cross-System Modeling & Pair Generation")
print("=" * 80)
print(f"System A Records : {len(sys_a_df):,} (Missing tickers: {(sys_a_df['ticker'] == '').mean():.1%})")
print(f"System B Records : {len(sys_b_df):,} (Missing tickers: {(sys_b_df['ticker_hint'] == '').mean():.1%})")
print(f"Labeled Pairs    : {len(pairs_df):,}")
print("\nPair Types:\n", pairs_df["pair_type"].value_counts().to_string())
print("\nSplit Counts:\n", pd.crosstab(pairs_df["split"], pairs_df["label"]).to_string())

# Step 2 - Graph 1: Missing Identifier Comparison Across Systems
miss_df = pd.DataFrame({
    "System": ["System A (CA Feed)", "System A (CA Feed)", "System B (Deal Ops)", "System B (Deal Ops)"],
    "Field": ["Missing Ticker", "Missing Currency", "Missing Ticker", "Missing Currency"],
    "Percentage": [
        (sys_a_df["ticker"] == "").mean() * 100,
        (sys_a_df["currency"] == "").mean() * 100,
        (sys_b_df["ticker_hint"] == "").mean() * 100,
        (sys_b_df["currency"] == "").mean() * 100,
    ],
})
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
sns.barplot(data=miss_df, x="Field", y="Percentage", hue="System", ax=axes[0], palette=["#2563EB", "#EA580C"], edgecolor="black", linewidth=0.5)
axes[0].set_ylim(0, 80)
axes[0].set_title("Missing Identifiers Across System A & System B", fontsize=11, fontweight="bold")
axes[0].set_ylabel("Missing Rate (%)")
for c in axes[0].containers:
    axes[0].bar_label(c, fmt="%.1f%%", fontsize=8, padding=2)

sp_ct = pd.crosstab(pairs_df["split"], pairs_df["label"]).loc[["train", "val", "test"]]
sp_ct.columns = ["Non-Match (0)", "Match (1)"]
sp_ct.plot(kind="bar", ax=axes[1], color=["#EF4444", "#22C55E"], edgecolor="black", linewidth=0.5)
axes[1].set_title("Time-Based Train / Validation / Test Split", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Split")
axes[1].set_ylabel("Pair Count")
axes[1].tick_params(axis="x", rotation=0)
for c in axes[1].containers:
    axes[1].bar_label(c, fontsize=8, padding=2)
plt.tight_layout()
plt.show()

# %%
# ==============================================================================
# STEP 3: Canonical Normalization & Financial Parsing
# ==============================================================================
def normalize_entity(name: str) -> str:
    if not isinstance(name, str):
        return ""
    s = re.sub(r"[^a-z0-9 ]", " ", name.strip().lower())
    for suf in ["incorporated", "corporation", "corp", "limited", "ltd", "inc", "company", "group", "plc", "p l c", "se", "the"]:
        s = re.sub(rf"\b{suf}\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def parse_amount_from_terms(terms: str):
    if not isinstance(terms, str):
        return None, ""
    low = terms.lower()
    curr = "USD" if ("$" in low or "usd" in low or "cent" in low) else ("INR" if ("rs" in low or "inr" in low) else "")
    m = re.search(r"(\d+(?:\.\d+)?)", low)
    if not m:
        return None, curr
    val = float(m.group(1))
    if "cent" in low:
        val = val / 100.0
    if "reverse stock split" in low and val > 0:
        m2 = re.search(r"1-for-(\d+(?:\.\d+)?)", low)
        if m2:
            val = 1.0 / float(m2.group(1))
    return round(val, 4), curr


def infer_event_type_b(desc: str) -> str:
    low = desc.lower()
    return "STOCK_SPLIT" if ("split" in low or "share adjustment" in low) else "CASH_DIVIDEND"


def normalize_text_for_embedding_a(row) -> str:
    ev = "Cash Dividend" if row["event_code"] == "DVCA" else "Stock Split"
    ent = normalize_entity(row["issuer_name"])
    return f"{ent} {ev} {row['currency']} {row['value_or_ratio']} date {row['pay_date']}"


def normalize_text_for_embedding_b(row) -> str:
    ev = "Cash Dividend" if infer_event_type_b(row["ops_description"]) == "CASH_DIVIDEND" else "Stock Split"
    ent = normalize_entity(row["counterparty_name"])
    amt, inf_curr = parse_amount_from_terms(row["amount_or_terms"])
    curr = row["currency"] if row["currency"] else inf_curr
    return f"{ent} {ev} {curr} {amt if amt is not None else ''} date {row['settlement_date']} | {row['ops_description']}"


sys_a_df["norm_entity"] = sys_a_df["issuer_name"].apply(normalize_entity)
sys_a_df["norm_event"] = sys_a_df["event_code"].map({"DVCA": "CASH_DIVIDEND", "SPLF": "STOCK_SPLIT"})
sys_a_df["norm_text"] = sys_a_df.apply(normalize_text_for_embedding_a, axis=1)

parsed_b = sys_b_df["amount_or_terms"].apply(parse_amount_from_terms)
sys_b_df["norm_entity"] = sys_b_df["counterparty_name"].apply(normalize_entity)
sys_b_df["norm_amount"] = [p[0] for p in parsed_b]
sys_b_df["norm_currency"] = [c if c else p[1] for c, p in zip(sys_b_df["currency"], parsed_b)]
sys_b_df["norm_event"] = sys_b_df["ops_description"].apply(infer_event_type_b)
sys_b_df["norm_text"] = sys_b_df.apply(normalize_text_for_embedding_b, axis=1)

print("\n" + "=" * 80)
print("STEP 3: Canonical Normalization Samples (Before vs. After)")
print("=" * 80)
for i in range(3):
    print(f"  [System A] Raw : {sys_a_df.loc[i, 'raw_message']}")
    print(f"             Norm: {sys_a_df.loc[i, 'norm_text']}")
for i in range(3):
    print(f"  [System B] Raw : {sys_b_df.loc[i, 'ops_description']}")
    print(f"             Norm: {sys_b_df.loc[i, 'norm_text']}")

# Step 3 - Graph: Token Count Comparison Before vs. After Entity Normalization
tok_df = pd.DataFrame({
    "Stage": ["System A Raw", "System A Normalized", "System B Raw", "System B Normalized"],
    "Avg Tokens": [
        sys_a_df["raw_message"].str.split().str.len().mean(),
        sys_a_df["norm_text"].str.split().str.len().mean(),
        sys_b_df["ops_description"].str.split().str.len().mean(),
        sys_b_df["norm_text"].str.split().str.len().mean(),
    ],
})
fig, ax = plt.subplots(figsize=(8.5, 4.0))
bars = ax.bar(tok_df["Stage"], tok_df["Avg Tokens"], color=["#94A3B8", "#2563EB", "#FCA5A5", "#EA580C"], edgecolor="black", linewidth=0.5)
ax.set_title("Average Token Length Before vs. After Canonical Normalization", fontsize=11, fontweight="bold")
ax.set_ylabel("Mean Word Tokens")
ax.bar_label(bars, fmt="%.1f", fontsize=9, padding=2)
plt.tight_layout()
plt.show()

# %%
# ==============================================================================
# STEP 4: Dense Transformer Sentence Embeddings & Stage-1 Candidate Blocking
# ==============================================================================
print("\n" + "=" * 80)
print("STEP 4: Encoding Records with SentenceTransformer ('all-MiniLM-L6-v2')")
print("=" * 80)
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

emb_a = embed_model.encode(sys_a_df["norm_text"].tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=False)
emb_b = embed_model.encode(sys_b_df["norm_text"].tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=False)

a_id_to_idx = {aid: i for i, aid in enumerate(sys_a_df["sys_a_id"])}
b_id_to_idx = {bid: i for i, bid in enumerate(sys_b_df["sys_b_id"])}

test_pos = pairs_df[(pairs_df["split"] == "test") & (pairs_df["label"] == 1)]
dates_a = pd.to_datetime(sys_a_df["pay_date"]).values.astype("datetime64[D]")
dates_b = pd.to_datetime(sys_b_df["settlement_date"]).values.astype("datetime64[D]")

k_values = [1, 5, 10, 20]
recall_hits = {k: 0 for k in k_values}
mrr_sum = 0.0

for _, pr in test_pos.iterrows():
    ia = a_id_to_idx[pr["sys_a_id"]]
    ib_true = b_id_to_idx[pr["sys_b_id"]]
    day_diffs = np.abs((dates_b - dates_a[ia]).astype(int))
    cand_indices = np.where(day_diffs <= 45)[0]
    if len(cand_indices) == 0:
        continue
    sims = emb_b[cand_indices] @ emb_a[ia]
    ranked_cands = cand_indices[np.argsort(-sims)]
    pos = np.where(ranked_cands == ib_true)[0]
    if len(pos) > 0:
        rank = int(pos[0]) + 1
        mrr_sum += 1.0 / rank
        for k in k_values:
            if rank <= k:
                recall_hits[k] += 1

n_test_pos = len(test_pos)
recall_at_k = {k: recall_hits[k] / n_test_pos for k in k_values}
mrr_score = mrr_sum / n_test_pos

print(f"Embedding Matrix Shape : System A {emb_a.shape}, System B {emb_b.shape}")
print(f"Stage-1 Vector Retrieval on Test Set ({n_test_pos} queries, ±45-day window):")
for k in k_values:
    print(f"  Recall@{k:<2d} : {recall_at_k[k]:.4f}")
print(f"  MRR       : {mrr_score:.4f}")

all_cos_sims = np.array([
    float(np.dot(emb_a[a_id_to_idx[a]], emb_b[b_id_to_idx[b]]))
    for a, b in zip(pairs_df["sys_a_id"], pairs_df["sys_b_id"])
])

# Step 4 - Graph: Retrieval Recall@K & Cosine Similarity Overlap
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
axes[0].plot(k_values, [recall_at_k[k] * 100 for k in k_values], marker="o", linewidth=2.2, color="#1D4ED8")
axes[0].set_xticks(k_values)
axes[0].set_ylim(0, 100)
axes[0].set_title("Stage-1 Candidate Retrieval Recall@K", fontsize=11, fontweight="bold")
axes[0].set_xlabel("Top-K Candidates Retrieved")
axes[0].set_ylabel("Recall (%)")
for k in k_values:
    axes[0].annotate(f"{recall_at_k[k]*100:.1f}%", (k, recall_at_k[k]*100), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)

pos_mask = pairs_df["label"] == 1
hard_neg_mask = pairs_df["pair_type"] == "hard_neg_same_company_diff_date"
sns.kdeplot(all_cos_sims[pos_mask], ax=axes[1], label="True Matches (1)", fill=True, color="#16A34A", alpha=0.35)
sns.kdeplot(all_cos_sims[hard_neg_mask], ax=axes[1], label="Same-Company Diff-Date (0)", fill=True, color="#DC2626", alpha=0.35)
axes[1].set_title("Bi-Encoder Cosine Similarity Overlap", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Cosine Similarity")
axes[1].legend(fontsize=8.5)
plt.tight_layout()
plt.show()

# %%
# ==============================================================================
# STEP 5: Hybrid Pairwise Feature Engineering & Correlation Analysis
# ==============================================================================
a_lookup = sys_a_df.set_index("sys_a_id").to_dict("index")
b_lookup = sys_b_df.set_index("sys_b_id").to_dict("index")

feat_rows = []
for idx, pr in pairs_df.iterrows():
    a = a_lookup[pr["sys_a_id"]]
    b = b_lookup[pr["sys_b_id"]]

    cos_sim = all_cos_sims[idx]
    ent_fuzzy = fuzz.token_set_ratio(a["norm_entity"], b["norm_entity"]) / 100.0

    d_a = datetime.strptime(a["pay_date"], "%Y-%m-%d")
    d_b = datetime.strptime(b["settlement_date"], "%Y-%m-%d")
    date_diff = abs((d_a - d_b).days)
    temp_decay = float(np.exp(-date_diff / 7.0))

    val_a = float(a["value_or_ratio"])
    val_b = b["norm_amount"]
    if val_b is not None and not pd.isna(val_b) and val_a > 0:
        amt_rel_diff = min(abs(val_a - val_b) / val_a, 5.0)
        amt_exact_tol = 1.0 if amt_rel_diff <= 0.02 else 0.0
    else:
        amt_rel_diff = 1.0
        amt_exact_tol = 0.0

    curr_match = 1.0 if (a["currency"] == b["norm_currency"] and b["norm_currency"] != "") else 0.0
    evt_match = 1.0 if a["norm_event"] == b["norm_event"] else 0.0
    tkr_overlap = 1.0 if (a["ticker"] != "" and b["ticker_hint"] != "" and a["ticker"] == b["ticker_hint"]) else 0.0

    feat_rows.append({
        "semantic_cosine_sim": round(cos_sim, 4),
        "entity_fuzzy_score": round(ent_fuzzy, 4),
        "date_diff_days": date_diff,
        "temporal_decay": round(temp_decay, 4),
        "amount_rel_diff": round(amt_rel_diff, 4),
        "amount_exact_tol": amt_exact_tol,
        "currency_match": curr_match,
        "event_type_match": evt_match,
        "ticker_overlap": tkr_overlap,
    })

feat_df = pd.DataFrame(feat_rows)
FEATURE_COLS = list(feat_df.columns)
full_df = pd.concat([pairs_df, feat_df], axis=1)

print("\n" + "=" * 80)
print("STEP 5: Mean Hybrid Feature Values by Pair Type")
print("=" * 80)
print(full_df.groupby("pair_type")[FEATURE_COLS].mean().round(3).to_string())

# Step 5 - Graph 1: Feature Correlation Heatmap
fig, ax = plt.subplots(figsize=(9.5, 6.5))
corr_mat = full_df[FEATURE_COLS + ["label"]].corr()
sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, square=True, linewidths=0.4)
ax.set_title("Feature Correlation Matrix (Including Target Match Label)", fontsize=11, fontweight="bold")
plt.tight_layout()
plt.show()

# Step 5 - Graph 2: Key Feature Distributions by Match Class
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
sns.boxplot(data=full_df, x="label", y="semantic_cosine_sim", ax=axes[0], palette=["#FCA5A5", "#86EFAC"])
axes[0].set_title("Semantic Cosine Similarity", fontsize=10, fontweight="bold")
axes[0].set_xticklabels(["Non-Match (0)", "Match (1)"])

sns.boxplot(data=full_df, x="label", y="entity_fuzzy_score", ax=axes[1], palette=["#FCA5A5", "#86EFAC"])
axes[1].set_title("Entity Fuzzy Score", fontsize=10, fontweight="bold")
axes[1].set_xticklabels(["Non-Match (0)", "Match (1)"])

sns.boxplot(data=full_df[full_df["date_diff_days"] <= 150], x="label", y="date_diff_days", ax=axes[2], palette=["#FCA5A5", "#86EFAC"])
axes[2].set_title("Date Difference (Days, <=150d)", fontsize=10, fontweight="bold")
axes[2].set_xticklabels(["Non-Match (0)", "Match (1)"])
plt.tight_layout()
plt.show()

# %%
# ==============================================================================
# STEP 6: Training & Evaluation Across 3 Baselines + 7 Supervised ML Models
# ==============================================================================
train_df = full_df[full_df["split"] == "train"].reset_index(drop=True)
val_df = full_df[full_df["split"] == "val"].reset_index(drop=True)
test_df = full_df[full_df["split"] == "test"].reset_index(drop=True)

X_train, y_train = train_df[FEATURE_COLS], train_df["label"].values
X_val, y_val = val_df[FEATURE_COLS], val_df["label"].values
X_test, y_test = test_df[FEATURE_COLS], test_df["label"].values

b1_pred = ((test_df["ticker_overlap"] == 1.0) & (test_df["date_diff_days"] <= 3) & (test_df["amount_exact_tol"] == 1.0)).astype(int).values
b1_prob = b1_pred.astype(float)

b2_pred = ((test_df["entity_fuzzy_score"] >= 0.85) & (test_df["date_diff_days"] <= 5)).astype(int).values
b2_prob = (0.5 * test_df["entity_fuzzy_score"] + 0.5 * test_df["temporal_decay"]).values

emb_clf = LogisticRegression(random_state=SEED)
emb_clf.fit(X_train[["semantic_cosine_sim"]], y_train)
b3_prob = emb_clf.predict_proba(X_test[["semantic_cosine_sim"]])[:, 1]
b3_pred = (b3_prob >= 0.5).astype(int)

ml_models = {
    "Logistic Regression (ML)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
    "SVM - RBF (ML)": make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=SEED)),
    "MLP Neural Net (ML)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=SEED)),
    "Random Forest (ML)": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
    "XGBoost (ML)": XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=SEED, eval_metric="logloss"),
    "CatBoost (ML)": CatBoostClassifier(iterations=200, learning_rate=0.05, depth=6, random_seed=SEED, verbose=0),
    "LightGBM (ML)": lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=SEED, verbose=-1),
}


def eval_metrics(name, y_true, y_pred, y_prob):
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "Brier Score": brier_score_loss(y_true, y_prob),
    }


results_list = [
    eval_metrics("Exact-Key Rule", y_test, b1_pred, b1_prob),
    eval_metrics("Fuzzy + Date Rule", y_test, b2_pred, b2_prob),
    eval_metrics("Embedding-Only (LR)", y_test, b3_pred, b3_prob),
]
ml_probs, ml_preds, lgb_base = {}, {}, None

for m_name, base_est in ml_models.items():
    base_est.fit(X_train, y_train)
    cal_est = CalibratedClassifierCV(FrozenEstimator(base_est), method="isotonic")
    cal_est.fit(X_val, y_val)
    prob = cal_est.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    ml_probs[m_name] = prob
    ml_preds[m_name] = pred
    results_list.append(eval_metrics(m_name, y_test, pred, prob))
    if m_name == "LightGBM (ML)":
        lgb_base = base_est

hyb_prob = ml_probs["LightGBM (ML)"]
hyb_pred = ml_preds["LightGBM (ML)"]
results_df = pd.DataFrame(results_list)

print("\n" + "=" * 80)
print("STEP 6: Test Set Evaluation — 3 Baselines + 7 Supervised ML Models (>= 2024)")
print("=" * 80)
print(results_df.round(4).to_string(index=False))

# Step 6 - Graph 1: Accuracy, Precision, Recall & F1 Comparison
fig, ax = plt.subplots(figsize=(12.5, 6.2))
melted = results_df.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1-Score"], var_name="Metric", value_name="Score")
sns.barplot(data=melted, y="Model", x="Score", hue="Metric", ax=ax, palette=["#6366F1", "#2563EB", "#16A34A", "#F59E0B"], edgecolor="black", linewidth=0.5)
ax.set_xlim(0, 1.12)
ax.set_title("Model Performance Comparison Across Baselines & 7 ML Models", fontsize=12, fontweight="bold", pad=22)
ax.set_xlabel("Score")
ax.set_ylabel("")
for c in ax.containers:
    ax.bar_label(c, fmt="%.3f", fontsize=7.0, padding=3)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, frameon=True)
plt.tight_layout()
plt.show()

# Step 6 - Graph 2: ROC Curves & Calibration Curves Across 7 ML Models
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
roc_palette = ["#64748B", "#8B5CF6", "#EC4899", "#0EA5E9", "#EA580C", "#D97706", "#16A34A"]
for (m_name, prob), col in zip(ml_probs.items(), roc_palette):
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc_v = roc_auc_score(y_test, prob)
    axes[0].plot(fpr, tpr, label=f"{m_name} (AUC={auc_v:.3f})", linewidth=1.8, color=col)
axes[0].plot([0, 1], [0, 1], "k--", linewidth=1.0)
axes[0].set_title("ROC Curves Across 7 ML Models", fontsize=11, fontweight="bold")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend(fontsize=8.0, loc="lower right")

for m_name, col in [("Logistic Regression (ML)", "#64748B"), ("XGBoost (ML)", "#EA580C"), ("CatBoost (ML)", "#D97706"), ("LightGBM (ML)", "#16A34A")]:
    frac_pos, mean_pred = calibration_curve(y_test, ml_probs[m_name], n_bins=10)
    axes[1].plot(mean_pred, frac_pos, marker="o", linewidth=1.8, label=m_name, color=col)
axes[1].plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
axes[1].set_title("Probability Calibration Curves (Reliability Diagram)", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Mean Predicted Probability")
axes[1].set_ylabel("Fraction of True Matches")
axes[1].legend(fontsize=8.0, loc="upper left")
plt.tight_layout()
plt.show()

# Step 6 - Graph 3: Confusion Matrices for Top 3 Gradient Boosted ML Models
fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
for ax_i, m_name in zip(axes, ["XGBoost (ML)", "CatBoost (ML)", "LightGBM (ML)"]):
    cm = confusion_matrix(y_test, ml_preds[m_name])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax_i,
                xticklabels=["Non-Match", "Match"], yticklabels=["Non-Match", "Match"])
    ax_i.set_title(f"{m_name}\n(Acc={accuracy_score(y_test, ml_preds[m_name]):.3f})", fontsize=10, fontweight="bold")
    ax_i.set_xlabel("Predicted")
    ax_i.set_ylabel("Actual")
plt.tight_layout()
plt.show()

# %%
# ==============================================================================
# STEP 7: Explainable AI (TreeSHAP) & Operational Decision Routing
# ==============================================================================
shap_matrix = lgb_base.predict(X_test, pred_contrib=True)[:, :-1]
mean_abs_shap = np.abs(shap_matrix).mean(axis=0)
shap_imp_df = pd.DataFrame({"Feature": FEATURE_COLS, "Mean |SHAP|": mean_abs_shap}).sort_values("Mean |SHAP|", ascending=True)

routing = np.where(hyb_prob >= 0.90, "Auto-Match (>=0.90)",
          np.where(hyb_prob >= 0.55, "HITL Review (0.55-0.89)", "Unmatched (<0.55)"))
test_df["pred_prob"] = hyb_prob
test_df["routing_bucket"] = routing

print("\n" + "=" * 80)
print("STEP 7: Explainability (TreeSHAP) & Decision Routing")
print("=" * 80)
print(shap_imp_df.sort_values("Mean |SHAP|", ascending=False).round(4).to_string(index=False))
print("\nOperational Routing Counts:\n", test_df["routing_bucket"].value_counts().to_string())

sample_pos_i = int(np.where(y_test == 1)[0][0])
sample_hneg_i = int(np.where(test_df["pair_type"] == "hard_neg_same_company_diff_date")[0][0])
for tag, idx_s in [("Sample True Match", sample_pos_i), ("Sample Hard Negative", sample_hneg_i)]:
    row_s = test_df.iloc[idx_s]
    contrib = sorted(zip(FEATURE_COLS, shap_matrix[idx_s]), key=lambda x: -abs(x[1]))[:4]
    print(f"\n  [{tag}] {row_s['sys_a_id']} <-> {row_s['sys_b_id']} | True={row_s['label']} | Prob={row_s['pred_prob']:.3f} | Route={row_s['routing_bucket']}")
    print("    Top SHAP Drivers:", ", ".join([f"{f}: {v:+.3f}" for f, v in contrib]))

# Step 7 - Graph: SHAP Global Importance & Decision Routing
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
axes[0].barh(shap_imp_df["Feature"], shap_imp_df["Mean |SHAP|"], color="#0F766E", edgecolor="black", linewidth=0.5)
axes[0].set_title("Global Feature Importance (Mean |TreeSHAP|)", fontsize=11, fontweight="bold")
axes[0].set_xlabel("Mean |SHAP Value|")

route_counts = test_df["routing_bucket"].value_counts()
route_colors = {"Auto-Match (>=0.90)": "#16A34A", "HITL Review (0.55-0.89)": "#F59E0B", "Unmatched (<0.55)": "#DC2626"}
bars = axes[1].bar(route_counts.index, route_counts.values, color=[route_colors[k] for k in route_counts.index], edgecolor="black", linewidth=0.5)
axes[1].set_title("Operational Decision Routing (Test Set)", fontsize=11, fontweight="bold")
axes[1].set_ylabel("Pair Count")
axes[1].tick_params(axis="x", rotation=10)
axes[1].bar_label(bars, fontsize=9, padding=2)
plt.tight_layout()
plt.show()

# %%
# ==============================================================================
# STEP 8: Cross-System Semantic Search Demo & Score Visualization
# ==============================================================================
def semantic_search(query: str, top_k: int = 5):
    q_emb = embed_model.encode([query.lower()], normalize_embeddings=True)[0]
    scores_a = emb_a @ q_emb
    scores_b = emb_b @ q_emb
    top_a = np.argsort(-scores_a)[:top_k]
    top_b = np.argsort(-scores_b)[:top_k]
    print(f"\nQuery: \"{query}\"")
    print("  Top System A (Corporate Actions) Hits:")
    for rank, i in enumerate(top_a, 1):
        print(f"    {rank}. [{scores_a[i]:.3f}] {sys_a_df.loc[i, 'sys_a_id']} | {sys_a_df.loc[i, 'raw_message']}")
    print("  Top System B (Deal Management) Hits:")
    for rank, i in enumerate(top_b, 1):
        print(f"    {rank}. [{scores_b[i]:.3f}] {sys_b_df.loc[i, 'sys_b_id']} | {sys_b_df.loc[i, 'ops_description']}")
    return top_a, scores_a[top_a], top_b, scores_b[top_b]


print("\n" + "=" * 80)
print("STEP 8: Cross-System Semantic Search")
print("=" * 80)
ta, sa, tb, sb = semantic_search("Apple cash dividend 2024", top_k=5)
semantic_search("Tata Consultancy Services dividend India", top_k=3)
semantic_search("NVIDIA stock split", top_k=3)

# Step 8 - Graph: Top-5 Semantic Search Similarity Scores
fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
lbls_a = [sys_a_df.loc[i, "sys_a_id"] for i in ta][::-1]
lbls_b = [sys_b_df.loc[i, "sys_b_id"] for i in tb][::-1]
axes[0].barh(lbls_a, sa[::-1], color="#2563EB", edgecolor="black", linewidth=0.5)
axes[0].set_xlim(0, 1.0)
axes[0].set_title("Top-5 System A Search Scores ('Apple cash dividend 2024')", fontsize=10, fontweight="bold")
axes[0].set_xlabel("Cosine Similarity")

axes[1].barh(lbls_b, sb[::-1], color="#EA580C", edgecolor="black", linewidth=0.5)
axes[1].set_xlim(0, 1.0)
axes[1].set_title("Top-5 System B Search Scores ('Apple cash dividend 2024')", fontsize=10, fontweight="bold")
axes[1].set_xlabel("Cosine Similarity")
plt.tight_layout()
plt.show()
