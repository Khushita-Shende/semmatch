import io
import os
import re
import random
import threading
import webbrowser
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Optional

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
)
import lightgbm as lgb
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

SEED = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_CSV_PATH = os.path.join(BASE_DIR, "dataset", "raw_corporate_actions.csv")
HTML_PATH = os.path.join(BASE_DIR, "index.html")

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

FEATURE_COLS = [
    "semantic_cosine_sim",
    "entity_fuzzy_score",
    "date_diff_days",
    "temporal_decay",
    "amount_rel_diff",
    "amount_exact_tol",
    "currency_match",
    "event_type_match",
    "ticker_overlap",
]


def normalize_raw_dates(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    parsed = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    mask = parsed.isna()
    if mask.any():
        parsed.loc[mask] = pd.to_datetime(s[mask], dayfirst=True, format="mixed", errors="coerce")
    return parsed.dt.strftime("%Y-%m-%d")


def normalize_entity(name: str) -> str:
    if not isinstance(name, str):
        return ""
    s = re.sub(r"[^a-z0-9 ]", " ", name.strip().lower())
    for suf in ["incorporated", "corporation", "corp", "limited", "ltd", "inc", "company", "group", "plc", "p l c", "se", "the"]:
        s = re.sub(rf"\b{suf}\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def parse_amount_from_terms(terms):
    if terms is None or (isinstance(terms, float) and np.isnan(terms)):
        return None, ""
    if isinstance(terms, (int, float)):
        return round(float(terms), 4), ""
    low = str(terms).lower()
    curr = "USD" if ("$" in low or "usd" in low or "cent" in low) else ("INR" if ("rs" in low or "inr" in low or "₹" in low) else "")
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


def infer_event_type(desc: str) -> str:
    low = str(desc).lower()
    if "split" in low or "splf" in low or "share adjustment" in low:
        return "STOCK_SPLIT"
    if "merger" in low or "mrgr" in low or "acqui" in low:
        return "MERGER"
    return "CASH_DIVIDEND"


def simplify_name(name: str) -> str:
    if name in COMPANY_ALIASES:
        return random.choice(COMPANY_ALIASES[name])
    for suffix in [", Inc.", " Inc.", " Corporation", " Corp.", " Limited", " Ltd.", " Company", " Group", " plc", " p.l.c.", " SE", " Incorporated"]:
        name = name.replace(suffix, "")
    return name.strip(" ,.")


def format_amount_human(amount: float, curr: str) -> str:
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


def format_split_human(ratio: float) -> str:
    if ratio >= 1:
        r_int = int(ratio) if ratio == int(ratio) else round(ratio, 2)
        return random.choice([f"{r_int}-for-1 stock split", f"{r_int}:1 share split", f"Stock split ({r_int}x)"])
    inv = round(1.0 / ratio, 2)
    return f"1-for-{int(inv) if inv == int(inv) else inv} reverse stock split"


def pick_col(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    low_map = {c.strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand in low_map:
            return low_map[cand]
    return None


def compute_pair_features(a_row: dict, b_row: dict, cos_sim: float) -> dict:
    ent_fuzzy = fuzz.token_set_ratio(a_row["norm_entity"], b_row["norm_entity"]) / 100.0
    try:
        d_a = datetime.strptime(str(a_row["date"]), "%Y-%m-%d")
        d_b = datetime.strptime(str(b_row["date"]), "%Y-%m-%d")
        date_diff = abs((d_a - d_b).days)
    except Exception:
        date_diff = 30
    temp_decay = float(np.exp(-date_diff / 7.0))

    val_a = a_row["norm_amount"]
    val_b = b_row["norm_amount"]
    if val_a is not None and val_b is not None and not pd.isna(val_a) and not pd.isna(val_b) and float(val_a) > 0:
        amt_rel_diff = min(abs(float(val_a) - float(val_b)) / float(val_a), 5.0)
        amt_exact_tol = 1.0 if amt_rel_diff <= 0.02 else 0.0
    else:
        amt_rel_diff, amt_exact_tol = 1.0, 0.0

    ca = str(a_row["norm_currency"]).upper()
    cb = str(b_row["norm_currency"]).upper()
    curr_match = 1.0 if (ca != "" and cb != "" and ca == cb) else 0.0
    evt_match = 1.0 if a_row["norm_event"] == b_row["norm_event"] else 0.0
    ta = str(a_row.get("ticker") or "").upper().strip()
    tb = str(b_row.get("ticker") or b_row.get("ticker_hint") or "").upper().strip()
    tkr_overlap = 1.0 if (ta != "" and tb != "" and ta == tb) else 0.0

    return {
        "semantic_cosine_sim": round(float(cos_sim), 4),
        "entity_fuzzy_score": round(float(ent_fuzzy), 4),
        "date_diff_days": int(date_diff),
        "temporal_decay": round(float(temp_decay), 4),
        "amount_rel_diff": round(float(amt_rel_diff), 4),
        "amount_exact_tol": float(amt_exact_tol),
        "currency_match": float(curr_match),
        "event_type_match": float(evt_match),
        "ticker_overlap": float(tkr_overlap),
    }


class AppState:
    def __init__(self):
        random.seed(SEED)
        np.random.seed(SEED)

        self.raw_df = pd.read_csv(RAW_CSV_PATH)
        self.raw_df["ex_date"] = normalize_raw_dates(self.raw_df["ex_date"])

        sys_a_rows, sys_b_rows, event_map = [], [], {}
        for idx, row in self.raw_df.iterrows():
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
            raw_msg = (
                f"MT564 :22F::CAEV//DVCA | {company.upper()} ({ticker_clean}) | {curr} {row['amount']:.4f} | EXDT:{ex_dt:%Y%m%d} PAYDT:{pay_dt:%Y%m%d}"
                if ca_code == "DVCA"
                else f"MT564 :22F::CAEV//SPLF | {company.upper()} ({ticker_clean}) | RATIO:{row['split_ratio']}:1 | EXDT:{ex_dt:%Y%m%d} EFFDT:{pay_dt:%Y%m%d}"
            )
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
            settle_shift = random.randint(-2, 4) if r_lag < 0.60 else (random.randint(5, 25) if r_lag < 0.80 else random.randint(30, 95))
            settle_dt = pay_dt + timedelta(days=settle_shift)
            settle_str = settle_dt.strftime(random.choice(["%d %b %Y", "%b %d, %Y", "%d-%m-%Y", "%Y/%m/%d"]))
            quarter = f"Q{((ex_dt.month - 1) // 3) + 1} {ex_dt.year}"
            cp_disp = alias if random.random() > 0.18 else random.choice(["Custody Escrow Account", "Client Securities Wire", "Corporate Treasury Pool"])

            if row["event_type"] == "CASH_DIVIDEND":
                r_amt = random.random()
                if r_amt < 0.22:
                    amt_h, terms = "Rate TBD", ""
                elif r_amt < 0.42:
                    amt_h = format_amount_human(row["amount"] * random.choice([0.70, 0.80, 0.85, 1.15, 1.30]), curr)
                    terms = amt_h
                else:
                    amt_h = format_amount_human(row["amount"], curr)
                    terms = amt_h
                desc = random.choice([
                    f"{cp_disp} {quarter} Cash Dividend Payout - {amt_h} - Value Dt {settle_str}",
                    f"Client distribution for {cp_disp} ordinary dividend ({amt_h}), settle {settle_str}",
                    f"Dividend settlement | {cp_disp} | {amt_h} | Ref Pay Date {settle_str}",
                    f"{cp_disp} - Quarterly Div Escrow Credit ({amt_h}) due {settle_str}",
                ])
            else:
                spl_h = format_split_human(row["split_ratio"])
                desc = random.choice([
                    f"{cp_disp} Corporate Event: {spl_h} effective {settle_str}",
                    f"Share adjustment booking for {cp_disp} - {spl_h} - Val Dt {settle_str}",
                    f"{cp_disp} Equity Split Settlement ({spl_h}) around {settle_str}",
                ])
                terms = spl_h

            sys_b_rows.append({
                "sys_b_id": b_id,
                "counterparty_name": cp_disp,
                "ticker_hint": ticker_clean if random.random() > 0.65 else "",
                "currency": curr if random.random() > 0.15 else "",
                "amount_or_terms": terms,
                "settlement_date": settle_dt.strftime("%Y-%m-%d"),
                "ops_description": desc,
            })

        self.default_sys_a = pd.DataFrame(sys_a_rows)
        self.default_sys_b = pd.DataFrame(sys_b_rows).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

        self._enrich_system_a(self.default_sys_a)
        self._enrich_system_b(self.default_sys_b)

        print("Loading SentenceTransformer ('all-MiniLM-L6-v2') & training ML models...")
        self.embed_model = SentenceTransformer("all-MiniLM-L6-v2")
        default_emb_a = self.embed_model.encode(self.default_sys_a["norm_text"].tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=False)
        default_emb_b = self.embed_model.encode(self.default_sys_b["norm_text"].tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=False)

        a_id_to_idx = {aid: i for i, aid in enumerate(self.default_sys_a["sys_a_id"])}
        b_id_to_idx = {bid: i for i, bid in enumerate(self.default_sys_b["sys_b_id"])}
        a_lookup = self.default_sys_a.set_index("sys_a_id").to_dict("index")
        b_lookup = self.default_sys_b.set_index("sys_b_id").to_dict("index")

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
                nearest_same = min(others_same, key=lambda e: abs((datetime.strptime(event_map[e][3], "%Y-%m-%d") - cur_dt).days))
                pairs.append({"sys_a_id": aid, "sys_b_id": event_map[nearest_same][1], "label": 0, "pair_type": "hard_neg_same_company_diff_date", "split": split})
            others_ym = [e for e in by_ym[exd[:7]] if event_map[e][2] != tkr]
            if others_ym:
                pairs.append({"sys_a_id": aid, "sys_b_id": event_map[random.choice(others_ym)][1], "label": 0, "pair_type": "hard_neg_same_month_diff_company", "split": split})

        pairs_df = pd.DataFrame(pairs).drop_duplicates(subset=["sys_a_id", "sys_b_id"]).reset_index(drop=True)
        feat_rows = [
            compute_pair_features(
                a_lookup[pr["sys_a_id"]],
                b_lookup[pr["sys_b_id"]],
                float(np.dot(default_emb_a[a_id_to_idx[pr["sys_a_id"]]], default_emb_b[b_id_to_idx[pr["sys_b_id"]]])),
            )
            for _, pr in pairs_df.iterrows()
        ]

        full_df = pd.concat([pairs_df, pd.DataFrame(feat_rows)], axis=1)
        train_df = full_df[full_df["split"] == "train"].reset_index(drop=True)
        val_df = full_df[full_df["split"] == "val"].reset_index(drop=True)
        test_df = full_df[full_df["split"] == "test"].reset_index(drop=True)

        X_tr, y_tr = train_df[FEATURE_COLS], train_df["label"].values
        X_va, y_va = val_df[FEATURE_COLS], val_df["label"].values
        X_te, y_te = test_df[FEATURE_COLS], test_df["label"].values

        ml_models = {
            "Logistic Regression (ML)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
            "SVM - RBF (ML)": make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=SEED)),
            "MLP Neural Net (ML)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=SEED)),
            "Random Forest (ML)": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
            "XGBoost (ML)": XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=SEED, eval_metric="logloss"),
            "CatBoost (ML)": CatBoostClassifier(iterations=200, learning_rate=0.05, depth=6, random_seed=SEED, verbose=0),
            "LightGBM (ML)": lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=SEED, verbose=-1),
        }

        b1_pred = ((test_df["ticker_overlap"] == 1.0) & (test_df["date_diff_days"] <= 3) & (test_df["amount_exact_tol"] == 1.0)).astype(int).values
        b2_pred = ((test_df["entity_fuzzy_score"] >= 0.85) & (test_df["date_diff_days"] <= 5)).astype(int).values
        b2_prob = (0.5 * test_df["entity_fuzzy_score"] + 0.5 * test_df["temporal_decay"]).values
        emb_clf = LogisticRegression(random_state=SEED).fit(X_tr[["semantic_cosine_sim"]], y_tr)
        b3_prob = emb_clf.predict_proba(X_te[["semantic_cosine_sim"]])[:, 1]
        b3_pred = (b3_prob >= 0.5).astype(int)

        def metrics_row(name, yt, yp, ypr):
            return {
                "model": name,
                "accuracy": round(float(accuracy_score(yt, yp)), 4),
                "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
                "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
                "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
                "auc": round(float(roc_auc_score(yt, ypr)), 4),
                "brier": round(float(brier_score_loss(yt, ypr)), 4),
            }

        self.model_metrics = [
            metrics_row("Exact-Key Rule", y_te, b1_pred, b1_pred.astype(float)),
            metrics_row("Fuzzy + Date Rule", y_te, b2_pred, b2_prob),
            metrics_row("Embedding-Only (LR)", y_te, b3_pred, b3_prob),
        ]

        self.lgb_base = None
        self.cal_lgb = None
        self.confusion = {"tn": 0, "fp": 0, "fn": 0, "tp": 0}
        for m_name, est in ml_models.items():
            est.fit(X_tr, y_tr)
            cal = CalibratedClassifierCV(FrozenEstimator(est), method="isotonic")
            cal.fit(X_va, y_va)
            prob = cal.predict_proba(X_te)[:, 1]
            pred = (prob >= 0.5).astype(int)
            self.model_metrics.append(metrics_row(m_name, y_te, pred, prob))
            if m_name == "LightGBM (ML)":
                self.lgb_base = est
                self.cal_lgb = cal
                test_df["pred_prob"] = prob
                tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
                self.confusion = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

        test_df["routing"] = np.where(
            test_df["pred_prob"] >= 0.90, "AUTO_MATCH",
            np.where(test_df["pred_prob"] >= 0.55, "HITL_REVIEW", "UNMATCHED")
        )
        self.default_shap = self.lgb_base.predict(X_te, pred_contrib=True)[:, :-1]
        self.global_shap = [
            {"feature": f, "importance": round(float(v), 4)}
            for f, v in sorted(zip(FEATURE_COLS, np.abs(self.default_shap).mean(axis=0)), key=lambda x: -x[1])
        ]

        # Print evaluation summary cleanly in terminal on startup
        print("\n" + "=" * 78)
        print("BENCHMARK RESULTS (Test Split >= 2024 | 3 Baselines + 7 ML Models)")
        print("=" * 78)
        print(pd.DataFrame(self.model_metrics).to_string(index=False))
        print("=" * 78 + "\n")

        # Active workspace state (starts on built-in test dataset; replaced dynamically when user uploads CSVs)
        self.active_source = "Built-in Historical Benchmark (2024–2026 Test Batch)"
        self.active_sys_a = self.default_sys_a
        self.active_sys_b = self.default_sys_b
        self.active_emb_a = default_emb_a
        self.active_emb_b = default_emb_b
        self.active_a_lookup = a_lookup
        self.active_b_lookup = b_lookup
        self.active_pairs = test_df
        self.active_shap = self.default_shap
        self.decisions = {}

    @staticmethod
    def _enrich_system_a(df: pd.DataFrame):
        df["norm_entity"] = df["issuer_name"].astype(str).apply(normalize_entity)
        df["norm_event"] = df["event_code"].astype(str).apply(infer_event_type)
        df["norm_amount"] = pd.to_numeric(df["value_or_ratio"], errors="coerce")
        df["norm_currency"] = df["currency"].astype(str).str.upper().str.strip()
        df["date"] = df["pay_date"].astype(str)
        df["norm_text"] = df.apply(
            lambda r: f"{r['norm_entity']} {r['norm_event'].replace('_', ' ').title()} {r['norm_currency']} {'' if pd.isna(r['norm_amount']) else r['norm_amount']} date {r['date']} | {r['raw_message']}",
            axis=1,
        )

    @staticmethod
    def _enrich_system_b(df: pd.DataFrame):
        parsed_b = df["amount_or_terms"].apply(parse_amount_from_terms)
        df["norm_entity"] = df["counterparty_name"].astype(str).apply(normalize_entity)
        df["norm_amount"] = [p[0] for p in parsed_b]
        df["norm_currency"] = [str(c).strip().upper() if str(c).strip() else p[1] for c, p in zip(df["currency"], parsed_b)]
        df["norm_event"] = df["ops_description"].astype(str).apply(infer_event_type)
        df["date"] = df["settlement_date"].astype(str)
        df["norm_text"] = df.apply(
            lambda r: f"{r['norm_entity']} {r['norm_event'].replace('_', ' ').title()} {r['norm_currency']} {'' if pd.isna(r['norm_amount']) else r['norm_amount']} date {r['date']} | {r['ops_description']}",
            axis=1,
        )


STATE: Optional[AppState] = None


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    global STATE
    STATE = AppState()
    if os.environ.get("AUTO_OPEN_BROWSER") == "1":
        threading.Timer(0.8, lambda: webbrowser.open("http://127.0.0.1:8000")).start()
    yield


app = FastAPI(title="Semantic Transaction Matching Platform", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def serve_home():
    with open(HTML_PATH, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/overview")
def get_overview():
    routing_counts = STATE.active_pairs["routing"].value_counts().to_dict()
    approved_cnt = sum(1 for v in STATE.decisions.values() if v == "APPROVED")
    rejected_cnt = sum(1 for v in STATE.decisions.values() if v == "REJECTED")
    return {
        "active_source": STATE.active_source,
        "sys_a_count": int(len(STATE.active_sys_a)),
        "sys_b_count": int(len(STATE.active_sys_b)),
        "total_pairs": int(len(STATE.active_pairs)),
        "routing_counts": routing_counts,
        "approved_count": approved_cnt,
        "rejected_count": rejected_cnt,
        "model_metrics": STATE.model_metrics,
        "shap_importance": STATE.global_shap,
        "confusion": STATE.confusion,
    }


@app.get("/api/search")
def search_records(q: str = Query(..., min_length=2), top_k: int = 5):
    q_emb = STATE.embed_model.encode([q.lower()], normalize_embeddings=True)[0]
    sa = STATE.active_emb_a @ q_emb
    sb = STATE.active_emb_b @ q_emb
    top_a = np.argsort(-sa)[:top_k]
    top_b = np.argsort(-sb)[:top_k]
    return {
        "query": q,
        "system_a": [
            {
                "id": str(STATE.active_sys_a.loc[i, "sys_a_id"]),
                "score": round(float(sa[i]), 3),
                "issuer": str(STATE.active_sys_a.loc[i, "issuer_name"]),
                "date": str(STATE.active_sys_a.loc[i, "date"]),
                "raw_message": str(STATE.active_sys_a.loc[i, "raw_message"]),
            }
            for i in top_a
        ],
        "system_b": [
            {
                "id": str(STATE.active_sys_b.loc[i, "sys_b_id"]),
                "score": round(float(sb[i]), 3),
                "counterparty": str(STATE.active_sys_b.loc[i, "counterparty_name"]),
                "date": str(STATE.active_sys_b.loc[i, "date"]),
                "ops_description": str(STATE.active_sys_b.loc[i, "ops_description"]),
            }
            for i in top_b
        ],
    }


@app.get("/api/queue")
def get_review_queue(bucket: str = "ALL", limit: int = 25):
    df_q = STATE.active_pairs if bucket == "ALL" else STATE.active_pairs[STATE.active_pairs["routing"] == bucket]
    sub = df_q.head(limit)
    items = []
    for idx, row in sub.iterrows():
        a = STATE.active_a_lookup[row["sys_a_id"]]
        b = STATE.active_b_lookup[row["sys_b_id"]]
        pair_key = f"{row['sys_a_id']}__{row['sys_b_id']}"
        shap_vals = [
            {"feature": f, "shap": round(float(v), 3)}
            for f, v in sorted(zip(FEATURE_COLS, STATE.active_shap[idx]), key=lambda x: -abs(x[1]))[:5]
        ]
        items.append({
            "pair_key": pair_key,
            "routing": row["routing"],
            "sys_a": {"id": str(row["sys_a_id"]), "issuer": str(a["issuer_name"]), "date": str(a["date"]), "raw": str(a["raw_message"])},
            "sys_b": {"id": str(row["sys_b_id"]), "counterparty": str(b["counterparty_name"]), "date": str(b["date"]), "raw": str(b["ops_description"])},
            "prob": round(float(row["pred_prob"]), 3),
            "decision": STATE.decisions.get(pair_key, "PENDING"),
            "shap": shap_vals,
        })
    return {"bucket": bucket, "items": items}


class ResolveReq(BaseModel):
    pair_key: str
    decision: str


@app.post("/api/resolve")
def resolve_pair(req: ResolveReq):
    STATE.decisions[req.pair_key] = req.decision
    return {"status": "ok", "pair_key": req.pair_key, "decision": req.decision}


def standardize_uploaded_df(raw_up: pd.DataFrame, system: str) -> pd.DataFrame:
    if raw_up.empty:
        raise HTTPException(status_code=400, detail=f"Uploaded {system} CSV is empty.")
    n = len(raw_up)
    if system == "A":
        c_id = pick_col(raw_up, ["sys_a_id", "id", "ca_id", "event_id", "record_id"])
        c_ent = pick_col(raw_up, ["issuer_name", "company_name", "company", "entity", "issuer", "name"])
        c_msg = pick_col(raw_up, ["raw_message", "description", "narrative", "text", "details", "event_description"])
        c_dt = pick_col(raw_up, ["pay_date", "ex_date", "date", "value_date", "settlement_date"])
        c_amt = pick_col(raw_up, ["value_or_ratio", "amount", "rate", "value", "price"])
        c_cur = pick_col(raw_up, ["currency", "curr", "ccy"])
        c_evt = pick_col(raw_up, ["event_code", "event_type", "type"])
        c_tkr = pick_col(raw_up, ["ticker", "symbol", "isin"])

        out = pd.DataFrame({
            "sys_a_id": raw_up[c_id].astype(str) if c_id else [f"UP-A-{i+1:04d}" for i in range(n)],
            "issuer_name": raw_up[c_ent].fillna("").astype(str) if c_ent else [""] * n,
            "raw_message": raw_up[c_msg].fillna("").astype(str) if c_msg else (raw_up[c_ent].fillna("").astype(str) if c_ent else [""] * n),
            "pay_date": normalize_raw_dates(raw_up[c_dt]).fillna("2025-01-01") if c_dt else ["2025-01-01"] * n,
            "value_or_ratio": pd.to_numeric(raw_up[c_amt], errors="coerce") if c_amt else [np.nan] * n,
            "currency": raw_up[c_cur].fillna("").astype(str) if c_cur else [""] * n,
            "event_code": raw_up[c_evt].fillna("").astype(str) if c_evt else [""] * n,
            "ticker": raw_up[c_tkr].fillna("").astype(str) if c_tkr else [""] * n,
        })
        STATE._enrich_system_a(out)
        return out
    else:
        c_id = pick_col(raw_up, ["sys_b_id", "id", "deal_id", "record_id", "tx_id"])
        c_ent = pick_col(raw_up, ["counterparty_name", "company_name", "company", "entity", "counterparty", "name"])
        c_msg = pick_col(raw_up, ["ops_description", "description", "narrative", "text", "notes", "deal_description"])
        c_dt = pick_col(raw_up, ["settlement_date", "pay_date", "date", "value_date", "ex_date"])
        c_amt = pick_col(raw_up, ["amount_or_terms", "amount", "terms", "value", "rate"])
        c_cur = pick_col(raw_up, ["currency", "curr", "ccy"])
        c_tkr = pick_col(raw_up, ["ticker_hint", "ticker", "symbol", "isin"])

        out = pd.DataFrame({
            "sys_b_id": raw_up[c_id].astype(str) if c_id else [f"UP-B-{i+1:04d}" for i in range(n)],
            "counterparty_name": raw_up[c_ent].fillna("").astype(str) if c_ent else [""] * n,
            "ops_description": raw_up[c_msg].fillna("").astype(str) if c_msg else (raw_up[c_ent].fillna("").astype(str) if c_ent else [""] * n),
            "settlement_date": normalize_raw_dates(raw_up[c_dt]).fillna("2025-01-01") if c_dt else ["2025-01-01"] * n,
            "amount_or_terms": raw_up[c_amt].fillna("").astype(str) if c_amt else [""] * n,
            "currency": raw_up[c_cur].fillna("").astype(str) if c_cur else [""] * n,
            "ticker_hint": raw_up[c_tkr].fillna("").astype(str) if c_tkr else [""] * n,
        })
        out["ticker"] = out["ticker_hint"]
        STATE._enrich_system_b(out)
        return out


@app.post("/api/upload-match")
async def upload_and_match(file_a: UploadFile = File(...), file_b: UploadFile = File(...)):
    try:
        df_a_raw = pd.read_csv(io.BytesIO(await file_a.read()))
        df_b_raw = pd.read_csv(io.BytesIO(await file_b.read()))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV files: {e}")

    df_a = standardize_uploaded_df(df_a_raw, "A")
    df_b = standardize_uploaded_df(df_b_raw, "B")

    emb_a = STATE.embed_model.encode(df_a["norm_text"].tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    emb_b = STATE.embed_model.encode(df_b["norm_text"].tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=False)

    a_rows = df_a.to_dict("records")
    b_rows = df_b.to_dict("records")
    sim_matrix = emb_a @ emb_b.T

    cand_rows, feat_rows = [], []
    top_k = min(3, len(b_rows))
    for i, a_rec in enumerate(a_rows):
        top_j_idx = np.argsort(-sim_matrix[i])[:top_k]
        best_pair = None
        best_feat = None
        best_prob = -1.0
        for j in top_j_idx:
            feat = compute_pair_features(a_rec, b_rows[j], float(sim_matrix[i, j]))
            X_one = pd.DataFrame([feat])[FEATURE_COLS]
            prob = float(STATE.cal_lgb.predict_proba(X_one)[0, 1])
            if prob > best_prob:
                best_prob = prob
                best_pair = {"sys_a_id": a_rec["sys_a_id"], "sys_b_id": b_rows[j]["sys_b_id"], "pred_prob": prob}
                best_feat = feat
        cand_rows.append(best_pair)
        feat_rows.append(best_feat)

    matched_df = pd.concat([pd.DataFrame(cand_rows), pd.DataFrame(feat_rows)], axis=1)
    matched_df["routing"] = np.where(
        matched_df["pred_prob"] >= 0.90, "AUTO_MATCH",
        np.where(matched_df["pred_prob"] >= 0.55, "HITL_REVIEW", "UNMATCHED")
    )

    STATE.active_source = f"Uploaded Batch ({file_a.filename} ↔ {file_b.filename})"
    STATE.active_sys_a = df_a
    STATE.active_sys_b = df_b
    STATE.active_emb_a = emb_a
    STATE.active_emb_b = emb_b
    STATE.active_a_lookup = df_a.set_index("sys_a_id").to_dict("index")
    STATE.active_b_lookup = df_b.set_index("sys_b_id").to_dict("index")
    STATE.active_pairs = matched_df.reset_index(drop=True)
    STATE.active_shap = STATE.lgb_base.predict(matched_df[FEATURE_COLS], pred_contrib=True)[:, :-1]
    STATE.decisions = {}

    return {
        "status": "ok",
        "source": STATE.active_source,
        "matched_pairs": int(len(matched_df)),
        "routing_counts": matched_df["routing"].value_counts().to_dict(),
    }


@app.post("/api/reset-demo")
def reset_demo():
    global STATE
    STATE = AppState()
    return {"status": "ok"}


@app.get("/api/sample-csv/{which}")
def download_sample_csv(which: str):
    sample_a = STATE.default_sys_a.tail(30)
    # Match exact DL IDs corresponding to the last 30 CA IDs (CA-1xxxx <-> DL-5xxxx) plus 5 extras
    target_b_ids = {f"DL-{int(aid.split('-')[1]) + 40000}" for aid in sample_a["sys_a_id"]}
    if which == "system_a":
        df = sample_a[["sys_a_id", "event_code", "ticker", "issuer_name", "currency", "value_or_ratio", "pay_date", "raw_message"]]
        fname = "sample_system_a.csv"
    elif which == "system_b":
        matched_b = STATE.default_sys_b[STATE.default_sys_b["sys_b_id"].isin(target_b_ids)]
        extra_b = STATE.default_sys_b[~STATE.default_sys_b["sys_b_id"].isin(target_b_ids)].head(5)
        df = pd.concat([matched_b, extra_b], ignore_index=True).sample(frac=1.0, random_state=SEED)[
            ["sys_b_id", "counterparty_name", "ticker_hint", "currency", "amount_or_terms", "settlement_date", "ops_description"]
        ]
        fname = "sample_system_b.csv"
    else:
        raise HTTPException(status_code=404, detail="Invalid sample type")
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv", headers={"Content-Disposition": f"attachment; filename={fname}"})


@app.get("/api/export-matches")
def export_matches():
    rows = []
    for _, r in STATE.active_pairs.iterrows():
        a = STATE.active_a_lookup[r["sys_a_id"]]
        b = STATE.active_b_lookup[r["sys_b_id"]]
        pk = f"{r['sys_a_id']}__{r['sys_b_id']}"
        rows.append({
            "sys_a_id": r["sys_a_id"],
            "issuer_name": a["issuer_name"],
            "sys_a_message": a["raw_message"],
            "sys_b_id": r["sys_b_id"],
            "counterparty_name": b["counterparty_name"],
            "sys_b_description": b["ops_description"],
            "match_probability": round(float(r["pred_prob"]), 4),
            "routing_status": r["routing"],
            "analyst_decision": STATE.decisions.get(pk, "PENDING"),
        })
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=reconciled_matches.csv"})


class CustomMatchReq(BaseModel):
    issuer_a: str
    desc_a: str
    date_a: str
    amount_a: float
    currency_a: str = "USD"
    event_a: str = "CASH_DIVIDEND"
    counterparty_b: str
    desc_b: str
    date_b: str
    terms_b: str
    currency_b: str = ""


@app.post("/api/match-custom")
def match_custom(req: CustomMatchReq):
    na = normalize_entity(req.issuer_a)
    nb = normalize_entity(req.counterparty_b)
    ev_b = infer_event_type(req.desc_b)
    amt_b, inf_c = parse_amount_from_terms(req.terms_b)
    curr_b = req.currency_b.strip().upper() or inf_c

    txt_a = f"{na} {req.event_a.replace('_',' ').title()} {req.currency_a} {req.amount_a} date {req.date_a} | {req.desc_a}"
    txt_b = f"{nb} {ev_b.replace('_',' ').title()} {curr_b} {amt_b if amt_b is not None else ''} date {req.date_b} | {req.desc_b}"
    embs = STATE.embed_model.encode([txt_a, txt_b], normalize_embeddings=True)
    cos_sim = float(np.dot(embs[0], embs[1]))

    a_rec = {"norm_entity": na, "date": req.date_a, "norm_amount": req.amount_a, "norm_currency": req.currency_a, "norm_event": req.event_a, "ticker": ""}
    b_rec = {"norm_entity": nb, "date": req.date_b, "norm_amount": amt_b, "norm_currency": curr_b, "norm_event": ev_b, "ticker": ""}
    feat = compute_pair_features(a_rec, b_rec, cos_sim)
    X_one = pd.DataFrame([feat])[FEATURE_COLS]
    prob = float(STATE.cal_lgb.predict_proba(X_one)[0, 1])
    shap_row = STATE.lgb_base.predict(X_one, pred_contrib=True)[0, :-1]
    bucket = "AUTO_MATCH" if prob >= 0.90 else ("HITL_REVIEW" if prob >= 0.55 else "UNMATCHED")
    return {
        "probability": round(prob, 4),
        "bucket": bucket,
        "features": feat,
        "shap": [{"feature": f, "shap": round(float(v), 3)} for f, v in sorted(zip(FEATURE_COLS, shap_row), key=lambda x: -abs(x[1]))[:5]],
    }


if __name__ == "__main__":
    os.environ["AUTO_OPEN_BROWSER"] = "1"
    uvicorn.run(app, host="127.0.0.1", port=8000)
