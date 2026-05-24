import os
import sqlite3
import json
import csv
import io
from flask import Flask, render_template, request, redirect, url_for, flash, g, Response
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
from werkzeug.utils import secure_filename
from collections import Counter

app = Flask(__name__)
app.secret_key = "mba_secret_2025"

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "static", "uploads")
DATABASE      = os.path.join(os.path.dirname(__file__), "instance", "mba.db")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(os.path.dirname(DATABASE), exist_ok=True)

# 5 MB upload cap — prevents large CSV from crashing the server
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024


# ── DB helpers ────────────────────────────────────────────────────────────────

def get_db():
    db = getattr(g, "_database", None)
    if db is None:
        db = g._database = sqlite3.connect(DATABASE)
        db.row_factory = sqlite3.Row
    return db


@app.teardown_appcontext
def close_db(_):
    db = getattr(g, "_database", None)
    if db is not None:
        db.close()


def init_db():
    """Create tables if they don't exist. Safe to call multiple times."""
    db = sqlite3.connect(DATABASE)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS analyses (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            filename       TEXT    NOT NULL,
            min_sup        REAL    NOT NULL,
            min_conf       REAL    NOT NULL,
            n_trans        INTEGER,
            n_items        INTEGER,
            n_freq         INTEGER,
            n_rules        INTEGER,
            rules_json     TEXT,
            freq_json      TEXT,
            item_freq_json TEXT,
            created_at     DATETIME DEFAULT CURRENT_TIMESTAMP
        );
    """)
    db.commit()
    db.close()


# Call init_db at import time so it runs under gunicorn / any WSGI server too
init_db()


# ── Mining logic ──────────────────────────────────────────────────────────────

def run_apriori(filepath, min_support, min_confidence):
    """
    Parse CSV, run Apriori, return a dict with all result data.
    Each row in the CSV is one transaction; items are comma-separated.
    """
    transactions = []
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            items = [
                i.strip()
                for i in line.strip().split(",")
                if i.strip() and i.strip().lower() != "nan"
            ]
            if items:
                transactions.append(items)

    transactions = [t for t in transactions if t]

    if not transactions:
        raise ValueError("No valid transactions found in the uploaded file.")

    te = TransactionEncoder()
    te_array = te.fit(transactions).transform(transactions)
    df_enc = pd.DataFrame(te_array, columns=te.columns_)

    freq_items = apriori(df_enc, min_support=min_support, use_colnames=True)
    freq_items["itemsets_str"] = freq_items["itemsets"].apply(
        lambda x: ", ".join(sorted(x))
    )
    freq_items_sorted = freq_items.sort_values("support", ascending=False)

    rules_list = []
    if not freq_items.empty:
        rules = association_rules(
            freq_items, metric="confidence", min_threshold=min_confidence
        )
        rules = rules.sort_values("lift", ascending=False)
        for _, r in rules.iterrows():
            rules_list.append({
                "antecedents": ", ".join(sorted(r["antecedents"])),
                "consequents": ", ".join(sorted(r["consequents"])),
                "support":     round(float(r["support"]),    4),
                "confidence":  round(float(r["confidence"]), 4),
                "lift":        round(float(r["lift"]),       4),
            })

    freq_list = [
        {"itemset": row["itemsets_str"], "support": round(float(row["support"]), 4)}
        for _, row in freq_items_sorted.iterrows()
    ]

    # Top-10 individual item frequencies for the bar chart
    flat     = [item for t in transactions for item in t]
    top_items = Counter(flat).most_common(10)
    item_freq = [{"item": i, "count": c} for i, c in top_items]
    max_count  = top_items[0][1] if top_items else 1  # for percentage scaling

    return {
        "n_trans":    len(transactions),
        "n_items":    len(te.columns_),
        "n_freq":     len(freq_items),
        "n_rules":    len(rules_list),
        "rules":      rules_list[:50],
        "freq":       freq_list[:20],
        "item_freq":  item_freq,
        "max_count":  max_count,
    }


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    db       = get_db()
    analyses = db.execute(
        "SELECT * FROM analyses ORDER BY created_at DESC"
    ).fetchall()
    return render_template("index.html", analyses=analyses)


@app.route("/analyze", methods=["POST"])
def analyze():
    file     = request.files.get("file")
    min_sup  = float(request.form.get("min_support",    0.02))
    min_conf = float(request.form.get("min_confidence", 0.30))

    if not file or not file.filename:
        flash("Please select a CSV file before running the analysis.")
        return redirect(url_for("index"))

    if not file.filename.lower().endswith(".csv"):
        flash("Only .csv files are supported.")
        return redirect(url_for("index"))

    # Secure the filename to prevent path traversal attacks
    safe_name = secure_filename(file.filename)
    filepath  = os.path.join(UPLOAD_FOLDER, safe_name)
    file.save(filepath)

    try:
        result = run_apriori(filepath, min_sup, min_conf)
    except Exception as e:
        flash(f"Analysis failed: {e}")
        return redirect(url_for("index"))

    db  = get_db()
    cur = db.execute(
        """INSERT INTO analyses
           (filename, min_sup, min_conf, n_trans, n_items,
            n_freq, n_rules, rules_json, freq_json, item_freq_json)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (
            safe_name,
            min_sup,
            min_conf,
            result["n_trans"],
            result["n_items"],
            result["n_freq"],
            result["n_rules"],
            json.dumps(result["rules"]),
            json.dumps(result["freq"]),
            json.dumps(result["item_freq"]),   # ← now stored
        ),
    )
    db.commit()
    analysis_id = cur.lastrowid

    return render_template(
        "result.html",
        analysis_id=analysis_id,
        filename=safe_name,
        min_sup=min_sup,
        min_conf=min_conf,
        **result,
    )


@app.route("/history/<int:aid>")
def history_detail(aid):
    db  = get_db()
    row = db.execute("SELECT * FROM analyses WHERE id=?", (aid,)).fetchone()
    if not row:
        flash("Analysis not found.")
        return redirect(url_for("index"))

    rules     = json.loads(row["rules_json"])
    freq      = json.loads(row["freq_json"])
    # Gracefully handle rows created before item_freq_json column existed
    raw_if    = row["item_freq_json"]
    item_freq = json.loads(raw_if) if raw_if else []
    max_count = max((x["count"] for x in item_freq), default=1)

    return render_template(
        "result.html",
        analysis_id=row["id"],
        filename=row["filename"],
        min_sup=row["min_sup"],
        min_conf=row["min_conf"],
        n_trans=row["n_trans"],
        n_items=row["n_items"],
        n_freq=row["n_freq"],
        n_rules=row["n_rules"],
        rules=rules,
        freq=freq,
        item_freq=item_freq,
        max_count=max_count,
    )


@app.route("/delete/<int:aid>", methods=["POST"])
def delete_analysis(aid):
    db = get_db()
    db.execute("DELETE FROM analyses WHERE id=?", (aid,))
    db.commit()
    flash("Analysis deleted.")
    return redirect(url_for("index"))


@app.route("/export/<int:aid>")
def export_csv(aid):
    """Download the association rules for a past analysis as a CSV file."""
    db  = get_db()
    row = db.execute("SELECT * FROM analyses WHERE id=?", (aid,)).fetchone()
    if not row:
        flash("Analysis not found.")
        return redirect(url_for("index"))

    rules = json.loads(row["rules_json"])

    output = io.StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=["antecedents", "consequents", "support", "confidence", "lift"],
    )
    writer.writeheader()
    writer.writerows(rules)

    response = Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="rules_{aid}.csv"'
        },
    )
    return response


if __name__ == "__main__":
    app.run(debug=True)