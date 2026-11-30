"""
app.py - Industrial / Home Energy Analytics (Flask)

Upgraded version:
  * real register / login (hashed passwords, SQLite)  - no shared password
  * every user has his own CSV (data/users/<id>/)      - no shared data
  * all /api/* routes need login
  * averages instead of sums for month / season comparison
  * forecast = best of several models (backtested) via prediction.py
  * time analysis (peak vs off-peak) and data-driven recommendations

Run:   pip install -r requirements.txt   then   python app.py
"""
import json
import os
import re
import secrets
import shutil
import sqlite3
import sys
import traceback
import warnings
from functools import wraps

import numpy as np
import pandas as pd
from flask import (Flask, flash, g, jsonify, redirect, render_template,
                   request, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

import prediction as pred

# =========================================================
# CONFIGURATION
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DATA_DIR") or os.path.join(BASE_DIR, "data")   # set DATA_DIR to a persistent disk when deploying
USER_DATA_DIR = os.path.join(DATA_DIR, "users")
DB_PATH = os.path.join(DATA_DIR, "app.db")
os.makedirs(USER_DATA_DIR, exist_ok=True)


def _load_secret_key():
    """Secret key from env, else a random key stored once in data/secret.key."""
    env = os.environ.get("SECRET_KEY")
    if env:
        return env
    path = os.path.join(DATA_DIR, "secret.key")
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(secrets.token_hex(32))
    with open(path) as f:
        return f.read().strip()


app = Flask(__name__)
app.secret_key = _load_secret_key()
app.config.update(
    MAX_CONTENT_LENGTH=15 * 1024 * 1024,
    SESSION_COOKIE_NAME="electricity_session",
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
)

# True  = every login starts with an empty dashboard (uploaded data is removed at login / logout)
# False = keep the uploaded data between logins.   Change with env var CLEAR_DATA_ON_LOGIN=0
CLEAR_DATA_ON_LOGIN = os.environ.get("CLEAR_DATA_ON_LOGIN", "1") == "1"

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,30}$")
SEASON_ORDER = ["Winter", "Summer", "Monsoon", "Post-Monsoon"]
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]

USAGE = "Electricity_Usage_kWh"
BILL = "Bill_Amount_INR"


# =========================================================
# DATABASE (users only)
# =========================================================
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH, timeout=30)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_exc=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.execute(
        """CREATE TABLE IF NOT EXISTS users (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               username TEXT NOT NULL UNIQUE,
               password_hash TEXT NOT NULL)"""
    )
    cols = [r[1] for r in con.execute("PRAGMA table_info(users)")]
    if "username" not in cols and "email" in cols:      # older version of this app
        con.execute("ALTER TABLE users RENAME COLUMN email TO username")
        if "name" in cols:
            con.execute("ALTER TABLE users DROP COLUMN name")
    con.commit()
    con.close()


init_db()


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Please log in first."}), 401
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


# =========================================================
# CSV READING / CLEANING
# =========================================================
ALIASES = {
    "Date": ["date", "datetime", "timestamp", "day"],
    "Equipment": ["equipment", "equipment_name", "appliance", "machine", "device"],
    USAGE: ["electricity_usage_kwh", "electricity_consumption_kwh", "consumption_kwh",
            "usage_kwh", "units", "kwh", "consumption", "usage", "energy_kwh"],
    BILL: ["bill_amount_inr", "electricity_bill_inr", "bill_inr", "bill_amount", "bill",
           "cost", "amount"],
    "Electricity_Rate_INR_per_kWh": ["electricity_rate_inr_per_kwh", "rate_inr_per_kwh", "rate"],
    "Peak_Usage_kWh": ["peak_usage_kwh", "peak_kwh", "peak"],
    "OffPeak_Usage_kWh": ["offpeak_usage_kwh", "off_peak_usage_kwh", "offpeak_kwh",
                          "off_peak_kwh", "offpeak", "off_peak"],
    "Temperature_C": ["temperature_c", "temperature", "temp"],
}
OPTIONAL_NUMERIC = ["Electricity_Rate_INR_per_kWh", "Peak_Usage_kWh", "OffPeak_Usage_kWh",
                    "Temperature_C", "Operating_Hours", "Production_Units", "Demand_Charge_INR"]


def _key(name):
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def month_to_season(month):
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Summer"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-Monsoon"          # Oct, Nov


def read_csv_robust(path):
    """Read CSVs saved by Excel / Google Sheets: BOM, ; or tab separator, Windows encodings."""
    last_error = None
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        for sep, decimal in ((",", "."), (";", ","), ("\t", "."), ("|", ".")):
            try:
                df = pd.read_csv(path, sep=sep, decimal=decimal, encoding=encoding,
                                 skip_blank_lines=True)
            except Exception as e:                     # wrong encoding / separator
                last_error = e
                continue
            df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
            df = df.dropna(axis=1, how="all")
            if df.shape[1] >= 2:
                return df
    raise ValueError("The file could not be read as a CSV (%s)" % (str(last_error)[:100] or "no columns found"))


# words that identify a column when the exact name is not in ALIASES
FUZZY = {
    "Date": ["date", "datetime", "timestamp", "month", "day", "period"],
    "Equipment": ["equip", "machine", "appliance", "device"],
    USAGE: ["kwh", "unit", "consum", "usage", "energy"],
    BILL: ["bill", "amount", "cost", "charge"],
}
NOT_USAGE = ("peak", "rate", "bill", "amount", "cost", "charge", "demand", "temp", "hour", "production")


def read_raw(path):
    """Read CSV and rename columns to the standard names (case / space / unit insensitive)."""
    df = read_csv_robust(path)
    df.columns = [str(c).strip() for c in df.columns]

    lookup = {}
    for std, names in ALIASES.items():
        for n in names:
            lookup.setdefault(n, std)
    rename, used = {}, set()
    for col in df.columns:                              # 1) exact names
        std = lookup.get(_key(col))
        if std and std not in used:
            rename[col] = std
            used.add(std)
    for std, words in FUZZY.items():                    # 2) names that merely contain a keyword
        if std in used:
            continue
        for col in df.columns:
            k = _key(col)
            if col in rename or any(w in k for w in words) is False:
                continue
            if std == USAGE and any(bad in k for bad in NOT_USAGE):
                continue
            if std == BILL and "rate" in k:
                continue
            rename[col] = std
            used.add(std)
            break
    return df.rename(columns=rename)


def to_num(series):
    """'1,234.5', 'Rs. 1,200', '₹ 900' -> numbers (bad values become NaN)."""
    if not pd.api.types.is_numeric_dtype(series):          # text column (pandas 2: object, pandas 3: str)
        series = (series.astype(str)
                  .str.replace(r"(?i)rs\.?|inr|[₹\s]", "", regex=True)
                  .str.replace(",", "", regex=False)
                  .replace({"": None, "nan": None, "None": None, "-": None}))
    return pd.to_numeric(series, errors="coerce")


def parse_dates(series):
    """ISO dates (2025-01-31) first; everything else is read day-first (31-01-2025, Indian style)."""
    text = series.astype(str).str.strip()
    out = pd.to_datetime(text, format="ISO8601", errors="coerce")
    rest = out.isna() & series.notna()
    if rest.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[rest] = pd.to_datetime(text[rest], errors="coerce", dayfirst=True)
    return out


def prepare(raw):
    """
    Clean the dataframe. Returns (clean_df, report).
    Invalid / missing rows are DROPPED (not turned into 0, which would lower averages).
    """
    total = len(raw)
    report = {
        "status": "Clean Dataset", "total_records": int(total), "clean_records": 0,
        "removed_records": 0, "duplicate_records": 0, "missing_values": int(raw.isna().sum().sum()),
        "invalid_dates": 0, "numeric_errors": 0, "empty_rows": int(raw.isna().all(axis=1).sum()),
        "bill_estimated": 0, "columns": [str(c) for c in raw.columns], "missing_columns": [],
    }

    missing = [c for c in ("Date", USAGE) if c not in raw.columns]
    if BILL not in raw.columns and "Electricity_Rate_INR_per_kWh" not in raw.columns:
        missing.append("Bill_Amount_INR (or Electricity_Rate_INR_per_kWh)")
    report["missing_columns"] = missing
    if missing:
        report["status"] = "Invalid Dataset"
        return pd.DataFrame(), report

    df = raw.copy().dropna(how="all")
    report["duplicate_records"] = int(df.duplicated().sum())
    df = df.drop_duplicates()

    dates = parse_dates(df["Date"])
    report["invalid_dates"] = int((df["Date"].notna() & dates.isna()).sum())
    df["Date"] = dates

    numeric_cols = [USAGE, BILL] + OPTIONAL_NUMERIC
    for c in numeric_cols:
        if c in df.columns:
            conv = to_num(df[c])
            report["numeric_errors"] += int((df[c].notna() & conv.isna()).sum())
            df[c] = conv

    df = df.dropna(subset=["Date", USAGE])
    df = df[df[USAGE] >= 0]

    # Bill: use given bill, else rate x usage, else average rate of known rows
    if BILL not in df.columns:
        df[BILL] = np.nan
    if "Electricity_Rate_INR_per_kWh" in df.columns:
        by_rate = df["Electricity_Rate_INR_per_kWh"] * df[USAGE]
        df[BILL] = df[BILL].fillna(by_rate)
    known = df[BILL].notna() & (df[USAGE] > 0)
    avg_rate = (df.loc[known, BILL].sum() / df.loc[known, USAGE].sum()) if known.any() else 0.0
    need = df[BILL].isna()
    report["bill_estimated"] = int(need.sum())
    df.loc[need, BILL] = df.loc[need, USAGE] * avg_rate

    if "Equipment" not in df.columns:
        df["Equipment"] = "Total"
    df["Equipment"] = df["Equipment"].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")

    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Season"] = df["Month"].apply(month_to_season)
    df = df.reset_index(drop=True)

    if df.empty:
        report["status"] = "Invalid Dataset"
        report["missing_columns"] = ["No valid rows (check Date and usage values)"]
        return df, report

    report["clean_records"] = int(len(df))
    report["removed_records"] = int(max(0, total - len(df)))
    problems = (report["duplicate_records"] + report["invalid_dates"]
                + report["numeric_errors"] + report["empty_rows"] + report["missing_values"])
    report["status"] = "Clean Dataset" if problems == 0 else "Cleaning Required"
    return df, report


def user_dir(uid):
    path = os.path.join(USER_DATA_DIR, str(uid))
    os.makedirs(path, exist_ok=True)
    return path


_CACHE = {}


def _remove(path):
    """Delete a file; never crash (Windows / OneDrive may lock files)."""
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def clear_user_data(uid):
    """Delete the uploaded CSV and its report for this user."""
    folder = user_dir(uid)
    for name in ("data.csv", "report.json", "upload.tmp"):
        path = os.path.join(folder, name)
        _remove(path)
    _CACHE.pop(uid, None)


def read_csv_file(uid=None):
    """Cleaned dataframe of the logged-in user (cached until the file changes)."""
    uid = uid or session.get("user_id")
    path = os.path.join(user_dir(uid), "data.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    mtime = os.path.getmtime(path)
    hit = _CACHE.get(uid)
    if hit and hit[0] == mtime:
        return hit[1].copy()
    try:
        df, _ = prepare(read_raw(path))
    except Exception:
        return pd.DataFrame()
    _CACHE[uid] = (mtime, df)
    return df.copy()


def apply_filters(df, equipment="All Equipment", season="All Seasons"):
    if df.empty:
        return df
    if equipment and equipment != "All Equipment":
        df = df[df["Equipment"] == equipment]
    if season and season != "All Seasons":
        df = df[df["Season"] == season]
    return df


def filters_from_request():
    return (request.args.get("equipment", "All Equipment"),
            request.args.get("season", "All Seasons"))


# =========================================================
# ANALYSIS HELPERS
# =========================================================
def num(x, nd=2):
    return None if x is None or pd.isna(x) else round(float(x), nd)


def monthly_table(df):
    """One row per calendar month with totals and a 'complete' flag (partial months excluded)."""
    m = df.groupby(df["Date"].dt.to_period("M")).agg(
        usage=(USAGE, "sum"), bill=(BILL, "sum"), days=("Date", "nunique"))
    m["dim"] = [p.days_in_month for p in m.index]
    if m["days"].median() <= 2:                 # file has one row per month
        m["complete"] = True
    else:
        m["complete"] = m["days"] >= 0.8 * m["dim"]
    if not m["complete"].any():                 # only a few days: extrapolate to a full month
        m["usage"] = m["usage"] * m["dim"] / m["days"]
        m["bill"] = m["bill"] * m["dim"] / m["days"]
        m["complete"] = True
    return m


def complete_months(df):
    m = monthly_table(df)
    return m[m["complete"]]


def monthly_series(df):
    """Gap-free monthly usage series for forecasting."""
    m = complete_months(df)
    if m.empty:
        return pd.Series(dtype=float), 0
    s = m["usage"].astype(float)
    full = pd.period_range(s.index.min(), s.index.max(), freq="M")
    gaps = len(full) - len(s)
    return s.reindex(full).interpolate(), gaps


def empty_summary():
    return {"total_consumption": 0, "total_bill": 0, "average_consumption": 0, "total_records": 0}


# =========================================================
# AUTH ROUTES
# =========================================================
@app.route("/", methods=["GET", "POST"])
@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        username = request.form.get("username", "").strip().lower()
        password = request.form.get("password", "")
        try:
            user = get_db().execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
        except sqlite3.Error as e:
            flash("Database problem: %s. Open /diagnose for details." % e, "error")
            return render_template("login.html")
        if user and check_password_hash(user["password_hash"], password):
            session.clear()
            session["user_id"], session["user_name"] = user["id"], user["username"]
            if CLEAR_DATA_ON_LOGIN:
                clear_user_data(user["id"])
            return redirect(url_for("dashboard"))
        flash("Wrong username or password.", "error")
    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
@app.route("/signup", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip().lower()
        password = request.form.get("password", "")
        if not USERNAME_RE.match(username):
            flash("Username must be 3-30 characters: letters, numbers, . _ -", "error")
        elif len(password) < 6:
            flash("Password must be at least 6 characters.", "error")
        else:
            db = get_db()
            try:
                cur = db.execute("INSERT INTO users (username, password_hash) VALUES (?,?)",
                                 (username, generate_password_hash(password)))
                db.commit()
            except sqlite3.IntegrityError:
                flash("This username is already taken.", "error")
                return render_template("register.html")
            except sqlite3.Error as e:
                flash("Database problem: %s. Open /diagnose for details." % e, "error")
                return render_template("register.html")
            session.clear()
            session["user_id"], session["user_name"] = cur.lastrowid, username
            return redirect(url_for("dashboard"))
    return render_template("register.html")


@app.errorhandler(404)
def not_found(_error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Not found"}), 404
    return redirect(url_for("dashboard" if "user_id" in session else "login"))


@app.route("/logout")
def logout():
    if CLEAR_DATA_ON_LOGIN and "user_id" in session:
        clear_user_data(session["user_id"])
    session.clear()
    return redirect(url_for("login"))


# =========================================================
# PAGES
# =========================================================
@app.route("/dashboard")
@login_required
def dashboard():
    df = read_csv_file()
    equipment_list, season_list = [], []
    if not df.empty:
        equipment_list = sorted(df["Equipment"].unique().tolist())
        present = set(df["Season"].unique())
        season_list = [s for s in SEASON_ORDER if s in present]
    name = session.get("user_name", "User")
    return render_template("dashboard.html", equipment=equipment_list, seasons=season_list,
                           equipment_list=equipment_list, season_list=season_list,
                           username=name, user_name=name,
                           user_email="")


@app.route("/clear-data", methods=["POST"])
@login_required
def clear_data():
    clear_user_data(session["user_id"])
    flash("Your uploaded data was removed.", "success")
    return redirect(url_for("upload"))


@app.route("/upload", methods=["GET"])
@login_required
def upload():
    return render_template("upload.html")


@app.route("/upload-csv", methods=["POST"])
@login_required
def upload_csv():
    f = request.files.get("file")
    if not f or not f.filename:
        flash("Please select a CSV file.", "error")
        return redirect(url_for("upload"))
    if not f.filename.lower().endswith(".csv"):
        flash("Only CSV files are allowed.", "error")
        return redirect(url_for("upload"))

    folder = user_dir(session["user_id"])
    tmp_path = os.path.join(folder, "upload.tmp")
    try:
        f.save(tmp_path)
        df, report = prepare(read_raw(tmp_path))
    except Exception as e:
        _remove(tmp_path)
        flash("CSV error: %s" % str(e)[:200], "error")
        return redirect(url_for("upload"))

    if report["status"] == "Invalid Dataset":
        _remove(tmp_path)
        flash("Invalid CSV: missing " + ", ".join(report["missing_columns"]) +
              ". Columns found in your file: " + ", ".join(report["columns"]), "error")
        return redirect(url_for("upload"))

    try:
        target = os.path.join(folder, "data.csv")           # new upload replaces old data
        shutil.copyfile(tmp_path, target)
        with open(os.path.join(folder, "report.json"), "w") as fh:
            json.dump(report, fh)
    except OSError as e:
        flash("Could not save the file (%s). If the project is inside OneDrive, move it to "
              "a normal folder such as C:\\projects." % e, "error")
        return redirect(url_for("upload"))
    finally:
        _remove(tmp_path)
    _CACHE.pop(session["user_id"], None)

    msg = "CSV uploaded: %d valid rows" % report["clean_records"]
    if report["removed_records"]:
        msg += " (%d bad rows removed)" % report["removed_records"]
    flash(msg + ".", "success")
    return redirect(url_for("dashboard"))


# =========================================================
# APIs  (all need login)
# =========================================================
@app.route("/api/summary")
@login_required
def api_summary():
    df = apply_filters(read_csv_file(), *filters_from_request())
    if df.empty:
        return jsonify(empty_summary())
    return jsonify({
        "total_consumption": num(df[USAGE].sum()),
        "total_bill": num(df[BILL].sum()),
        "average_consumption": num(df[USAGE].mean()),
        "total_records": int(len(df)),
    })


@app.route("/api/equipment-analysis")
@login_required
def equipment_analysis():
    df = apply_filters(read_csv_file(), *filters_from_request())
    if df.empty:
        return jsonify({"equipment_breakdown": [], "highest_equipment": None})
    g_ = df.groupby("Equipment").agg(c=(USAGE, "sum"), b=(BILL, "sum")).reset_index()
    total = float(g_["c"].sum())
    result = [{"equipment": str(r.Equipment), "consumption": num(r.c), "bill": num(r.b),
               "percentage": num(r.c / total * 100) if total > 0 else 0}
              for r in g_.itertuples()]
    result.sort(key=lambda x: x["consumption"], reverse=True)
    return jsonify({"equipment_breakdown": result, "highest_equipment": result[0]})


@app.route("/api/seasonal-analysis")
@login_required
def seasonal_analysis():
    # Season filter is NOT applied: all seasons are compared.
    equipment = request.args.get("equipment", "All Equipment")
    df = apply_filters(read_csv_file(), equipment, "All Seasons")
    if df.empty:
        return jsonify({"seasons": [], "highest_season": None, "highest_equipment": None})

    m = complete_months(df).copy()
    m["season"] = [month_to_season(p.month) for p in m.index]
    # AVERAGE per month, so a season with more months is not unfairly "bigger"
    grp = m.groupby("season").agg(usage=("usage", "mean"), bill=("bill", "mean"),
                                  total=("usage", "sum"), months=("usage", "count"))
    seasons = [{"season": s, "consumption": num(grp.loc[s, "usage"]), "bill": num(grp.loc[s, "bill"]),
                "total_consumption": num(grp.loc[s, "total"]), "months": int(grp.loc[s, "months"])}
               for s in SEASON_ORDER if s in grp.index]
    highest = max(seasons, key=lambda x: x["consumption"]) if seasons else None

    eq = df.groupby("Equipment")[USAGE].sum().sort_values(ascending=False)
    highest_eq = {"equipment": str(eq.index[0]), "consumption": num(eq.iloc[0])} if len(eq) else None
    return jsonify({"seasons": seasons, "highest_season": highest, "highest_equipment": highest_eq})


@app.route("/api/monthly-analysis")
@login_required
def monthly_analysis():
    df = apply_filters(read_csv_file(), *filters_from_request())
    if df.empty:
        return jsonify({"months": [], "timeline": [], "highest_month": None, "lowest_month": None})

    m = complete_months(df)
    # Average of each calendar month over the years (Jan 2024 and Jan 2025 -> one "January")
    moy = m.groupby(m.index.month).agg(usage=("usage", "mean"), bill=("bill", "mean"))
    months = [{"month": MONTH_NAMES[i - 1], "month_number": int(i),
               "consumption": num(r.usage), "bill": num(r.bill)} for i, r in moy.iterrows()]
    timeline = [{"month": str(p), "label": p.strftime("%b %Y"), "consumption": num(r.usage),
                 "bill": num(r.bill)} for p, r in m.iterrows()]
    return jsonify({
        "months": months, "timeline": timeline,
        "highest_month": max(months, key=lambda x: x["consumption"]) if months else None,
        "lowest_month": min(months, key=lambda x: x["consumption"]) if months else None,
    })


@app.route("/api/bill-analysis")
@login_required
def bill_analysis():
    df = apply_filters(read_csv_file(), *filters_from_request())
    if df.empty:
        return jsonify({"total_consumption": 0, "total_bill": 0, "average_bill": 0,
                        "highest_bill_month": "", "highest_bill": 0})
    m = complete_months(df)
    top = m["bill"].idxmax()
    return jsonify({
        "total_consumption": num(df[USAGE].sum()), "total_bill": num(df[BILL].sum()),
        "average_bill": num(m["bill"].mean()),                     # average MONTHLY bill
        "highest_bill_month": top.strftime("%B %Y"), "highest_bill": num(m.loc[top, "bill"]),
    })


@app.route("/api/time-analysis")
@login_required
def time_analysis():
    df = apply_filters(read_csv_file(), *filters_from_request())
    if df.empty or "Peak_Usage_kWh" not in df.columns or "OffPeak_Usage_kWh" not in df.columns:
        return jsonify({"available": False})
    peak, off = float(df["Peak_Usage_kWh"].sum()), float(df["OffPeak_Usage_kWh"].sum())
    total = peak + off
    if total <= 0:
        return jsonify({"available": False})
    return jsonify({"available": True, "peak_kwh": num(peak), "offpeak_kwh": num(off),
                    "peak_pct": num(peak / total * 100), "offpeak_pct": num(off / total * 100)})


def _forecast_for(df):
    """Forecast + bill for the (equipment-filtered) dataframe, or None."""
    s, gaps = monthly_series(df)
    if s.empty:
        return None
    temp = None
    if "Temperature_C" in df.columns and df["Temperature_C"].notna().any():
        tm = df.groupby(df["Date"].dt.to_period("M"))["Temperature_C"].mean()
        temp = tm.reindex(s.index)
    fc = pred.forecast_next(s, 3, temp)
    m = complete_months(df)
    recent = m.iloc[-3:]
    rate = float(recent["bill"].sum() / recent["usage"].sum()) if recent["usage"].sum() > 0 else 0.0
    for item in fc["forecast"]:
        item["bill"] = num(item["units"] * rate)
        item["bill_low"] = num(item["low"] * rate)
        item["bill_high"] = num(item["high"] * rate)
    fc["rate"] = num(rate, 3)
    fc["last_units"] = num(s.iloc[-1])
    fc["last_month"] = s.index[-1].strftime("%B %Y")
    fc["avg_units"] = num(s.mean())
    if gaps:
        fc["note"] = ((fc["note"] + " ") if fc["note"] else "") + \
            "%d missing month(s) were filled by interpolation." % gaps
    return fc


@app.route("/api/prediction")
@login_required
def prediction():
    equipment = request.args.get("equipment", "All Equipment")
    # Season filter is ignored here: removing months would break the monthly series.
    df = apply_filters(read_csv_file(), equipment, "All Seasons")
    fc = _forecast_for(df) if not df.empty else None
    if not fc:
        return jsonify({"predicted_consumption": 0, "predicted_bill": 0, "next_month": "N/A",
                        "average_monthly_consumption": 0, "change_percentage": 0, "forecast": []})
    nxt, last = fc["forecast"][0], fc["last_units"]
    change = (nxt["units"] - last) / last * 100 if last else 0
    return jsonify({
        "predicted_consumption": nxt["units"], "predicted_bill": nxt["bill"],
        "next_month": nxt["label"], "average_monthly_consumption": fc["avg_units"],
        "change_percentage": num(change), "last_month": fc["last_month"],
        "model": fc["model"], "mae": fc["mae"], "note": fc["note"],
        "forecast": fc["forecast"], "candidates": fc["candidates"],
        "temperature": fc["temperature"], "uses_temperature": fc["uses_temperature"],
    })


@app.route("/api/savings")
@login_required
def savings():
    df = apply_filters(read_csv_file(), *filters_from_request())
    if df.empty:
        return jsonify({"error": "No data available for selected equipment/season."}), 404
    try:
        reduction = max(0.0, min(100.0, float(request.args.get("reduction", "0"))))
    except ValueError:
        reduction = 0.0
    m = complete_months(df)
    cur_kwh, cur_bill = float(m["usage"].mean()), float(m["bill"].mean())      # per month
    saved_kwh, saved_money = cur_kwh * reduction / 100, cur_bill * reduction / 100
    equipment, season = filters_from_request()
    return jsonify({
        "equipment": equipment, "season": season, "reduction_percentage": num(reduction),
        "current_consumption": num(cur_kwh), "current_bill": num(cur_bill),
        "saved_kwh": num(saved_kwh), "saved_money": num(saved_money),
        "new_consumption": num(cur_kwh - saved_kwh), "new_bill": num(cur_bill - saved_money),
    })


@app.route("/api/recommendations")
@login_required
def recommendations():
    equipment, season = filters_from_request()
    df = apply_filters(read_csv_file(), equipment, season)
    if df.empty:
        return jsonify({"recommendations": []})

    m = complete_months(df)
    n_months = max(len(m), 1)
    per_month = lambda x: float(x) / n_months                        # noqa: E731
    total_kwh, total_bill = float(df[USAGE].sum()), float(df[BILL].sum())
    rate = total_bill / total_kwh if total_kwh > 0 else 0.0
    recs = []

    def add(kind, title, desc, action, reduction, kwh):
        recs.append({"type": kind, "title": title, "description": desc, "action": action,
                     "reduction": reduction, "saving_kwh": num(kwh), "saving_bill": num(kwh * rate)})

    # 1. Biggest equipment
    eq = df.groupby("Equipment")[USAGE].sum().sort_values(ascending=False)
    if len(eq) > 1:
        top, share = str(eq.index[0]), float(eq.iloc[0]) / total_kwh * 100
        add("Equipment", "Optimize %s" % top,
            "%s uses %.0f%% of your electricity - the highest of all equipment. Check idle running, "
            "operating hours, load and maintenance." % (top, share),
            "Reduce idle operation and schedule preventive maintenance.", 10,
            per_month(eq.iloc[0]) * 0.10)

    # 2. Cooling loads
    cool = df[df["Equipment"].str.contains(r"HVAC|Chiller|Cooling|Compressor|\bAC\b|Air ?Cond|Cooler", case=False, regex=True)]
    if not cool.empty and cool["Equipment"].nunique() < df["Equipment"].nunique():
        add("Cooling", "Optimize HVAC & cooling loads",
            "Cooling equipment is %.0f%% of your usage." % (cool[USAGE].sum() / total_kwh * 100),
            "Clean filters, keep the thermostat at 24-26 C and avoid over-cooling.", 8,
            per_month(cool[USAGE].sum()) * 0.08)

    # 3. Peak usage
    if "Peak_Usage_kWh" in df.columns and "OffPeak_Usage_kWh" in df.columns:
        peak, off = float(df["Peak_Usage_kWh"].sum()), float(df["OffPeak_Usage_kWh"].sum())
        if peak + off > 0 and peak / (peak + off) > 0.5:
            add("Peak Usage", "Shift loads to off-peak hours",
                "%.0f%% of your usage is in peak hours. Moving 10%% of peak load to off-peak "
                "reduces demand and (if your tariff has cheaper off-peak units) the bill." % (peak / (peak + off) * 100),
                "Schedule heavy loads and maintenance in off-peak hours.", 10, per_month(peak) * 0.10)

    # 4. Forecast warning
    fc = _forecast_for(apply_filters(read_csv_file(), equipment, "All Seasons"))
    if fc and fc["last_units"]:
        nxt = fc["forecast"][0]
        rise = (nxt["units"] / fc["last_units"] - 1) * 100
        if rise > 8:
            add("Forecast", "Usage expected to rise %.0f%% next month" % rise,
                "Predicted %s: %.0f kWh (about Rs %.0f), compared with %.0f kWh in %s."
                % (nxt["label"], nxt["units"], nxt["bill"], fc["last_units"], fc["last_month"]),
                "Plan maintenance early and reduce idle running before the peak month.", 0, 0)

    # 5. General idle
    add("General", "Reduce idle electricity consumption",
        "Equipment left ON without production wastes electricity.",
        "Switch off idle machines, pumps, motors and auxiliary equipment.", 5, per_month(total_kwh) * 0.05)

    return jsonify({"recommendations": recs})


@app.route("/api/anomalies")
@login_required
def anomalies():
    """
    Unusual days: daily total compared with other days of the SAME calendar month
    (robust z-score = (x - median) / (1.4826 * MAD)), so summer is not compared with winter.
    """
    df = apply_filters(read_csv_file(), *filters_from_request())
    if df.empty:
        return jsonify({"available": False, "message": "No data."})
    daily = df.groupby(df["Date"].dt.normalize())[USAGE].sum()
    if len(daily) < 30 or monthly_table(df)["days"].median() <= 2:
        return jsonify({"available": False,
                        "message": "Anomaly detection needs daily data (at least 30 days)."})

    many_equipment = df["Equipment"].nunique() > 1
    found = []
    month_of = daily.index.month
    for m in sorted(set(month_of)):
        x = daily[month_of == m]
        if len(x) < 8:
            continue
        med = float(x.median())
        scale = float((x - med).abs().median()) * 1.4826 or float(x.std())
        if not scale:
            continue
        for day, value in x.items():
            z = (float(value) - med) / scale
            if abs(z) >= 3.5:
                item = {"date": day.strftime("%d %b %Y"), "sort": abs(z), "usage": num(value),
                        "expected": num(med), "deviation_pct": num((value - med) / med * 100) if med else None,
                        "type": "High usage" if z > 0 else "Low usage",
                        "level": "High" if abs(z) >= 5 else "Medium", "top_equipment": None}
                if many_equipment:
                    day_df = df[df["Date"].dt.normalize() == day]
                    item["top_equipment"] = str(day_df.groupby("Equipment")[USAGE].sum().idxmax())
                found.append(item)
    found.sort(key=lambda r: -r["sort"])
    for r in found:
        r.pop("sort")
    return jsonify({"available": True, "days_checked": int(len(daily)),
                    "count": len(found), "anomalies": found[:15]})


@app.route("/report.pdf")
@login_required
def report_pdf():
    """One-click PDF report of the current dashboard (respects the equipment / season filters)."""
    from datetime import date as _date
    from io import BytesIO
    from xml.sax.saxutils import escape

    from flask import send_file
    from reportlab.graphics.charts.linecharts import HorizontalLineChart
    from reportlab.graphics.shapes import Drawing
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    if read_csv_file().empty:
        flash("Please upload a CSV first.", "error")
        return redirect(url_for("upload"))

    equipment, season = filters_from_request()
    summary = api_summary().get_json()
    equip = equipment_analysis().get_json()
    seasonal = seasonal_analysis().get_json()
    monthly = monthly_analysis().get_json()
    bill = bill_analysis().get_json()
    timeinfo = time_analysis().get_json()
    forecast = prediction().get_json()
    recos = recommendations().get_json()["recommendations"]
    anom = anomalies().get_json()

    rs = lambda v: "Rs {:,.0f}".format(v or 0)                      # noqa: E731
    kw = lambda v: "{:,.1f} kWh".format(v or 0)                     # noqa: E731
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Title"], fontSize=20, textColor=colors.HexColor("#12345b"))
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=13, spaceBefore=14, spaceAfter=6,
                        textColor=colors.HexColor("#1e3a8a"))
    body = ParagraphStyle("b", parent=styles["BodyText"], fontSize=9, leading=12)
    small = ParagraphStyle("s", parent=body, fontSize=8, textColor=colors.HexColor("#64748b"))

    def table(rows, widths=None):
        t = Table(rows, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        return t

    story = [Paragraph("Electricity Analysis Report", h1),
             Paragraph("User: %s &nbsp;|&nbsp; Date: %s &nbsp;|&nbsp; Equipment: %s &nbsp;|&nbsp; Season: %s"
                       % (escape(session.get("user_name", "")), _date.today().strftime("%d %b %Y"),
                          escape(equipment), escape(season)), small),
             Spacer(1, 8)]

    story.append(Paragraph("Summary", h2))
    story.append(table([
        ["Total consumption", "Total bill", "Average monthly bill", "Records"],
        [kw(summary.get("total_consumption")), rs(summary.get("total_bill")),
         rs(bill.get("average_bill")), "{:,}".format(summary.get("total_records", 0))],
    ]))

    fc = forecast.get("forecast") or []
    if fc:
        story.append(Paragraph("Forecast - next 3 months", h2))
        story.append(table([["Month", "Predicted units", "Likely range", "Predicted bill"]] + [
            [f["label"], kw(f["units"]), "%s - %s" % (kw(f["low"]), kw(f["high"])), rs(f["bill"])] for f in fc]))
        info = "Model: %s." % escape(forecast.get("model") or "")
        if forecast.get("mae") is not None:
            info += " Average test error (MAE): %s." % kw(forecast["mae"])
        temp = forecast.get("temperature")
        if temp:
            info += " Temperature effect: about %+.1f kWh per +1 C (correlation %.2f)." % (
                temp["kwh_per_degree"], temp["correlation"])
        story += [Spacer(1, 4), Paragraph(info, small)]

        tl = (monthly.get("timeline") or [])[-24:]
        if tl:
            labels = [t["label"] for t in tl] + [f["label"] for f in fc]
            actual = [t["consumption"] for t in tl] + [None] * len(fc)
            predicted = [None] * (len(tl) - 1) + [tl[-1]["consumption"]] + [f["units"] for f in fc]
            drawing = Drawing(480, 190)
            chart = HorizontalLineChart()
            chart.x, chart.y, chart.width, chart.height = 45, 40, 420, 130
            chart.data = [actual, predicted]
            chart.categoryAxis.categoryNames = labels
            chart.categoryAxis.labels.angle = 45
            chart.categoryAxis.labels.boxAnchor = "ne"
            chart.categoryAxis.labels.fontSize = 6
            chart.valueAxis.labels.fontSize = 7
            chart.valueAxis.valueMin = 0
            chart.lines[0].strokeColor = colors.HexColor("#1e66f5")
            chart.lines[1].strokeColor = colors.HexColor("#f79009")
            chart.lines[1].strokeDashArray = [4, 3]
            chart.lines[0].strokeWidth = chart.lines[1].strokeWidth = 1.8
            drawing.add(chart)
            story += [Spacer(1, 6), drawing,
                      Paragraph("Blue = actual monthly usage, orange dashed = forecast.", small)]

    cands = forecast.get("candidates") or []
    if cands:
        story.append(Paragraph("Model comparison", h2))
        story.append(table([["Model", "MAE", "RMSE", "MAPE %", "Used"]] + [
            [c["name"], c["mae"], c["rmse"], c["mape"] if c["mape"] is not None else "-",
             "Yes" if c["selected"] else ""] for c in cands]))

    eq = equip.get("equipment_breakdown") or []
    if eq:
        story.append(Paragraph("Equipment-wise usage", h2))
        story.append(table([["Equipment", "Consumption", "Bill", "Share %"]] + [
            [e["equipment"], kw(e["consumption"]), rs(e["bill"]), "%.1f" % e["percentage"]] for e in eq]))

    seasons = seasonal.get("seasons") or []
    if seasons:
        story.append(Paragraph("Seasonal analysis (average per month)", h2))
        story.append(table([["Season", "Avg usage / month", "Avg bill / month", "Months of data"]] + [
            [x["season"], kw(x["consumption"]), rs(x["bill"]), x["months"]] for x in seasons]))

    if timeinfo.get("available"):
        story.append(Paragraph("Time-wise usage", h2))
        story.append(table([["Peak", "Off-peak", "Peak share", "Off-peak share"],
                            [kw(timeinfo["peak_kwh"]), kw(timeinfo["offpeak_kwh"]),
                             "%.1f%%" % timeinfo["peak_pct"], "%.1f%%" % timeinfo["offpeak_pct"]]]))

    if anom.get("available"):
        story.append(Paragraph("Unusual days (anomalies)", h2))
        if anom["anomalies"]:
            story.append(table([["Date", "Usage", "Expected", "Change %", "Type", "Level"]] + [
                [a["date"], kw(a["usage"]), kw(a["expected"]),
                 "%+.0f" % (a["deviation_pct"] or 0), a["type"], a["level"]] for a in anom["anomalies"]]))
        else:
            story.append(Paragraph("No unusual days found.", body))

    if recos:
        story.append(Paragraph("Recommendations", h2))
        for r in recos:
            line = "<b>%s</b> - %s" % (escape(r["title"]), escape(r["description"]))
            if r.get("saving_kwh"):
                line += " <i>(about %s and %s per month)</i>" % (kw(r["saving_kwh"]), rs(r["saving_bill"]))
            story += [Paragraph(line, body), Spacer(1, 3)]

    def footer(canvas, doc):
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(15 * mm, 10 * mm, "Electricity Analytics - generated report")
        canvas.drawRightString(195 * mm, 10 * mm, "Page %d" % doc.page)

    buf = BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
                      topMargin=15 * mm, bottomMargin=18 * mm,
                      title="Electricity Analysis Report").build(story, onFirstPage=footer, onLaterPages=footer)
    buf.seek(0)
    return send_file(buf, mimetype="application/pdf", as_attachment=True,
                     download_name="electricity_report_%s.pdf" % _date.today().isoformat())


@app.route("/api/data-cleaning")
@login_required
def data_cleaning():
    path = os.path.join(user_dir(session["user_id"]), "report.json")
    if not os.path.exists(path):
        return jsonify({"status": "No Dataset", "total_records": 0, "clean_records": 0,
                        "duplicate_records": 0, "missing_values": 0, "invalid_dates": 0,
                        "numeric_errors": 0, "empty_rows": 0, "removed_records": 0,
                        "columns": [], "missing_columns": []})
    with open(path) as fh:
        return jsonify(json.load(fh))


@app.route("/api/csv-info")
@login_required
def csv_info():
    df = read_csv_file()
    if df.empty:
        return jsonify({"records": 0, "columns": []})
    return jsonify({"records": int(len(df)), "columns": [str(c) for c in df.columns]})


APP_VERSION = "2.2"


@app.errorhandler(413)
def too_large(_error):
    flash("File is too large (limit 15 MB).", "error")
    return redirect(url_for("upload") if "user_id" in session else url_for("login"))


@app.errorhandler(500)
def server_error(error):
    traceback.print_exc()                                   # full details in the terminal
    original = getattr(error, "original_exception", error)
    if request.path.startswith("/api/"):
        return jsonify({"error": "%s: %s" % (type(original).__name__, original)}), 500
    return ("<h2>Something went wrong</h2><p><b>%s</b>: %s</p>"
            "<p>The full error is in the terminal where you ran <code>python app.py</code>. "
            "Also open <a href='/diagnose'>/diagnose</a>.</p><p><a href='/'>Back</a></p>"
            % (type(original).__name__, str(original).replace("<", "&lt;"))), 500


@app.route("/diagnose")
def diagnose():
    """Self-check page: open http://127.0.0.1:5000/diagnose and send me the output if something fails."""
    import flask
    info = {"app_version": APP_VERSION, "python": sys.version.split()[0], "flask": flask.__version__,
            "pandas": pd.__version__, "numpy": np.__version__, "project_folder": BASE_DIR,
            "data_folder": DATA_DIR, "inside_onedrive": "onedrive" in BASE_DIR.lower()}
    try:
        test = os.path.join(DATA_DIR, "write_test.tmp")
        with open(test, "w") as fh:
            fh.write("ok")
        os.remove(test)
        info["data_folder_writable"] = True
    except Exception as e:
        info["data_folder_writable"] = "NO: %s" % e
    try:
        con = sqlite3.connect(DB_PATH, timeout=5)
        info["users_in_database"] = con.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        con.close()
        info["database"] = "ok"
    except Exception as e:
        info["database"] = "ERROR: %s" % e
    try:
        import reportlab
        info["reportlab"] = reportlab.Version
    except Exception as e:
        info["reportlab"] = "NOT INSTALLED (PDF report will not work): %s" % e
    info["templates_found"] = sorted(os.listdir(os.path.join(BASE_DIR, "templates"))) \
        if os.path.isdir(os.path.join(BASE_DIR, "templates")) else "templates folder MISSING"
    info["logged_in"] = "user_id" in session
    return jsonify(info)


@app.route("/version")
def version():
    """Open http://127.0.0.1:5000/version to check that the NEW app.py is running."""
    return jsonify({"app": "Electricity Analytics", "version": APP_VERSION,
                    "routes": sorted(r.rule for r in app.url_map.iter_rules() if r.endpoint != "static")})


if __name__ == "__main__":
    PORT = int(os.environ.get("PORT", "5001"))     # 5001 (not 5000) so it can not clash with an old server
    print("=" * 66)
    print(" Electricity Analytics v%s" % APP_VERSION)
    print(" Running from folder : %s" % BASE_DIR)
    print(" Open in browser     : http://127.0.0.1:%d" % PORT)
    print(" Check version page  : http://127.0.0.1:%d/version" % PORT)
    print("=" * 66)
    app.run(host="127.0.0.1", port=PORT, debug=os.environ.get("FLASK_DEBUG") == "1")
