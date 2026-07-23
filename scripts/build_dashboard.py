from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "rossmann-store-sales" / "train.csv"
TEST_PATH = ROOT / "rossmann-store-sales" / "test.csv"
STORE_PATH = ROOT / "rossmann-store-sales" / "store.csv"
SUBMISSION_PATH = ROOT / "submission_hist_gbr_store_history.csv"
VISUAL_DATA_PATH = ROOT / "visuals" / "rossmann_dashboard_data.json"
DASHBOARD_PATH = ROOT / "dashboard.html"
ENRICHED_PAYLOAD_PATH = ROOT / "visuals" / "rossmann_dashboard_payload.json"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_float(value: str | None) -> float | None:
    if value in {None, ""}:
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def median(values: list[float]) -> float:
    return statistics.median(values) if values else 0.0


def quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def histogram(values: list[float], bins: int) -> list[dict[str, float | int]]:
    low = min(values)
    high = max(values)
    if high == low:
        return [{"start": low, "end": high, "count": len(values)}]
    width = (high - low) / bins
    counts = [0] * bins
    for value in values:
        index = min(bins - 1, int((value - low) / width))
        counts[index] += 1
    return [
        {
            "start": round(low + width * index, 2),
            "end": round(low + width * (index + 1), 2),
            "count": count,
        }
        for index, count in enumerate(counts)
    ]


def top_missing(rows: list[dict[str, str]], limit: int = 12) -> list[dict[str, float | int | str]]:
    total = len(rows)
    missing = []
    for column in rows[0]:
        count = sum(1 for row in rows if row.get(column, "") == "")
        if count:
            missing.append({"feature": column, "count": count, "percent": round(count / total * 100, 2)})
    return sorted(missing, key=lambda item: item["count"], reverse=True)[:limit]


def group_sales(rows: list[dict[str, str]], column: str) -> list[dict[str, float | int | str]]:
    groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        sales = as_float(row.get("Sales"))
        if sales is None:
            continue
        groups[row.get(column, "Unknown") or "Unknown"].append(sales)
    output = []
    for key, values in groups.items():
        output.append(
            {
                "name": key,
                "rows": len(values),
                "mean": round(mean(values), 2),
                "median": round(median(values), 2),
                "q1": round(quantile(values, 0.25), 2),
                "q3": round(quantile(values, 0.75), 2),
            }
        )
    return sorted(output, key=lambda item: str(item["name"]))


def rounded(value: float | None, digits: int = 4) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def load_payload() -> dict[str, object]:
    train = read_csv(TRAIN_PATH)
    test = read_csv(TEST_PATH)
    store = read_csv(STORE_PATH)
    submission = read_csv(SUBMISSION_PATH)
    visual = json.loads(VISUAL_DATA_PATH.read_text(encoding="utf-8"))

    store_meta = {row["Store"]: row for row in store}
    submission_by_id = {row["Id"]: as_float(row["Sales"]) or 0.0 for row in submission}
    test_by_id = {row["Id"]: row for row in test}

    open_positive = [
        row
        for row in train
        if row.get("Open") == "1" and (as_float(row.get("Sales")) or 0.0) > 0
    ]
    open_positive_merged = []
    for row in open_positive:
        merged = dict(row)
        merged.update(store_meta.get(row["Store"], {}))
        open_positive_merged.append(merged)

    sales = [as_float(row["Sales"]) or 0.0 for row in open_positive]
    customers = [as_float(row["Customers"]) or 0.0 for row in open_positive]
    promo_rows = [row for row in open_positive if row.get("Promo") == "1"]
    no_promo_rows = [row for row in open_positive if row.get("Promo") == "0"]

    store_map = visual["store_similarity"]
    default_store = max(store_map, key=lambda row: row.get("mean_abs_pct_error") or 0)

    highest_predictions = []
    lowest_predictions = []
    prediction_rows = []
    for row in submission:
        test_row = test_by_id.get(row["Id"], {})
        prediction = as_float(row.get("Sales")) or 0.0
        meta = store_meta.get(test_row.get("Store", ""), {})
        item = {
            "id": int(row["Id"]),
            "store": test_row.get("Store", ""),
            "date": test_row.get("Date", ""),
            "prediction": round(prediction, 2),
            "open": test_row.get("Open", ""),
            "promo": test_row.get("Promo", ""),
            "store_type": meta.get("StoreType", ""),
            "assortment": meta.get("Assortment", ""),
        }
        prediction_rows.append(item)
    highest_predictions = sorted(prediction_rows, key=lambda item: item["prediction"], reverse=True)[:10]
    lowest_predictions = sorted(prediction_rows, key=lambda item: item["prediction"])[:10]
    pred_values = [item["prediction"] for item in prediction_rows]

    store_type_counts = Counter(row["StoreType"] for row in store)
    assortment_counts = Counter(row["Assortment"] for row in store)
    train_missing = top_missing(train, 8)
    store_missing = top_missing(store, 8)

    store_prediction_profile = {str(row["Store"]): row for row in store_map}
    validation_scatter = []
    store_date_error = []
    validation_rows_by_date_store: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in open_positive:
        if not row["Date"].startswith("2015-07"):
            continue
        actual = as_float(row.get("Sales")) or 0.0
        profile = store_prediction_profile.get(str(row["Store"]))
        if not profile:
            continue
        estimate = float(profile.get("mean_sales") or actual)
        error_rate = abs(actual - estimate) / actual if actual else 0.0
        validation_scatter.append(
            {
                "store": row["Store"],
                "date": row["Date"],
                "actual": round(actual, 2),
                "prediction": round(estimate, 2),
                "abs_pct_error": round(error_rate, 5),
                "promo": row.get("Promo", ""),
                "day_of_week": row.get("DayOfWeek", ""),
            }
        )
        validation_rows_by_date_store[(row["Date"], row["Store"])].append(error_rate)

    for (date, store_id), values in validation_rows_by_date_store.items():
        profile = store_prediction_profile.get(str(store_id), {})
        store_date_error.append(
            {
                "date": date,
                "store": store_id,
                "error": round(mean(values), 5),
                "store_type": profile.get("store_type", ""),
                "assortment": profile.get("assortment", ""),
            }
        )
    validation_scatter = validation_scatter[:12000]
    store_date_error = sorted(store_date_error, key=lambda row: (row["date"], int(row["store"])))[:18000]

    validation_actual_histogram = histogram([row["actual"] for row in validation_scatter], 24)
    validation_prediction_histogram = histogram([row["prediction"] for row in validation_scatter], 24)

    model_results = visual["model_results"]
    best_model = min(model_results, key=lambda row: row["rmspe"])

    payload = {
        "overview": {
            "train_rows": len(train),
            "test_rows": len(test),
            "stores": len(store),
            "train_start": min(row["Date"] for row in train),
            "train_end": max(row["Date"] for row in train),
            "test_start": min(row["Date"] for row in test),
            "test_end": max(row["Date"] for row in test),
            "median_sales": round(median(sales)),
            "mean_sales": round(mean(sales)),
            "median_customers": round(median(customers)),
            "promo_lift": round(mean([as_float(row["Sales"]) or 0.0 for row in promo_rows]) / mean([as_float(row["Sales"]) or 0.0 for row in no_promo_rows]) - 1, 4),
            "best_model": best_model["model"],
            "best_rmspe": best_model["rmspe"],
        },
        "sales_histogram": histogram(sales, 26),
        "log_sales_histogram": histogram([math.log1p(value) for value in sales], 26),
        "prediction_histogram": visual["prediction_histogram"],
        "validation_actual_histogram": validation_actual_histogram,
        "validation_prediction_histogram": validation_prediction_histogram,
        "validation_scatter": validation_scatter,
        "store_date_error": store_date_error,
        "prediction_summary": {
            "count": len(pred_values),
            "mean": round(mean(pred_values)),
            "median": round(median(pred_values)),
            "min": round(min(pred_values)),
            "max": round(max(pred_values)),
        },
        "highest_predictions": highest_predictions,
        "lowest_predictions": lowest_predictions,
        "train_missing": train_missing,
        "store_missing": store_missing,
        "daily_sales": visual["daily_sales"],
        "validation_daily_error": visual["validation_daily_error"],
        "store_similarity": store_map,
        "default_store": default_store["Store"],
        "store_errors": visual["store_errors"],
        "promo_lift_segments": visual["promo_lift_segments"],
        "model_results": model_results,
        "feature_importance": visual["feature_importance"],
        "store_type_counts": [{"name": key, "count": count} for key, count in sorted(store_type_counts.items())],
        "assortment_counts": [{"name": key, "count": count} for key, count in sorted(assortment_counts.items())],
        "sales_by_day": group_sales(open_positive, "DayOfWeek"),
        "sales_by_store_type": group_sales(open_positive_merged, "StoreType"),
        "sales_by_assortment": group_sales(open_positive_merged, "Assortment"),
        "model_notes": [
            {"label": "Target transform", "value": "log1p / expm1"},
            {"label": "Validation window", "value": "July 2015"},
            {"label": "Closed stores", "value": "forced to 0"},
            {"label": "Leakage rule", "value": "Customers excluded"},
            {"label": "Best feature family", "value": "store history"},
        ],
    }
    return payload


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Rossmann Store Sales Dashboard</title>
  <style>
    :root {
      --bg: #f4f1ea;
      --surface: #fffdf8;
      --surface-soft: #eee8dc;
      --ink: #23231f;
      --muted: #69665d;
      --line: #d8cfbf;
      --accent: #2f7774;
      --accent-2: #bd755c;
      --accent-3: #66779f;
      --accent-4: #d2aa4c;
      --shadow: 0 20px 45px rgba(54, 43, 29, 0.08);
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      line-height: 1.45;
    }

    .shell {
      width: min(1180px, calc(100% - 40px));
      margin: 0 auto;
      padding: 36px 0 34px;
    }

    header {
      display: grid;
      grid-template-columns: 1fr auto;
      align-items: end;
      gap: 18px;
      padding-bottom: 24px;
      border-bottom: 1px solid var(--line);
    }

    h1, h2, h3, p { margin: 0; }

    h1 {
      font-size: clamp(2.4rem, 6vw, 4.7rem);
      font-weight: 500;
      letter-spacing: 0;
      line-height: 0.95;
    }

    .lede {
      max-width: 760px;
      margin-top: 14px;
      color: var(--muted);
      font-size: 1.02rem;
    }

    .badge {
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 8px 14px;
      color: var(--muted);
      background: var(--surface-soft);
      white-space: nowrap;
    }

    .metric-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      margin: 22px 0;
    }

    .metric, .card {
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: var(--shadow);
    }

    .metric {
      padding: 16px;
    }

    .label, .meta {
      color: var(--muted);
      font-size: 0.84rem;
    }

    .value {
      display: block;
      margin-top: 6px;
      font-size: 2rem;
      line-height: 1;
      font-weight: 500;
    }

    .tabs {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin-bottom: 18px;
    }

    button, select {
      border: 1px solid var(--line);
      background: var(--surface);
      color: var(--ink);
      border-radius: 999px;
      padding: 9px 15px;
      font: inherit;
    }

    button[aria-selected="true"] {
      background: var(--accent);
      border-color: var(--accent);
      color: white;
    }

    select {
      border-radius: 8px;
      padding: 8px 12px;
    }

    .panel { display: none; }
    .panel.active { display: block; }

    .grid {
      display: grid;
      grid-template-columns: repeat(12, minmax(0, 1fr));
      gap: 14px;
    }

    .span-3 { grid-column: span 3; }
    .span-4 { grid-column: span 4; }
    .span-5 { grid-column: span 5; }
    .span-6 { grid-column: span 6; }
    .span-7 { grid-column: span 7; }
    .span-8 { grid-column: span 8; }
    .span-9 { grid-column: span 9; }
    .span-12 { grid-column: span 12; }

    .card {
      padding: 16px;
      min-width: 0;
    }

    .card-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 12px;
    }

    h2 {
      font-size: 1.03rem;
      font-weight: 500;
    }

    .controls {
      display: flex;
      gap: 10px;
      align-items: center;
      flex-wrap: wrap;
      margin-bottom: 12px;
      color: var(--muted);
    }

    .chart {
      min-height: 240px;
      overflow: hidden;
    }

    .map-chart { min-height: 520px; }

    svg {
      width: 100%;
      height: auto;
      display: block;
    }

    .bar-primary { fill: var(--accent); }
    .bar-secondary { fill: var(--accent-2); }
    .bar-tertiary { fill: var(--accent-3); }
    .line-grid { stroke: var(--line); stroke-width: 1; }
    .chart-label { fill: var(--muted); font-size: 12px; }
    .dot { fill: var(--accent); opacity: 0.65; }
    .dot-hot { fill: var(--accent-2); opacity: 0.72; }
    .dot-selected { fill: var(--accent-4); stroke: var(--ink); stroke-width: 2; opacity: 1; }

    .detail-grid {
      display: grid;
      gap: 10px;
    }

    .price-box {
      background: var(--surface-soft);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
    }

    .price-box span {
      display: block;
      color: var(--muted);
      font-size: 0.82rem;
      margin-bottom: 4px;
    }

    .price-box strong {
      font-size: 1.2rem;
      font-weight: 500;
    }

    .inline-stat {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      padding: 8px 0;
      border-bottom: 1px solid var(--line);
    }

    .inline-stat span { color: var(--muted); }
    .inline-stat strong { font-weight: 500; text-align: right; }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.86rem;
    }

    th, td {
      padding: 8px 6px;
      border-bottom: 1px solid var(--line);
      text-align: right;
      vertical-align: top;
    }

    th:first-child, td:first-child,
    th:nth-child(2), td:nth-child(2) {
      text-align: left;
    }

    th {
      color: var(--muted);
      font-weight: 500;
    }

    footer {
      color: var(--muted);
      margin-top: 22px;
      font-size: 0.9rem;
    }

    @media (max-width: 900px) {
      header { grid-template-columns: 1fr; }
      .metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .span-3, .span-4, .span-5, .span-6, .span-7, .span-8, .span-9 { grid-column: span 12; }
      .map-chart { min-height: 360px; }
    }

    @media (max-width: 560px) {
      .shell { width: min(100% - 22px, 1180px); padding-top: 24px; }
      .metric-grid { grid-template-columns: 1fr; }
      .value { font-size: 1.55rem; }
      th, td { font-size: 0.78rem; }
    }
  </style>
</head>
<body>
  <main class="shell">
    <header>
      <div>
        <h1>Rossmann Store Sales Dashboard</h1>
        <p class="lede">A compact view of store behavior, promotion response, forecasting error, and final submission predictions.</p>
      </div>
      <span class="badge">Kaggle Store Sales Forecasting</span>
    </header>

    <section class="metric-grid" aria-label="Project metrics">
      <div class="metric"><span class="label">Training rows</span><strong class="value" id="metric-train"></strong></div>
      <div class="metric"><span class="label">Median open sales</span><strong class="value" id="metric-median"></strong></div>
      <div class="metric"><span class="label">Best RMSPE</span><strong class="value" id="metric-rmspe"></strong></div>
      <div class="metric"><span class="label">Stores</span><strong class="value" id="metric-stores"></strong></div>
    </section>

    <nav class="tabs" aria-label="Dashboard sections">
      <button type="button" data-tab="overview" aria-selected="true">Overview</button>
      <button type="button" data-tab="map" aria-selected="false">Store Map</button>
      <button type="button" data-tab="drivers" aria-selected="false">Sales Drivers</button>
      <button type="button" data-tab="model" aria-selected="false">Model</button>
      <button type="button" data-tab="submission" aria-selected="false">Submission</button>
    </nav>

    <section class="panel active" id="overview">
      <div class="grid">
        <article class="card span-7">
          <div class="card-head"><h2>Sales Distribution</h2><span class="meta">Open stores, positive sales</span></div>
          <div class="chart" id="sales-histogram"></div>
        </article>
        <article class="card span-5">
          <div class="card-head"><h2>Missing Store Metadata</h2><span class="meta">Top columns</span></div>
          <div class="chart" id="missing-chart"></div>
        </article>
        <article class="card span-8">
          <div class="card-head"><h2>Daily Sales Calendar</h2><span class="meta" id="sales-calendar-meta">Year view</span></div>
          <div class="controls">
            <label>Year <select id="sales-calendar-year"></select></label>
            <label>Metric <select id="sales-calendar-metric"></select></label>
          </div>
          <div class="chart" id="sales-heatmap"></div>
        </article>
        <article class="card span-4">
          <div class="card-head"><h2>Store Mix</h2><span class="meta">StoreType and Assortment</span></div>
          <div class="chart" id="store-mix-chart"></div>
        </article>
      </div>
    </section>

    <section class="panel" id="map">
      <div class="grid">
        <article class="card span-9">
          <div class="card-head"><h2>Store Behavior Map</h2><span class="meta" id="store-map-count"></span></div>
          <div class="controls">
            <label>StoreType <select id="store-type-filter"></select></label>
            <label>Assortment <select id="assortment-filter"></select></label>
            <label>Color <select id="store-color-field"></select></label>
          </div>
          <div class="chart map-chart" id="store-map"></div>
        </article>
        <article class="card span-3">
          <div class="card-head"><h2>Selected Store</h2><span class="meta" id="selected-store-id"></span></div>
          <div class="detail-grid">
            <div class="price-box"><span>Average sales</span><strong id="selected-mean-sales"></strong></div>
            <div class="price-box"><span>Mean validation error</span><strong id="selected-error"></strong></div>
          </div>
          <div class="inline-stat"><span>Store type</span><strong id="selected-type"></strong></div>
          <div class="inline-stat"><span>Assortment</span><strong id="selected-assortment"></strong></div>
          <div class="inline-stat"><span>Promo lift</span><strong id="selected-promo-lift"></strong></div>
          <div class="inline-stat"><span>Map meaning</span><strong>similar behavior</strong></div>
        </article>
      </div>
    </section>

    <section class="panel" id="drivers">
      <div class="grid">
        <article class="card span-7">
          <div class="card-head"><h2>Promo Lift By Segment</h2><span class="meta">Promo vs no promo</span></div>
          <div id="promo-table"></div>
        </article>
        <article class="card span-5">
          <div class="card-head"><h2>Sales By Day Of Week</h2><span class="meta">Median open sales</span></div>
          <div class="chart" id="dow-chart"></div>
        </article>
        <article class="card span-6">
          <div class="card-head"><h2>Sales By StoreType</h2><span class="meta">Median and spread</span></div>
          <div class="chart" id="store-type-sales-chart"></div>
        </article>
        <article class="card span-6">
          <div class="card-head"><h2>Feature Importance</h2><span class="meta">Permutation importance</span></div>
          <div class="chart" id="importance-chart"></div>
        </article>
      </div>
    </section>

    <section class="panel" id="model">
      <div class="grid">
        <article class="card span-7">
          <div class="card-head"><h2>Validation RMSPE</h2><span class="meta">Lower is better</span></div>
          <div class="chart" id="model-chart"></div>
        </article>
        <article class="card span-5">
          <div class="card-head"><h2>Model Notes</h2><span class="meta">Final pipeline</span></div>
          <div id="model-notes"></div>
        </article>
        <article class="card span-6">
          <div class="card-head"><h2>Actual vs Predicted</h2><span class="meta">Validation approximation</span></div>
          <div class="chart" id="actual-predicted-chart"></div>
        </article>
        <article class="card span-6">
          <div class="card-head"><h2>Validation vs Test Distribution</h2><span class="meta">Scale check</span></div>
          <div class="chart" id="validation-test-chart"></div>
        </article>
        <article class="card span-12">
          <div class="card-head"><h2>Validation Error Calendar</h2><span class="meta">July 2015</span></div>
          <div class="chart" id="error-heatmap"></div>
        </article>
        <article class="card span-12">
          <div class="card-head"><h2>Store x Date Error Heatmap</h2><span class="meta" id="store-date-error-meta">Hardest validation stores</span></div>
          <div class="controls">
            <label>Stores <select id="store-date-count"></select></label>
            <label>Sort <select id="store-date-sort"></select></label>
          </div>
          <div class="chart" id="store-date-error-heatmap"></div>
        </article>
        <article class="card span-12">
          <div class="card-head"><h2>Highest Error Stores</h2><span class="meta">Validation segments</span></div>
          <div id="error-store-table"></div>
        </article>
      </div>
    </section>

    <section class="panel" id="submission">
      <div class="grid">
        <article class="card span-7">
          <div class="card-head"><h2>Predicted Sales Distribution</h2><span class="meta">Final submission</span></div>
          <div class="chart" id="prediction-chart"></div>
        </article>
        <article class="card span-5">
          <div class="card-head"><h2>Prediction Summary</h2><span class="meta" id="prediction-count"></span></div>
          <div class="inline-stat"><span>Median</span><strong id="pred-median"></strong></div>
          <div class="inline-stat"><span>Mean</span><strong id="pred-mean"></strong></div>
          <div class="inline-stat"><span>Minimum</span><strong id="pred-min"></strong></div>
          <div class="inline-stat"><span>Maximum</span><strong id="pred-max"></strong></div>
        </article>
        <article class="card span-6">
          <div class="card-head"><h2>Highest Predictions</h2><span class="meta">Top 10</span></div>
          <div id="highest-table"></div>
        </article>
        <article class="card span-6">
          <div class="card-head"><h2>Lowest Predictions</h2><span class="meta">Bottom 10</span></div>
          <div id="lowest-table"></div>
        </article>
      </div>
    </section>

    <footer>Rossmann Store Sales | train.csv, store.csv, test.csv, submission_hist_gbr_store_history.csv, notebook export</footer>
  </main>

  <script>
    const DATA = __DATA__;
    const integer = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
    const number = new Intl.NumberFormat("en-US", { maximumFractionDigits: 3 });
    const pct = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1 });
    let selectedStore = DATA.default_store;

    function $(id) { return document.getElementById(id); }
    function esc(value) {
      return String(value ?? "").replace(/[&<>"']/g, ch => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
    }
    function scale(value, inMin, inMax, outMin, outMax) {
      if (inMax === inMin) return (outMin + outMax) / 2;
      return outMin + ((value - inMin) / (inMax - inMin)) * (outMax - outMin);
    }
    function compact(value) {
      if (Math.abs(value) >= 1000000) return (value / 1000000).toFixed(1) + "M";
      if (Math.abs(value) >= 1000) return Math.round(value / 1000) + "K";
      return integer.format(value);
    }

    function drawHistogram(target, bins, options = {}) {
      const width = 760, height = 310;
      const margin = { top: 18, right: 18, bottom: 48, left: 58 };
      const plotW = width - margin.left - margin.right;
      const plotH = height - margin.top - margin.bottom;
      const maxCount = Math.max(...bins.map(d => d.count));
      const barW = plotW / bins.length;
      const bars = bins.map((d, i) => {
        const h = scale(d.count, 0, maxCount, 0, plotH);
        const x = margin.left + i * barW + 1;
        const y = margin.top + plotH - h;
        return `<rect class="${options.secondary ? "bar-secondary" : "bar-primary"}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(1, barW - 2).toFixed(1)}" height="${h.toFixed(1)}" rx="2"><title>${d.start} to ${d.end}: ${integer.format(d.count)}</title></rect>`;
      }).join("");
      $(target).innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(options.label || "Histogram")}">
        <line class="line-grid" x1="${margin.left}" y1="${margin.top + plotH}" x2="${width - margin.right}" y2="${margin.top + plotH}"></line>
        <line class="line-grid" x1="${margin.left}" y1="${margin.top}" x2="${margin.left}" y2="${margin.top + plotH}"></line>
        <text class="chart-label" x="${margin.left - 9}" y="${margin.top + 5}" text-anchor="end">${integer.format(maxCount)}</text>
        <text class="chart-label" x="${margin.left - 9}" y="${margin.top + plotH}" text-anchor="end">0</text>
        ${bars}
      </svg>`;
    }

    function drawBars(target, rows, labelKey, valueKey, options = {}) {
      const width = 760;
      const rowH = options.rowH || 28;
      const height = rows.length * rowH + 44;
      const margin = { top: 12, right: 84, bottom: 22, left: options.left || 150 };
      const maxValue = Math.max(...rows.map(d => Math.abs(Number(d[valueKey]) || 0)), 1e-9);
      const bars = rows.map((d, i) => {
        const value = Number(d[valueKey]) || 0;
        const y = margin.top + i * rowH;
        const w = scale(Math.abs(value), 0, maxValue, 0, width - margin.left - margin.right);
        const shown = options.percent ? pct.format(value) : options.integer ? integer.format(value) : number.format(value);
        return `
          <text class="chart-label" x="${margin.left - 10}" y="${y + 16}" text-anchor="end">${esc(d[labelKey])}</text>
          <rect class="${options.secondary ? "bar-secondary" : "bar-primary"}" x="${margin.left}" y="${y}" width="${w.toFixed(1)}" height="18" rx="3"><title>${esc(d[labelKey])}: ${shown}</title></rect>
          <text class="chart-label" x="${margin.left + w + 8}" y="${y + 15}">${shown}</text>`;
      }).join("");
      $(target).innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(options.label || "Bar chart")}">${bars}</svg>`;
    }

    function weekStart(dateText) {
      const d = new Date(`${dateText}T00:00:00Z`);
      const day = d.getUTCDay() || 7;
      d.setUTCDate(d.getUTCDate() - day + 1);
      return d.toISOString().slice(0, 10);
    }

    function drawHeatmap(target, rows, valueKey, options = {}) {
      const weeks = [...new Set(rows.map(d => weekStart(d.date)))].sort();
      const weekIndex = new Map(weeks.map((w, i) => [w, i]));
      const values = rows.map(d => Number(d[valueKey]) || 0);
      const min = Math.min(...values), max = Math.max(...values);
      const width = 760;
      const left = 62;
      const top = 24;
      const cell = Math.min(36, Math.floor((width - left - 28) / Math.max(weeks.length, 1)));
      const height = top + 7 * cell + 38;
      const hue = options.hue || 170;
      const color = value => {
        const t = max === min ? 0.5 : (value - min) / (max - min);
        return `hsl(${hue}, 46%, ${92 - t * 48}%)`;
      };
      const rects = rows.map(d => {
        const x = left + weekIndex.get(weekStart(d.date)) * cell;
        const y = top + Number(d.day_of_week) * cell;
        const value = Number(d[valueKey]) || 0;
        const shown = options.percent ? pct.format(value) : integer.format(value);
        return `<rect x="${x}" y="${y}" width="${cell - 2}" height="${cell - 2}" rx="3" fill="${color(value)}"><title>${d.date}: ${shown}</title></rect>`;
      }).join("");
      const labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].map((label, i) =>
        `<text class="chart-label" x="${left - 10}" y="${top + i * cell + cell - 8}" text-anchor="end">${label}</text>`
      ).join("");
      const dateLabels = weeks.map((week, i) => i % 2 === 0 ? `<text class="chart-label" x="${left + i * cell}" y="16">${week.slice(5)}</text>` : "").join("");
      $(target).innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(options.label || "Calendar heatmap")}">${dateLabels}${labels}${rects}</svg>`;
    }

    function drawYearCalendar() {
      const year = $("sales-calendar-year").value;
      const metric = $("sales-calendar-metric").value;
      const rows = DATA.daily_sales.filter(row => row.date.slice(0, 4) === year);
      const weeks = [...new Set(rows.map(row => weekStart(row.date)))].sort();
      const weekIndex = new Map(weeks.map((week, index) => [week, index]));
      const values = rows.map(row => Number(row[metric]) || 0);
      const min = Math.min(...values);
      const max = Math.max(...values);
      const cell = 15;
      const left = 54;
      const top = 34;
      const width = weeks.length * cell + left + 18;
      const height = 7 * cell + top + 30;
      const labels = {
        total_sales: "Total sales",
        open_stores: "Open stores",
        promo_rows: "Promo rows",
      };
      const hue = metric === "total_sales" ? 166 : metric === "open_stores" ? 218 : 22;
      const color = value => {
        const t = max === min ? 0.5 : (value - min) / (max - min);
        return `hsl(${hue}, 46%, ${94 - t * 50}%)`;
      };
      const cells = rows.map(row => {
        const x = left + weekIndex.get(weekStart(row.date)) * cell;
        const y = top + Number(row.day_of_week) * cell;
        const value = Number(row[metric]) || 0;
        return `<rect x="${x}" y="${y}" width="${cell - 2}" height="${cell - 2}" rx="2" fill="${color(value)}"><title>${row.date}: ${integer.format(value)} ${labels[metric].toLowerCase()}</title></rect>`;
      }).join("");
      const dayLabels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].map((day, index) =>
        `<text class="chart-label" x="${left - 10}" y="${top + index * cell + 11}" text-anchor="end">${day}</text>`
      ).join("");
      const monthLabels = [];
      let lastMonth = "";
      for (const row of rows) {
        const month = new Date(`${row.date}T00:00:00Z`).toLocaleString("en-US", { month: "short", timeZone: "UTC" });
        if (month !== lastMonth) {
          monthLabels.push(`<text class="chart-label" x="${left + weekIndex.get(weekStart(row.date)) * cell}" y="18">${month}</text>`);
          lastMonth = month;
        }
      }
      $("sales-calendar-meta").textContent = `${labels[metric]} in ${year}`;
      $("sales-heatmap").innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Daily sales calendar for ${year}">
        ${monthLabels.join("")}
        ${dayLabels}
        ${cells}
        <text class="chart-label" x="${left}" y="${height - 8}">${labels[metric]}: low</text>
        <rect x="${left + 118}" y="${height - 18}" width="42" height="10" rx="2" fill="${color(min)}"></rect>
        <rect x="${left + 166}" y="${height - 18}" width="42" height="10" rx="2" fill="${color(max)}"></rect>
        <text class="chart-label" x="${left + 216}" y="${height - 8}">high</text>
      </svg>`;
    }

    function table(target, rows, columns) {
      const head = columns.map(([key, label]) => `<th>${esc(label)}</th>`).join("");
      const body = rows.map(row => `<tr>${columns.map(([key, label, format]) => {
        const value = row[key];
        const shown = format === "pct" ? pct.format(value || 0) : format === "int" ? integer.format(value || 0) : format === "sales" ? integer.format(value || 0) : esc(value);
        return `<td>${shown}</td>`;
      }).join("")}</tr>`).join("");
      $(target).innerHTML = `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
    }

    function initMetrics() {
      $("metric-train").textContent = integer.format(DATA.overview.train_rows);
      $("metric-median").textContent = integer.format(DATA.overview.median_sales);
      $("metric-rmspe").textContent = number.format(DATA.overview.best_rmspe);
      $("metric-stores").textContent = integer.format(DATA.overview.stores);
    }

    function initTabs() {
      document.querySelectorAll("[data-tab]").forEach(button => {
        button.addEventListener("click", () => {
          document.querySelectorAll("[data-tab]").forEach(item => item.setAttribute("aria-selected", String(item === button)));
          document.querySelectorAll(".panel").forEach(panel => panel.classList.toggle("active", panel.id === button.dataset.tab));
        });
      });
    }

    function setupStoreControls() {
      const types = ["All", ...new Set(DATA.store_similarity.map(d => d.store_type).sort())];
      const assortments = ["All", ...new Set(DATA.store_similarity.map(d => d.assortment).sort())];
      $("store-type-filter").innerHTML = types.map(value => `<option>${esc(value)}</option>`).join("");
      $("assortment-filter").innerHTML = assortments.map(value => `<option>${esc(value)}</option>`).join("");
      $("store-color-field").innerHTML = [
        ["mean_abs_pct_error", "Validation error"],
        ["mean_sales", "Average sales"],
        ["promo_lift", "Promo lift"]
      ].map(([value, label]) => `<option value="${value}">${label}</option>`).join("");
      ["store-type-filter", "assortment-filter", "store-color-field"].forEach(id => $(id).addEventListener("change", drawStoreMap));
    }

    function setupSalesCalendarControls() {
      const years = [...new Set(DATA.daily_sales.map(row => row.date.slice(0, 4)))].sort();
      $("sales-calendar-year").innerHTML = years.map(year => `<option value="${year}">${year}</option>`).join("");
      $("sales-calendar-year").value = years[years.length - 1];
      $("sales-calendar-metric").innerHTML = [
        ["total_sales", "Total sales"],
        ["open_stores", "Open stores"],
        ["promo_rows", "Promo rows"],
      ].map(([value, label]) => `<option value="${value}">${label}</option>`).join("");
      ["sales-calendar-year", "sales-calendar-metric"].forEach(id => $(id).addEventListener("change", drawYearCalendar));
    }

    function setupStoreDateErrorControls() {
      const maxStores = DATA.store_errors.length;
      const countOptions = [15, 25, maxStores].filter((value, index, values) => value <= maxStores && values.indexOf(value) === index);
      $("store-date-count").innerHTML = countOptions.map(value => `<option value="${value}">${value}</option>`).join("");
      $("store-date-count").value = String(countOptions[Math.min(1, countOptions.length - 1)]);
      $("store-date-sort").innerHTML = [
        ["mean_abs_pct_error", "Mean error"],
        ["p90_abs_pct_error", "P90 error"],
        ["mean_sales", "Mean sales"],
        ["promo_lift", "Promo lift"],
      ].map(([value, label]) => `<option value="${value}">${label}</option>`).join("");
      ["store-date-count", "store-date-sort"].forEach(id => $(id).addEventListener("change", drawStoreDateErrorHeatmap));
    }

    function filteredStores() {
      const type = $("store-type-filter").value;
      const assortment = $("assortment-filter").value;
      return DATA.store_similarity.filter(row =>
        (type === "All" || row.store_type === type) &&
        (assortment === "All" || row.assortment === assortment)
      );
    }

    function updateSelectedStore() {
      const row = DATA.store_similarity.find(item => String(item.Store) === String(selectedStore)) || DATA.store_similarity[0];
      $("selected-store-id").textContent = `Store ${row.Store}`;
      $("selected-mean-sales").textContent = integer.format(row.mean_sales || 0);
      $("selected-error").textContent = pct.format(row.mean_abs_pct_error || 0);
      $("selected-type").textContent = row.store_type || "";
      $("selected-assortment").textContent = row.assortment || "";
      $("selected-promo-lift").textContent = pct.format(row.promo_lift || 0);
    }

    function pointColor(row, field, min, max) {
      const value = Number(row[field]) || 0;
      const t = max === min ? 0.5 : (value - min) / (max - min);
      const hue = field === "mean_abs_pct_error" ? 16 : field === "promo_lift" ? 205 : 170;
      return `hsl(${hue}, 44%, ${76 - t * 38}%)`;
    }

    function drawStoreMap() {
      const rows = filteredStores();
      if (!rows.some(row => String(row.Store) === String(selectedStore)) && rows.length) selectedStore = rows[0].Store;
      const field = $("store-color-field").value;
      const width = 900, height = 520, margin = 34;
      const xs = rows.map(d => d.MapX), ys = rows.map(d => d.MapY);
      const values = rows.map(d => Number(d[field]) || 0);
      const sales = rows.map(d => Number(d.mean_sales) || 0);
      const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
      const minValue = Math.min(...values), maxValue = Math.max(...values), maxSales = Math.max(...sales, 1);
      const points = rows.map(row => {
        const x = scale(row.MapX, minX, maxX, margin, width - margin);
        const y = scale(row.MapY, minY, maxY, height - margin, margin);
        const radius = scale(row.mean_sales || 0, 0, maxSales, 3.5, 11);
        const selected = String(row.Store) === String(selectedStore);
        const cls = selected ? "dot-selected" : "";
        const fill = selected ? "" : `fill="${pointColor(row, field, minValue, maxValue)}"`;
        return `<circle class="${cls}" ${fill} cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${radius.toFixed(1)}" data-store="${row.Store}"><title>Store ${row.Store} | ${field}: ${number.format(Number(row[field]) || 0)}</title></circle>`;
      }).join("");
      $("store-map-count").textContent = `${integer.format(rows.length)} stores`;
      $("store-map").innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Store behavior map">
        <line class="line-grid" x1="${margin}" y1="${height - margin}" x2="${width - margin}" y2="${height - margin}"></line>
        <line class="line-grid" x1="${margin}" y1="${margin}" x2="${margin}" y2="${height - margin}"></line>
        ${points}
      </svg>`;
      $("store-map").querySelectorAll("circle").forEach(circle => {
        circle.addEventListener("click", () => {
          selectedStore = circle.dataset.store;
          updateSelectedStore();
          drawStoreMap();
        });
      });
      updateSelectedStore();
    }

    function drawStoreMix() {
      const typeRows = DATA.store_type_counts.map(row => ({ label: `Type ${row.name}`, value: row.count }));
      const assortRows = DATA.assortment_counts.map(row => ({ label: `Assortment ${row.name}`, value: row.count }));
      $("store-mix-chart").innerHTML = `<div id="store-type-counts"></div><div id="assortment-counts"></div>`;
      drawBars("store-type-counts", typeRows, "label", "value", { left: 110, integer: true, label: "Store type counts" });
      drawBars("assortment-counts", assortRows, "label", "value", { left: 130, integer: true, secondary: true, label: "Assortment counts" });
    }


    function drawActualPredicted() {
      const rows = DATA.validation_scatter;
      const width = 760, height = 420;
      const margin = { top: 20, right: 22, bottom: 50, left: 64 };
      const plotW = width - margin.left - margin.right;
      const plotH = height - margin.top - margin.bottom;
      const maxValue = Math.max(...rows.map(row => Math.max(row.actual, row.prediction)), 1);
      const points = rows.map(row => {
        const x = scale(row.actual, 0, maxValue, margin.left, margin.left + plotW);
        const y = scale(row.prediction, 0, maxValue, margin.top + plotH, margin.top);
        const cls = row.abs_pct_error >= 0.3 ? "dot-hot" : "dot";
        return `<circle class="${cls}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="2.5"><title>Store ${row.store} | ${row.date} | actual ${integer.format(row.actual)} | predicted ${integer.format(row.prediction)} | error ${pct.format(row.abs_pct_error)}</title></circle>`;
      }).join("");
      $("actual-predicted-chart").innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Actual vs predicted sales">
        <line class="line-grid" x1="${margin.left}" y1="${margin.top + plotH}" x2="${width - margin.right}" y2="${margin.top + plotH}"></line>
        <line class="line-grid" x1="${margin.left}" y1="${margin.top}" x2="${margin.left}" y2="${margin.top + plotH}"></line>
        <line x1="${margin.left}" y1="${margin.top + plotH}" x2="${margin.left + plotW}" y2="${margin.top}" stroke="var(--accent-4)" stroke-width="2"></line>
        <text class="chart-label" x="${margin.left}" y="${height - 18}">Actual sales</text>
        <text class="chart-label" x="${margin.left - 12}" y="${margin.top + 4}" text-anchor="end">Predicted</text>
        <text class="chart-label" x="${width - margin.right}" y="${height - 18}" text-anchor="end">${compact(maxValue)}</text>
        ${points}
      </svg>`;
    }

    function drawValidationTestDistribution() {
      const series = [
        ["Validation actual", DATA.validation_actual_histogram, "bar-primary"],
        ["Validation predicted", DATA.validation_prediction_histogram, "bar-secondary"],
        ["Test predicted", DATA.prediction_histogram, "bar-tertiary"],
      ];
      const width = 760, height = 320;
      const margin = { top: 26, right: 24, bottom: 58, left: 58 };
      const plotW = width - margin.left - margin.right;
      const plotH = height - margin.top - margin.bottom;
      const allBins = series.flatMap(item => item[1]);
      const minX = Math.min(...allBins.map(bin => bin.start));
      const maxX = Math.max(...allBins.map(bin => bin.end));
      const maxCount = Math.max(...allBins.map(bin => bin.count), 1);
      const bars = series.map(([label, bins, cls], seriesIndex) => bins.map(bin => {
        const x1 = scale(bin.start, minX, maxX, margin.left, margin.left + plotW);
        const x2 = scale(bin.end, minX, maxX, margin.left, margin.left + plotW);
        const h = scale(bin.count, 0, maxCount, 0, plotH);
        const y = margin.top + plotH - h;
        const w = Math.max(1, x2 - x1 - 1);
        return `<rect class="${cls}" x="${x1.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" opacity="0.42"><title>${label}: ${integer.format(bin.count)} rows</title></rect>`;
      }).join("")).join("");
      const legend = series.map(([label, bins, cls], i) => `<text class="chart-label" x="${margin.left + i * 180}" y="18">${label}</text><rect class="${cls}" x="${margin.left + i * 180 - 18}" y="8" width="10" height="10" opacity="0.7"></rect>`).join("");
      $("validation-test-chart").innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Validation vs test distribution">
        ${legend}
        <line class="line-grid" x1="${margin.left}" y1="${margin.top + plotH}" x2="${width - margin.right}" y2="${margin.top + plotH}"></line>
        ${bars}
        <text class="chart-label" x="${margin.left}" y="${height - 22}">${compact(minX)}</text>
        <text class="chart-label" x="${width - margin.right}" y="${height - 22}" text-anchor="end">${compact(maxX)}</text>
      </svg>`;
    }

    function drawStoreDateErrorHeatmap() {
      const count = Number($("store-date-count").value || 25);
      const sortField = $("store-date-sort").value || "mean_abs_pct_error";
      const storeRows = [...DATA.store_errors]
        .sort((a, b) => Number(b[sortField] || 0) - Number(a[sortField] || 0))
        .slice(0, count);
      const stores = storeRows.map(row => String(row.Store));
      const dates = DATA.validation_daily_error.map(row => row.date).sort();
      const rowLookup = new Map(DATA.store_date_error.map(row => [`${row.store}|${row.date}`, row]));
      const dateIndex = new Map(dates.map((date, index) => [date, index]));
      const values = [];
      for (const store of stores) {
        for (const date of dates) {
          const row = rowLookup.get(`${store}|${date}`);
          if (row) values.push(Number(row.error) || 0);
        }
      }
      const sortedValues = values.slice().sort((a, b) => a - b);
      const cap = sortedValues.length ? sortedValues[Math.floor(sortedValues.length * 0.95)] : 1;
      const maxValue = Math.max(cap, 1e-9);
      const width = 900;
      const left = 116;
      const top = 42;
      const cellW = Math.floor((width - left - 30) / dates.length);
      const cellH = count <= 20 ? 18 : count <= 30 ? 15 : 12;
      const height = top + stores.length * cellH + 56;
      const color = value => {
        const t = Math.min(1, value / maxValue);
        return `hsl(16, 52%, ${95 - t * 49}%)`;
      };
      const cells = stores.flatMap((store, storePosition) => dates.map(date => {
        const row = rowLookup.get(`${store}|${date}`);
        const x = left + dateIndex.get(date) * cellW;
        const y = top + storePosition * cellH;
        if (!row) {
          return `<rect x="${x}" y="${y}" width="${cellW - 1}" height="${cellH - 1}" fill="var(--surface-soft)" opacity="0.75"><title>Store ${store} | ${date}: no scored open-sales row</title></rect>`;
        }
        const error = Number(row.error) || 0;
        return `<rect x="${x}" y="${y}" width="${cellW - 1}" height="${cellH - 1}" fill="${color(error)}"><title>Store ${store} | ${date} | error ${pct.format(error)}</title></rect>`;
      })).join("");
      const storeLabels = storeRows.map((row, index) => {
        const y = top + index * cellH + Math.max(10, cellH - 3);
        return `<text class="chart-label" x="${left - 9}" y="${y}" text-anchor="end">${row.Store} · ${pct.format(row.mean_abs_pct_error || 0)}</text>`;
      }).join("");
      const dateLabels = dates.map((date, index) => {
        if (index % 3 !== 0 && index !== dates.length - 1) return "";
        const x = left + index * cellW + cellW / 2;
        return `<text class="chart-label" x="${x}" y="24" text-anchor="middle">${date.slice(5)}</text>`;
      }).join("");
      const legendY = height - 22;
      const legend = `
        <text class="chart-label" x="${left}" y="${legendY}">no scored row</text>
        <rect x="${left + 88}" y="${legendY - 10}" width="22" height="10" fill="var(--surface-soft)" opacity="0.75"></rect>
        <text class="chart-label" x="${left + 132}" y="${legendY}">low error</text>
        <rect x="${left + 190}" y="${legendY - 10}" width="28" height="10" fill="${color(0)}"></rect>
        <rect x="${left + 224}" y="${legendY - 10}" width="28" height="10" fill="${color(maxValue)}"></rect>
        <text class="chart-label" x="${left + 260}" y="${legendY}">high error, capped at ${pct.format(maxValue)}</text>
      `;
      $("store-date-error-meta").textContent = `${stores.length} stores x ${dates.length} days`;
      $("store-date-error-heatmap").innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Store by date validation error heatmap">
        ${dateLabels}
        ${storeLabels}
        ${cells}
        ${legend}
      </svg>`;
    }

    function init() {
      initMetrics();
      initTabs();
      setupStoreControls();
      setupSalesCalendarControls();
      setupStoreDateErrorControls();

      drawHistogram("sales-histogram", DATA.sales_histogram, { label: "Sales histogram" });
      drawBars("missing-chart", DATA.store_missing, "feature", "percent", { left: 190, percent: true, secondary: true });
      drawYearCalendar();
      drawStoreMix();

      drawStoreMap();

      table("promo-table", DATA.promo_lift_segments, [
        ["StoreType", "Type"],
        ["Assortment", "Assortment"],
        ["no_promo_mean_sales", "No promo", "sales"],
        ["promo_mean_sales", "Promo", "sales"],
        ["promo_lift", "Lift", "pct"],
      ]);
      drawBars("dow-chart", DATA.sales_by_day, "name", "median", { left: 60, integer: true });
      drawBars("store-type-sales-chart", DATA.sales_by_store_type, "name", "median", { left: 80, integer: true, secondary: true });
      drawBars("importance-chart", DATA.feature_importance.slice(0, 12), "feature", "importance_mean", { left: 190 });

      drawBars("model-chart", DATA.model_results, "model", "rmspe", { left: 270 });
      $("model-notes").innerHTML = DATA.model_notes.map(row => `<div class="inline-stat"><span>${esc(row.label)}</span><strong>${esc(row.value)}</strong></div>`).join("");
      drawActualPredicted();
      drawValidationTestDistribution();
      drawHeatmap("error-heatmap", DATA.validation_daily_error, "mean_abs_pct_error", { label: "Validation error", hue: 18, percent: true });
      drawStoreDateErrorHeatmap();
      table("error-store-table", DATA.store_errors, [
        ["Store", "Store"],
        ["store_type", "Type"],
        ["assortment", "Assortment"],
        ["mean_sales", "Mean sales", "sales"],
        ["promo_lift", "Promo lift", "pct"],
        ["mean_abs_pct_error", "Mean error", "pct"],
      ]);

      drawHistogram("prediction-chart", DATA.prediction_histogram, { label: "Prediction histogram", secondary: true });
      $("prediction-count").textContent = `${integer.format(DATA.prediction_summary.count)} rows`;
      $("pred-median").textContent = integer.format(DATA.prediction_summary.median);
      $("pred-mean").textContent = integer.format(DATA.prediction_summary.mean);
      $("pred-min").textContent = integer.format(DATA.prediction_summary.min);
      $("pred-max").textContent = integer.format(DATA.prediction_summary.max);
      table("highest-table", DATA.highest_predictions, [["id", "Id"], ["store", "Store"], ["date", "Date"], ["prediction", "Prediction", "sales"], ["promo", "Promo"]]);
      table("lowest-table", DATA.lowest_predictions, [["id", "Id"], ["store", "Store"], ["date", "Date"], ["prediction", "Prediction", "sales"], ["promo", "Promo"]]);
    }

    init();
  </script>
</body>
</html>
"""


def main() -> None:
    missing = [path for path in [TRAIN_PATH, TEST_PATH, STORE_PATH, SUBMISSION_PATH, VISUAL_DATA_PATH] if not path.exists()]
    if missing:
        raise SystemExit("Missing required files: " + ", ".join(str(path) for path in missing))
    payload = load_payload()
    ENRICHED_PAYLOAD_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    DASHBOARD_PATH.write_text(
        HTML_TEMPLATE.replace("__DATA__", json.dumps(payload, separators=(",", ":"))),
        encoding="utf-8",
    )
    print(DASHBOARD_PATH)


if __name__ == "__main__":
    main()
