"""
HTML Dashboard Report Generator.

Produces a standalone HTML file with:
- Sentiment distribution pie chart
- Confidence score histogram
- Top N most confident positive & negative reviews
- Summary statistics table

Uses Chart.js via CDN — no extra Python dependencies needed.
"""

import pandas as pd
import logging
import json
from datetime import datetime

logger = logging.getLogger(__name__)


def generate_report(
    results_path: str,
    output_path: str,
    title: str = "Sentiment Analysis Report",
    top_n: int = 5
):
    """
    Generate a standalone HTML dashboard from pipeline results.

    Args:
        results_path: Path to results CSV (output of predict.py).
        output_path: Where to save the HTML report.
        title: Report title displayed in the header.
        top_n: Number of top reviews to show per sentiment.
    """
    logger.info(f"Loading results from {results_path}...")
    df = pd.read_csv(results_path)

    # --- Compute statistics ---
    total = len(df)
    sentiment_counts = df["sentiment"].value_counts().to_dict()
    avg_confidence = round(df["confidence_score"].mean(), 4)
    uncertain_count = int((df["sentiment"] == "Uncertain").sum())
    mixed_count = int(df.get("is_mixed", pd.Series([False] * total)).sum()) if "is_mixed" in df.columns else 0

    # Percentages for pie chart
    labels = list(sentiment_counts.keys())
    values = list(sentiment_counts.values())
    colors = []
    color_map = {
        "Positive": "#10b981",
        "Neutral": "#f59e0b",
        "Negative": "#ef4444",
        "Uncertain": "#6b7280",
    }
    for label in labels:
        colors.append(color_map.get(label, "#8b5cf6"))

    # Confidence distribution buckets (0-0.2, 0.2-0.4, ..., 0.8-1.0)
    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    bin_labels = ["0.0–0.2", "0.2–0.4", "0.4–0.6", "0.6–0.8", "0.8–1.0"]
    hist_values = pd.cut(df["confidence_score"], bins=bins, labels=bin_labels, include_lowest=True).value_counts().sort_index().tolist()

    # Top N reviews per sentiment
    top_positive = df[df["sentiment"] == "Positive"].nlargest(top_n, "confidence_score")[["original_review", "confidence_score"]].to_dict("records")
    top_negative = df[df["sentiment"] == "Negative"].nlargest(top_n, "confidence_score")[["original_review", "confidence_score"]].to_dict("records")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # --- Build HTML ---
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: #e2e8f0;
            min-height: 100vh;
            padding: 2rem;
        }}
        .header {{
            text-align: center;
            margin-bottom: 2rem;
        }}
        .header h1 {{
            font-size: 2.2rem;
            background: linear-gradient(90deg, #818cf8, #c084fc);
            -webkit-background-clip: text;
            background-clip: text;
            -webkit-text-fill-color: transparent;
            color: transparent;
            margin-bottom: 0.5rem;
        }}
        .header .timestamp {{ color: #94a3b8; font-size: 0.9rem; }}
        .grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 1.5rem;
            max-width: 1200px;
            margin: 0 auto;
        }}
        .card {{
            background: rgba(30, 41, 59, 0.8);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(148, 163, 184, 0.15);
            border-radius: 16px;
            padding: 1.5rem;
            transition: transform 0.2s, box-shadow 0.2s;
        }}
        .card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        }}
        .card h2 {{
            font-size: 1.1rem;
            color: #c084fc;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }}
        .card.full-width {{ grid-column: 1 / -1; }}
        .stat-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
            gap: 1rem;
        }}
        .stat {{
            text-align: center;
            padding: 1rem;
            background: rgba(15, 23, 42, 0.6);
            border-radius: 12px;
        }}
        .stat .value {{
            font-size: 1.8rem;
            font-weight: 700;
            background: linear-gradient(90deg, #818cf8, #c084fc);
            -webkit-background-clip: text;
            background-clip: text;
            -webkit-text-fill-color: transparent;
            color: transparent;
        }}
        .stat .label {{ color: #94a3b8; font-size: 0.8rem; margin-top: 0.3rem; }}
        .review-list {{ list-style: none; }}
        .review-list li {{
            padding: 0.8rem 1rem;
            background: rgba(15, 23, 42, 0.5);
            border-radius: 8px;
            margin-bottom: 0.6rem;
            border-left: 3px solid;
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 1rem;
        }}
        .review-list li.positive {{ border-left-color: #10b981; }}
        .review-list li.negative {{ border-left-color: #ef4444; }}
        .review-text {{ flex: 1; font-size: 0.9rem; line-height: 1.4; }}
        .review-conf {{
            font-size: 0.8rem;
            font-weight: 600;
            white-space: nowrap;
            padding: 0.2rem 0.6rem;
            border-radius: 20px;
            background: rgba(129, 140, 248, 0.2);
            color: #a5b4fc;
        }}
        .chart-wrapper {{ position: relative; max-height: 300px; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>📊 {title}</h1>
        <p class="timestamp">Generated on {timestamp}</p>
    </div>

    <div class="grid">
        <!-- Summary Stats -->
        <div class="card full-width">
            <h2>📋 Summary</h2>
            <div class="stat-grid">
                <div class="stat">
                    <div class="value">{total}</div>
                    <div class="label">Total Reviews</div>
                </div>
                <div class="stat">
                    <div class="value">{avg_confidence}</div>
                    <div class="label">Avg Confidence</div>
                </div>
                <div class="stat">
                    <div class="value">{sentiment_counts.get("Positive", 0)}</div>
                    <div class="label">Positive</div>
                </div>
                <div class="stat">
                    <div class="value">{sentiment_counts.get("Neutral", 0)}</div>
                    <div class="label">Neutral</div>
                </div>
                <div class="stat">
                    <div class="value">{sentiment_counts.get("Negative", 0)}</div>
                    <div class="label">Negative</div>
                </div>
                <div class="stat">
                    <div class="value">{uncertain_count}</div>
                    <div class="label">Uncertain</div>
                </div>
            </div>
        </div>

        <!-- Pie Chart -->
        <div class="card">
            <h2>🥧 Sentiment Distribution</h2>
            <div class="chart-wrapper">
                <canvas id="pieChart"></canvas>
            </div>
        </div>

        <!-- Histogram -->
        <div class="card">
            <h2>📈 Confidence Distribution</h2>
            <div class="chart-wrapper">
                <canvas id="histChart"></canvas>
            </div>
        </div>

        <!-- Top Positive -->
        <div class="card">
            <h2>🟢 Top Positive Reviews</h2>
            <ul class="review-list">
                {"".join(f'<li class="positive"><span class="review-text">{r["original_review"][:120]}{"..." if len(str(r["original_review"])) > 120 else ""}</span><span class="review-conf">{r["confidence_score"]}</span></li>' for r in top_positive) if top_positive else '<li>No positive reviews found.</li>'}
            </ul>
        </div>

        <!-- Top Negative -->
        <div class="card">
            <h2>🔴 Top Negative Reviews</h2>
            <ul class="review-list">
                {"".join(f'<li class="negative"><span class="review-text">{r["original_review"][:120]}{"..." if len(str(r["original_review"])) > 120 else ""}</span><span class="review-conf">{r["confidence_score"]}</span></li>' for r in top_negative) if top_negative else '<li>No negative reviews found.</li>'}
            </ul>
        </div>
    </div>

    <script>
        // Pie Chart
        new Chart(document.getElementById('pieChart'), {{
            type: 'doughnut',
            data: {{
                labels: {json.dumps(labels)},
                datasets: [{{
                    data: {json.dumps(values)},
                    backgroundColor: {json.dumps(colors)},
                    borderWidth: 0,
                    hoverOffset: 8
                }}]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: true,
                plugins: {{
                    legend: {{
                        position: 'bottom',
                        labels: {{ color: '#e2e8f0', padding: 16, font: {{ size: 13 }} }}
                    }}
                }}
            }}
        }});

        // Histogram
        new Chart(document.getElementById('histChart'), {{
            type: 'bar',
            data: {{
                labels: {json.dumps(bin_labels)},
                datasets: [{{
                    label: 'Reviews',
                    data: {json.dumps(hist_values)},
                    backgroundColor: 'rgba(129, 140, 248, 0.6)',
                    borderColor: '#818cf8',
                    borderWidth: 1,
                    borderRadius: 6
                }}]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: true,
                plugins: {{
                    legend: {{ display: false }}
                }},
                scales: {{
                    y: {{
                        beginAtZero: true,
                        ticks: {{ color: '#94a3b8', stepSize: 1 }},
                        grid: {{ color: 'rgba(148, 163, 184, 0.1)' }}
                    }},
                    x: {{
                        ticks: {{ color: '#94a3b8' }},
                        grid: {{ display: false }}
                    }}
                }}
            }}
        }});
    </script>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    logger.info(f"Dashboard report saved to {output_path}")
    return output_path


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Generate HTML sentiment dashboard")
    parser.add_argument("--results", type=str, default="data/output/results.csv")
    parser.add_argument("--output", type=str, default="data/output/dashboard.html")
    parser.add_argument("--title", type=str, default="Sentiment Analysis Report")
    parser.add_argument("--top_n", type=int, default=5)
    args = parser.parse_args()
    generate_report(args.results, args.output, title=args.title, top_n=args.top_n)
