"""Render standalone Q4 Plotly report (`charts/q4_analytics.html`) and update
the public website (`shivalik-capital.github.io`) with verified Q4 data,
real interactive charts, fixed subpage links, and `Shivalik Research` branding.
"""

from __future__ import annotations

import argparse
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHART_JSON = os.path.join(ROOT, "charts", "q4_chart_data.json")
DEFAULT_WEBSITE_DIR = "/Users/desktop/.gemini/antigravity/brain/9c2ab0e8-bf51-408b-ae9a-ed35822750af/scratch/website"
GITHUB_REPO_URL = "https://github.com/Shivalik-Capital/shivalik-capital-engine"


def build_plotly_js(chart_data: dict) -> str:
    """Return clean vanilla JS building all 6 interactive Plotly visualizations from real JSON."""
    payload = json.dumps(chart_data)
    return f"""    <script>
    const DATA = {payload};
    const BASE = {{
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: {{ family: 'Arial, sans-serif', color: '#888', size: 11 }},
      margin: {{ t: 32, r: 16, b: 40, l: 52 }},
      xaxis: {{ gridcolor: '#1a1a1a', zeroline: false, tickfont: {{ color: '#666' }}, linecolor: '#222', showline: true }},
      yaxis: {{ gridcolor: '#1a1a1a', zeroline: false, tickfont: {{ color: '#666' }}, linecolor: '#222', showline: true }},
      legend: {{ bgcolor: 'rgba(10,10,10,0.85)', bordercolor: '#222', borderwidth: 1, font: {{ color: '#aaa', size: 10 }},
                orientation: 'h', x: 0, y: 1.12 }},
      hovermode: 'x unified',
      hoverlabel: {{ bgcolor: '#111', bordercolor: '#333', font: {{ color: '#fff', size: 12 }} }}
    }};
    const CFG = {{ displayModeBar: false, responsive: true }};
    const REGIME_SHAPES = [
      {{ type: 'rect', xref: 'x', yref: 'paper', x0: '2020-02-01', x1: '2020-05-01', y0: 0, y1: 1, fillcolor: 'rgba(255,255,255,0.03)', line: {{ width: 0 }} }},
      {{ type: 'rect', xref: 'x', yref: 'paper', x0: '2022-01-01', x1: '2022-10-01', y0: 0, y1: 1, fillcolor: 'rgba(255,255,255,0.03)', line: {{ width: 0 }} }}
    ];

    // 1. U.S. S&P 500 11-Year Equity Curve
    Plotly.newPlot('chart_us', [
      {{ x: DATA.us.dates, y: DATA.us.blend, name: '50/50 Blend ($' + DATA.us.blend[DATA.us.blend.length-1] + ')', mode: 'lines', line: {{ color: '#c9a84c', width: 2.4 }}, hovertemplate: '$%{{y:.1f}}' }},
      {{ x: DATA.us.dates, y: DATA.us.mr, name: 'Q4 MR_VIX_Cond ($' + DATA.us.mr[DATA.us.mr.length-1] + ')', mode: 'lines', line: {{ color: '#27ae60', width: 1.8 }}, hovertemplate: '$%{{y:.1f}}' }},
      {{ x: DATA.us.dates, y: DATA.us.tccm, name: 'Q3 TCCM ($' + DATA.us.tccm[DATA.us.tccm.length-1] + ')', mode: 'lines', line: {{ color: '#4b7bec', width: 1.6 }}, hovertemplate: '$%{{y:.1f}}' }},
      {{ x: DATA.us.dates, y: DATA.us.bench, name: 'SPY ($' + DATA.us.bench[DATA.us.bench.length-1] + ')', mode: 'lines', line: {{ color: '#888', width: 1.4, dash: 'dot' }}, hovertemplate: '$%{{y:.1f}}' }}
    ], {{
      ...BASE,
      yaxis: {{ ...BASE.yaxis, tickprefix: '$' }},
      shapes: REGIME_SHAPES,
      annotations: [
        {{ x: '2020-03-15', y: 0.94, xref: 'x', yref: 'paper', text: 'COVID', showarrow: false, font: {{ size: 9, color: '#666' }} }},
        {{ x: '2022-05-15', y: 0.94, xref: 'x', yref: 'paper', text: '2022 Bear', showarrow: false, font: {{ size: 9, color: '#666' }} }}
      ]
    }}, CFG);

    // 2. India Nifty 50 11-Year Equity Curve (Pre-Tax, Net 14 bps STT)
    Plotly.newPlot('chart_india', [
      {{ x: DATA.india.dates, y: DATA.india.mr, name: 'Q4 MR_XS_K10 Pre-Tax (₹' + DATA.india.mr[DATA.india.mr.length-1] + ')', mode: 'lines', line: {{ color: '#27ae60', width: 2.0 }}, hovertemplate: '₹%{{y:.1f}}' }},
      {{ x: DATA.india.dates, y: DATA.india.bench, name: 'NIFTYBEES (₹' + DATA.india.bench[DATA.india.bench.length-1] + ')', mode: 'lines', line: {{ color: '#888', width: 1.5, dash: 'dot' }}, hovertemplate: '₹%{{y:.1f}}' }},
      {{ x: DATA.india.dates, y: DATA.india.blend, name: '50/50 Blend (₹' + DATA.india.blend[DATA.india.blend.length-1] + ')', mode: 'lines', line: {{ color: '#c9a84c', width: 2.2 }}, hovertemplate: '₹%{{y:.1f}}' }},
      {{ x: DATA.india.dates, y: DATA.india.tccm, name: 'Q3 TCCM (₹' + DATA.india.tccm[DATA.india.tccm.length-1] + ')', mode: 'lines', line: {{ color: '#4b7bec', width: 1.6 }}, hovertemplate: '₹%{{y:.1f}}' }}
    ], {{
      ...BASE,
      yaxis: {{ ...BASE.yaxis, tickprefix: '₹' }},
      shapes: REGIME_SHAPES
    }}, CFG);

    // 3. Friction & Tax Break-Even Curve (0-30 bps)
    Plotly.newPlot('chart_friction', [
      {{ x: DATA.friction.us_vix.bps, y: DATA.friction.us_vix.cagr_pct, name: 'US MR_VIX_Cond (Pre-Tax)', mode: 'lines+markers', line: {{ color: '#c9a84c', width: 2.4 }}, marker: {{ size: 6 }}, hovertemplate: '%{{y:.2f}}% CAGR' }},
      {{ x: DATA.friction.india_xs.bps, y: DATA.friction.india_xs.cagr_pct, name: 'India MR_XS_K10 (Pre-Tax)', mode: 'lines+markers', line: {{ color: '#4b7bec', width: 2.4 }}, marker: {{ size: 6 }}, hovertemplate: '%{{y:.2f}}% CAGR' }},
      {{ x: DATA.friction.india_raw.bps, y: DATA.friction.india_raw.cagr_pct, name: 'India Naive Raw Z (Q3 Sec 6)', mode: 'lines+markers', line: {{ color: '#c0392b', width: 1.6, dash: 'dash' }}, marker: {{ size: 5 }}, hovertemplate: '%{{y:.2f}}% CAGR' }},
      {{ x: [14.0], y: [DATA.friction.india_after_stcg_pct], name: 'India After 20% STCG (10.92%)', mode: 'markers+text', text: ['10.92% Post-Tax'], textposition: 'bottom right', textfont: {{ color: '#e67e22', size: 10 }}, marker: {{ color: '#e67e22', size: 10, symbol: 'diamond' }} }}
    ], {{
      ...BASE,
      xaxis: {{ ...BASE.xaxis, title: {{ text: 'One-Way Transaction Cost (bps)', font: {{ color: '#666', size: 11 }} }}, ticksuffix: ' bps' }},
      yaxis: {{ ...BASE.yaxis, title: {{ text: 'Net CAGR (%)', font: {{ color: '#666', size: 11 }} }}, ticksuffix: '%', zeroline: true, zerolinecolor: '#333' }},
      shapes: [
        {{ type: 'line', xref: 'x', yref: 'paper', x0: 5, x1: 5, y0: 0, y1: 1, line: {{ color: '#c9a84c', width: 1, dash: 'dot' }} }},
        {{ type: 'line', xref: 'x', yref: 'paper', x0: 14, x1: 14, y0: 0, y1: 1, line: {{ color: '#4b7bec', width: 1, dash: 'dot' }} }},
        {{ type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: DATA.friction.spy_cagr_pct, y1: DATA.friction.spy_cagr_pct, line: {{ color: '#666', width: 1, dash: 'dash' }} }},
        {{ type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: DATA.friction.nifty_cagr_pct, y1: DATA.friction.nifty_cagr_pct, line: {{ color: '#555', width: 1, dash: 'dash' }} }}
      ],
      annotations: [
        {{ x: 5, y: 0.98, xref: 'x', yref: 'paper', text: 'US 5 bps', showarrow: false, font: {{ size: 9, color: '#c9a84c' }}, xanchor: 'left', xshift: 4 }},
        {{ x: 14, y: 0.98, xref: 'x', yref: 'paper', text: 'India STT 14 bps', showarrow: false, font: {{ size: 9, color: '#4b7bec' }}, xanchor: 'left', xshift: 4 }},
        {{ x: 0.99, y: DATA.friction.spy_cagr_pct, xref: 'paper', yref: 'y', text: 'SPY (' + DATA.friction.spy_cagr_pct + '%)', showarrow: false, font: {{ size: 9, color: '#888' }}, xanchor: 'right', yanchor: 'bottom' }},
        {{ x: 0.99, y: DATA.friction.nifty_cagr_pct, xref: 'paper', yref: 'y', text: 'NIFTYBEES (' + DATA.friction.nifty_cagr_pct + '%)', showarrow: false, font: {{ size: 9, color: '#777' }}, xanchor: 'right', yanchor: 'top' }}
      ]
    }}, CFG);

    // 4. Microstructure Evidence (Interactive Switch: Fear Regimes vs Overnight Gap)
    const vixLabels = DATA.microstructure.vix_regimes.labels;
    const gapLabels = DATA.microstructure.overnight_gap_1d.labels;
    Plotly.newPlot('chart_micro', [
      {{ x: vixLabels, y: DATA.microstructure.vix_regimes.nifty_lmw_bps, name: 'India Nifty 50 (T+1 Open LMW)', type: 'bar', marker: {{ color: '#4b7bec' }}, text: DATA.microstructure.vix_regimes.nifty_lmw_bps.map(v => (v>=0?'+':'')+v.toFixed(1)+' bps'), textposition: 'outside', textfont: {{ color: '#aaa', size: 10 }} }},
      {{ x: vixLabels, y: DATA.microstructure.vix_regimes.sp500_lmw_bps, name: 'US S&P 500 (T+1 Open LMW)', type: 'bar', marker: {{ color: '#c9a84c' }}, text: DATA.microstructure.vix_regimes.sp500_lmw_bps.map(v => (v>=0?'+':'')+v.toFixed(1)+' bps'), textposition: 'outside', textfont: {{ color: '#aaa', size: 10 }} }}
    ], {{
      ...BASE,
      barmode: 'group',
      margin: {{ t: 54, r: 16, b: 40, l: 52 }},
      yaxis: {{ ...BASE.yaxis, title: {{ text: 'Mean Reversal Spread (bps)', font: {{ color: '#666', size: 11 }} }}, ticksuffix: ' bps', zeroline: true, zerolinecolor: '#333', range: [-35, 105] }},
      updatemenus: [{{
        type: 'buttons',
        direction: 'right',
        active: 0,
        x: 0.0, y: 1.24,
        bgcolor: '#141414', bordercolor: '#333', font: {{ color: '#ccc', size: 10 }},
        buttons: [
          {{
            label: 'VIX Fear Regimes (5d/10d)',
            method: 'update',
            args: [
              {{
                x: [vixLabels, vixLabels],
                y: [DATA.microstructure.vix_regimes.nifty_lmw_bps, DATA.microstructure.vix_regimes.sp500_lmw_bps],
                name: ['India Nifty 50 (T+1 Open LMW)', 'US S&P 500 (T+1 Open LMW)'],
                text: [
                  DATA.microstructure.vix_regimes.nifty_lmw_bps.map(v => (v>=0?'+':'')+v.toFixed(1)+' bps'),
                  DATA.microstructure.vix_regimes.sp500_lmw_bps.map(v => (v>=0?'+':'')+v.toFixed(1)+' bps')
                ]
              }},
              {{ 'yaxis.range': [-35, 105] }}
            ]
          }},
          {{
            label: '1-Day Overnight Gap Trap',
            method: 'update',
            args: [
              {{
                x: [gapLabels, gapLabels],
                y: [DATA.microstructure.overnight_gap_1d.close_to_close_bps, DATA.microstructure.overnight_gap_1d.next_open_bps],
                name: ['Close-to-Close (Theoretical)', 'T+1 Open (Tradeable)'],
                text: [
                  DATA.microstructure.overnight_gap_1d.close_to_close_bps.map(v => (v>=0?'+':'')+v.toFixed(1)+' bps'),
                  DATA.microstructure.overnight_gap_1d.next_open_bps.map(v => (v>=0?'+':'')+v.toFixed(1)+' bps')
                ]
              }},
              {{ 'yaxis.range': [-20, 14] }}
            ]
          }}
        ]
      }}]
    }}, CFG);

    // 5. Underwater Drawdowns (U.S. S&P 500: Q3 TCCM vs 50/50 Blend)
    Plotly.newPlot('chart_dd', [
      {{ x: DATA.us.dates, y: DATA.us.dd_tccm, name: 'Q3 TCCM (-24.8% max)', mode: 'lines', line: {{ color: '#4b7bec', width: 1.5 }}, fill: 'tozeroy', fillcolor: 'rgba(75,123,236,0.08)', hovertemplate: '%{{y:.1f}}%' }},
      {{ x: DATA.us.dates, y: DATA.us.dd_blend, name: '50/50 Blend (-19.8% max)', mode: 'lines', line: {{ color: '#c9a84c', width: 2.0 }}, fill: 'tozeroy', fillcolor: 'rgba(201,168,76,0.12)', hovertemplate: '%{{y:.1f}}%' }},
      {{ x: DATA.us.dates, y: DATA.us.dd_bench, name: 'SPY (-23.9% max)', mode: 'lines', line: {{ color: '#666', width: 1.2, dash: 'dot' }}, hovertemplate: '%{{y:.1f}}%' }}
    ], {{
      ...BASE,
      yaxis: {{ ...BASE.yaxis, ticksuffix: '%' }}
    }}, CFG);

    // 6. Live Forward Paper-Test (Jul 30 - Nov 14, 2026)
    Plotly.newPlot('chart_live', [
      {{ x: DATA.live.dates, y: DATA.live.combined, name: '50/50 Combined (+' + DATA.live.combined_total_pct + '%)', mode: 'lines', line: {{ color: '#c9a84c', width: 2.4 }}, hovertemplate: '%{{y:.2f}}' }},
      {{ x: DATA.live.dates, y: DATA.live.sp500, name: 'S&P 500 TCCM (+' + DATA.live.sp500_total_pct + '%)', mode: 'lines', line: {{ color: '#27ae60', width: 1.6 }}, hovertemplate: '%{{y:.2f}}' }},
      {{ x: DATA.live.dates, y: DATA.live.nifty, name: 'Nifty 50 TCCM (+' + DATA.live.nifty_total_pct + '%)', mode: 'lines', line: {{ color: '#4b7bec', width: 1.6 }}, hovertemplate: '%{{y:.2f}}' }}
    ], {{
      ...BASE,
      shapes: [{{ type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: 100, y1: 100, line: {{ color: '#333', width: 1, dash: 'dash' }} }}]
    }}, CFG);
    </script>"""


def build_index_html(chart_data: dict) -> str:
    plotly_js = build_plotly_js(chart_data)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Shivalik Research</title>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}

        body {{
            font-family: 'Georgia', serif;
            background-color: #0a0a0a;
            color: #e8e8e8;
            padding-bottom: 60px;
        }}

        /* TOP NAVIGATION */
        nav {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 24px 60px;
            border-bottom: 1px solid #222;
        }}

        .logo {{
            font-size: 20px;
            font-weight: bold;
            letter-spacing: 3px;
            color: #c9a84c;
            text-decoration: none;
        }}

        .nav-links a {{
            color: #999;
            text-decoration: none;
            margin-left: 36px;
            font-size: 13px;
            letter-spacing: 1.5px;
            text-transform: uppercase;
            font-family: 'Arial', sans-serif;
        }}

        .nav-links a:hover {{
            color: #c9a84c;
        }}

        /* HERO SECTION */
        .hero {{
            padding: 110px 60px 75px;
            max-width: 920px;
        }}

        .hero-tag {{
            font-size: 11px;
            letter-spacing: 3px;
            text-transform: uppercase;
            color: #c9a84c;
            font-family: 'Arial', sans-serif;
            margin-bottom: 24px;
        }}

        .hero h1 {{
            font-size: 52px;
            font-weight: normal;
            line-height: 1.2;
            color: #ffffff;
            margin-bottom: 24px;
        }}

        .hero p {{
            font-size: 18px;
            color: #888;
            line-height: 1.8;
            max-width: 650px;
        }}

        /* DIVIDER */
        .divider {{
            border: none;
            border-top: 1px solid #222;
            margin: 0 60px;
        }}

        /* STATS SECTION */
        .stats {{
            display: flex;
            flex-wrap: wrap;
            padding: 60px;
            gap: 64px;
        }}

        .stat-item {{
            display: flex;
            flex-direction: column;
            gap: 8px;
            min-width: 210px;
        }}

        .stat-label {{
            font-size: 11px;
            letter-spacing: 2px;
            text-transform: uppercase;
            color: #666;
            font-family: 'Arial', sans-serif;
        }}

        .stat-value {{
            font-size: 36px;
            color: #c9a84c;
        }}

        .stat-value.negative {{
            color: #c0392b;
        }}

        .stat-value.positive {{
            color: #27ae60;
        }}

        .stat-sub {{
            font-size: 12px;
            color: #666;
            font-family: 'Arial', sans-serif;
        }}

        /* SECTIONS */
        .section {{
            padding: 80px 60px;
            border-top: 1px solid #222;
        }}

        .section-tag {{
            font-size: 11px;
            letter-spacing: 3px;
            text-transform: uppercase;
            color: #c9a84c;
            font-family: 'Arial', sans-serif;
            margin-bottom: 40px;
        }}

        /* LETTER / RESEARCH CARDS */
        .letter-card {{
            border: 1px solid #222;
            padding: 36px 40px;
            max-width: 780px;
            margin-bottom: 24px;
            transition: border-color 0.3s;
        }}

        .letter-card:hover {{
            border-color: #c9a84c;
        }}

        .letter-date {{
            font-size: 11px;
            letter-spacing: 2px;
            text-transform: uppercase;
            color: #666;
            font-family: 'Arial', sans-serif;
            margin-bottom: 14px;
        }}

        .letter-title {{
            font-size: 22px;
            color: #ffffff;
            margin-bottom: 12px;
        }}

        .letter-excerpt {{
            font-size: 15px;
            color: #888;
            line-height: 1.75;
            margin-bottom: 20px;
        }}

        .letter-link {{
            font-size: 11px;
            letter-spacing: 2px;
            text-transform: uppercase;
            color: #c9a84c;
            text-decoration: none;
            font-family: 'Arial', sans-serif;
        }}

        /* CHARTS CONTAINER */
        .chart-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 40px;
            margin-bottom: 56px;
        }}

        .chart-container {{
            border: 1px solid #181818;
            background-color: #0c0c0c;
            padding: 24px 24px 12px;
        }}

        .chart-title {{
            font-size: 17px;
            color: #ffffff;
            margin-bottom: 8px;
            font-weight: normal;
        }}

        .chart-desc {{
            font-size: 13px;
            color: #777;
            margin-bottom: 16px;
            font-family: 'Arial', sans-serif;
            line-height: 1.5;
        }}

        /* PHILOSOPHY SECTION */
        .philosophy-text {{
            font-size: 22px;
            line-height: 1.9;
            color: #888;
            max-width: 740px;
        }}

        .philosophy-text span {{
            color: #ffffff;
        }}

        /* FOOTER */
        footer {{
            padding: 40px 60px;
            border-top: 1px solid #222;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 32px;
        }}

        .footer-logo {{
            font-size: 14px;
            letter-spacing: 3px;
            color: #555;
        }}

        .footer-disclaimer {{
            font-size: 11px;
            color: #555;
            font-family: 'Arial', sans-serif;
            max-width: 560px;
            text-align: right;
            line-height: 1.65;
        }}

        @media (max-width: 900px) {{
            nav, .hero, .stats, .section, footer {{
                padding-left: 24px;
                padding-right: 24px;
            }}
            .divider {{
                margin: 0 24px;
            }}
            .hero h1 {{
                font-size: 36px;
            }}
            .chart-grid {{
                grid-template-columns: 1fr;
            }}
            footer {{
                flex-direction: column;
                align-items: flex-start;
            }}
            .footer-disclaimer {{
                text-align: left;
            }}
            .nav-links a {{
                margin-left: 16px;
                font-size: 11px;
            }}
        }}
    </style>
</head>
<body>

    <!-- NAVIGATION -->
    <nav>
        <a href="index.html" class="logo">SHIVALIK RESEARCH</a>
        <div class="nav-links">
            <a href="#performance">Results</a>
            <a href="#chart">Analytics</a>
            <a href="#papers">Papers</a>
            <a href="#philosophy">Philosophy</a>
            <a href="{GITHUB_REPO_URL}" target="_blank">GitHub</a>
        </div>
    </nav>

    <!-- HERO -->
    <section class="hero">
        <div class="hero-tag">Independent Quantitative Research</div>
        <h1>Discipline over instinct.<br>Data over opinion.</h1>
        <p>Shivalik Research is a student-led empirical finance project based at the foothills of the Shivalik range, Panchkula. We test asset-pricing theories against real-world frictions, taxes, and biases — and publish our methods and failures in full.</p>
    </section>

    <hr class="divider">

    <!-- STATS -->
    <div class="stats" id="performance">
        <div class="stat-item">
            <span class="stat-label">U.S. Multi-Horizon Blend</span>
            <span class="stat-value positive">+15.86%/yr</span>
            <span class="stat-sub">ExSharpe 0.80 · Q3 TCCM + Q4 MR vs SPY 14.20%</span>
        </div>
        <div class="stat-item">
            <span class="stat-label">India Post-Tax Verdict</span>
            <span class="stat-value negative">10.92% vs 11.78%</span>
            <span class="stat-sub">14 bps STT + 20% STCG erases 17.38% gross edge</span>
        </div>
        <div class="stat-item">
            <span class="stat-label">Q3 Live Paper-Test</span>
            <span class="stat-value positive">+{chart_data['live']['combined_total_pct']:.2f}%</span>
            <span class="stat-sub">Jul 30 – Nov 14, 2026 · 72 sessions (50/50)</span>
        </div>
    </div>

    <hr class="divider">

    <!-- CHARTS -->
    <section class="section" id="chart">
        <div class="section-tag">Q4 Comparative Empirical Analytics (2016–2026)</div>

        <div class="chart-grid">
            <div class="chart-container">
                <h3 class="chart-title">U.S. S&amp;P 500 — 11-Year Equity Growth ($100)</h3>
                <p class="chart-desc">T+1 Open net curves (5 bps one-way cost). Q4 MR_VIX_Cond earns +16.01%/yr standalone (+16.32%/yr with T-bills on idle cash); 50/50 Blend earns +15.86%/yr and lifts Excess Sharpe (0.62 → 0.80) vs. SPY (+14.20%/yr).</p>
                <div id="chart_us" style="height:370px;"></div>
            </div>
            <div class="chart-container">
                <h3 class="chart-title">India Nifty 50 — 11-Year Equity Growth (₹100)</h3>
                <p class="chart-desc">Pre-tax net curves after 14 bps statutory NSE STT &amp; slippage (+13.68%/yr MR_XS_K10 vs. +12.24%/yr NIFTYBEES and +10.78%/yr 50/50 Blend). Post-20% STCG tax flips MR_XS_K10 to +10.92%/yr vs. +11.78%/yr passive LTCG.</p>
                <div id="chart_india" style="height:370px;"></div>
            </div>
        </div>

        <div class="chart-grid">
            <div class="chart-container">
                <h3 class="chart-title">The Friction &amp; Tax Wall (0–30 bps Break-Even)</h3>
                <p class="chart-desc">Pre-tax net CAGR across one-way transaction costs vs. passive benchmarks. Imposing India's 14 bps STT &amp; 20% STCG flips active reversal from beating to lagging indexing.</p>
                <div id="chart_friction" style="height:370px;"></div>
            </div>
            <div class="chart-container">
                <h3 class="chart-title">Microstructure Tests: VIX Regimes &amp; Overnight Gaps</h3>
                <p class="chart-desc">Newey-West empirical tests (T+1 Open). Short-horizon reversal concentrates in high-fear states (High VIX p&lt;0.001 India, p=0.05 US); 1-day open execution erases overnight gaps.</p>
                <div id="chart_micro" style="height:370px;"></div>
            </div>
        </div>

        <div class="chart-grid" style="margin-bottom:0;">
            <div class="chart-container">
                <h3 class="chart-title">Drawdown Protection: Q3 Momentum vs. 50/50 Blend</h3>
                <p class="chart-desc">U.S. underwater drawdown profile. Uncorrelated excess-over-SPY returns (r = -0.133) reduce peak-to-trough drawdown from -24.8% to -19.8%.</p>
                <div id="chart_dd" style="height:340px;"></div>
            </div>
            <div class="chart-container">
                <h3 class="chart-title">Q3 Live Forward Paper-Test (Jul–Nov 2026)</h3>
                <p class="chart-desc">72-day autonomous paper-tracking log from the deployed TCCM momentum engine prior to pausing daily automation in November 2026.</p>
                <div id="chart_live" style="height:340px;"></div>
            </div>
        </div>
    </section>

    <!-- RESEARCH PAPERS & ARCHIVE NOTES -->
    <section class="section" id="papers">
        <div class="section-tag">Research Papers &amp; Notes</div>

        <div class="letter-card">
            <div class="letter-date">Q4 2026 · Upcoming Research Paper (Data &amp; Code Complete)</div>
            <div class="letter-title">Liquidity Shocks, Turnover Regimes, and Regulatory Friction: S&amp;P 500 vs. Nifty 50</div>
            <div class="letter-excerpt">
                An 11-year (2016–2026) point-in-time empirical test of short-horizon residual mean reversion, Ornstein-Uhlenbeck half-lives (~5.3–5.5 days), overnight-gap decay, VIX regime dependence, IIMA/Ken French 4-factor regressions, and Indian STT/STCG friction limits. Full open-source scripts are live on GitHub; LaTeX manuscript drafting in progress.
            </div>
            <a href="{GITHUB_REPO_URL}" target="_blank" class="letter-link">Inspect Code &amp; Data on GitHub →</a>
        </div>

        <div class="letter-card">
            <div class="letter-date">September 2026 · Q3 Research Paper</div>
            <div class="letter-title">Tri-Factor Composite Momentum: Empirical Evidence</div>
            <div class="letter-excerpt">
                Full academic formulation, survivorship-bias correction, Fama-French regression analysis, regime decomposition, and walk-forward validation for the TCCM framework across NSE Nifty 50 and NYSE S&amp;P 500 universes.
            </div>
            <a href="q3-research.html" class="letter-link">Read Research Paper →</a>
        </div>

        <div class="letter-card">
            <div class="letter-date">September 2026 · Q3 Research Note (Archive)</div>
            <div class="letter-title">Q3 2026 — The True Cost of Turnover</div>
            <div class="letter-excerpt">
                How our initial 400% momentum backtest collapsed under survivorship-bias and friction corrections, and why publishing honest negative net alpha matters more than marketing curves.
            </div>
            <a href="q3-2026.html" class="letter-link">Read Note →</a>
        </div>

        <div class="letter-card" style="opacity: 0.72;">
            <div class="letter-date">June 2026 · Inception Note (Archive)</div>
            <div class="letter-title">Q2 2026 — Origins of the Project</div>
            <div class="letter-excerpt">
                Our initial 6-month Nifty 50 moving-average crossover study and the commitment to publishing our hypotheses, datasets, and mistakes openly.
            </div>
            <a href="q2-2026.html" class="letter-link">Read Note →</a>
        </div>
    </section>

    <!-- PHILOSOPHY -->
    <section class="section" id="philosophy">
        <div class="section-tag">Research Philosophy</div>
        <p class="philosophy-text">
            <span>Most retail backtests mistake frictionless simulations for alpha.</span> We treat finance like an empirical science. Markets trend, mean-revert, and punish hidden costs. <span>Research that only publishes its wins is not research — it is marketing.</span> We publish everything: the null results, the tax drag, the data gaps, and the code. <span>Complexity must be earned.</span>
        </p>
    </section>

    <!-- FOOTER -->
    <footer>
        <div class="footer-logo">SHIVALIK RESEARCH</div>
        <div class="footer-disclaimer">
            Shivalik Research (formerly titled Shivalik Capital during Q2–Q3 2026) is an independent student quantitative finance research project by Soren in Panchkula, Haryana. No external capital is managed, and nothing here is investment advice; all results reflect simulated research backtests or paper logs for educational transparency only.
        </div>
    </footer>

{plotly_js}
</body>
</html>
"""


def build_standalone_charts_html(chart_data: dict) -> str:
    """Standalone dark-themed chart suite inside `shivalik_v2/charts/q4_analytics.html`."""
    plotly_js = build_plotly_js(chart_data)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Shivalik Research — Q4 Empirical Analytics</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{ font-family: 'Georgia', serif; background: #0a0a0a; color: #e8e8e8; padding: 48px 5%; }}
    .hdr {{ margin-bottom: 40px; border-bottom: 1px solid #222; padding-bottom: 24px; }}
    .tag {{ font-family: 'Arial', sans-serif; font-size: 11px; letter-spacing: 3px; text-transform: uppercase; color: #c9a84c; margin-bottom: 10px; }}
    h1 {{ font-size: 32px; font-weight: normal; color: #fff; margin-bottom: 8px; }}
    p.sub {{ font-family: 'Arial', sans-serif; font-size: 14px; color: #888; }}
    .chart-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 32px; margin-bottom: 36px; }}
    .chart-container {{ border: 1px solid #181818; background: #0c0c0c; padding: 22px 22px 10px; }}
    .chart-title {{ font-size: 17px; color: #fff; margin-bottom: 6px; font-weight: normal; }}
    .chart-desc {{ font-family: 'Arial', sans-serif; font-size: 12px; color: #777; margin-bottom: 14px; line-height: 1.5; }}
    @media (max-width: 900px) {{ .chart-grid {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <div class="hdr">
    <div class="tag">Shivalik Research · V3 (Q4) Empirical Dashboard</div>
    <h1>Short-Horizon Mean Reversion &amp; Multi-Regime Comparison (2016–2026)</h1>
    <p class="sub">Strictly point-in-time constituent universes, T+1 Open execution, IIMA India &amp; Ken French US 4-factor benchmarks.</p>
  </div>
  <div class="chart-grid">
    <div class="chart-container"><h3 class="chart-title">U.S. S&amp;P 500 — 11-Year Equity Growth ($100)</h3><p class="chart-desc">Net of 5 bps one-way slippage.</p><div id="chart_us" style="height:360px;"></div></div>
    <div class="chart-container"><h3 class="chart-title">India Nifty 50 — 11-Year Equity Growth (₹100)</h3><p class="chart-desc">Pre-tax net of 14 bps statutory NSE STT &amp; fees.</p><div id="chart_india" style="height:360px;"></div></div>
  </div>
  <div class="chart-grid">
    <div class="chart-container"><h3 class="chart-title">Friction &amp; Tax Break-Even (0–30 bps)</h3><p class="chart-desc">Net CAGR decay as transaction costs rise.</p><div id="chart_friction" style="height:360px;"></div></div>
    <div class="chart-container"><h3 class="chart-title">Microstructure Tests: VIX Regimes &amp; Overnight Gaps</h3><p class="chart-desc">Toggle button switches between VIX conditioning and 1-day overnight gap trap.</p><div id="chart_micro" style="height:360px;"></div></div>
  </div>
  <div class="chart-grid">
    <div class="chart-container"><h3 class="chart-title">Underwater Drawdowns (U.S. S&amp;P 500)</h3><p class="chart-desc">Q3 Momentum vs. 50/50 Multi-Horizon Blend.</p><div id="chart_dd" style="height:330px;"></div></div>
    <div class="chart-container"><h3 class="chart-title">Live Forward Paper-Test (Jul–Nov 2026)</h3><p class="chart-desc">72 trading days from live_tracking.json.</p><div id="chart_live" style="height:330px;"></div></div>
  </div>
{plotly_js}
</body>
</html>
"""


def update_subpages_and_readme(website_dir: str) -> None:
    """Fix broken links/titles on subpages and rebrand shell masthead/footer to Shivalik Research."""
    archive_note = (
        '<p style="font-family: Arial, sans-serif; font-size: 12px; color: #888; '
        'border-left: 2px solid #c9a84c; padding: 10px 14px; margin-bottom: 28px; background: #111;">'
        '<em>Archive Note: Originally published under our former project name "Shivalik Capital" during Q2–Q3 2026; '
        'renamed <strong>Shivalik Research</strong> in Q4 2026 to reflect a strictly non-commercial, student academic research focus.</em></p>'
    )

    clean_nav = f"""    <nav>
        <a href="index.html" class="logo">SHIVALIK RESEARCH</a>
        <div class="nav-links">
            <a href="index.html#performance">Results</a>
            <a href="index.html#chart">Analytics</a>
            <a href="index.html#papers">Papers</a>
            <a href="index.html#philosophy">Philosophy</a>
            <a href="{GITHUB_REPO_URL}" target="_blank">GitHub</a>
        </div>
    </nav>"""

    clean_disclaimer = (
        "Shivalik Research (formerly Shivalik Capital) is an independent student quantitative finance research project "
        "by Soren in Panchkula, Haryana. No external capital is managed and nothing presented is investment advice; "
        "all results reflect simulated research backtests for educational transparency only."
    )

    configs = [
        ("q2-2026.html", "Q2 2026 Inception Note — Shivalik Research", "June 2026 · Panchkula, Haryana"),
        ("q3-2026.html", "Q3 2026 Research Note — Shivalik Research", "September 2026 · Panchkula, Haryana"),
        ("q3-research.html", "Tri-Factor Composite Momentum — Shivalik Research", "September 2026 · Panchkula, Haryana"),
    ]

    for fname, page_title, sig_line in configs:
        path = os.path.join(website_dir, fname)
        with open(path, "r") as f:
            html = f.read()

        # Fix title
        html = re.sub(r"<title>.*?</title>", f"<title>{page_title}</title>", html)
        # Fix nav block cleanly
        html = re.sub(r"\s*<nav>.*?</nav>", "\n" + clean_nav, html, flags=re.DOTALL)
        # Fix back link
        html = html.replace('href="../index.html#letters"', 'href="index.html#papers"')
        # Fix signature affiliation & date
        html = re.sub(
            r'<div class="signature">.*?</div>',
            f'<div class="signature">\n            <p class="name">Soren</p>\n            <p>Founder, Shivalik Research<br>{sig_line}</p>\n        </div>',
            html,
            flags=re.DOTALL,
        )
        # Fix disclaimer
        html = re.sub(
            r'<div class="disclaimer">.*?</div>',
            f'<div class="disclaimer">\n            {clean_disclaimer}\n        </div>',
            html,
            flags=re.DOTALL,
        )
        # Insert archive note once at start of letter-body
        if "Archive Note:" not in html:
            html = html.replace('<div class="letter-body">', f'<div class="letter-body">\n{archive_note}', 1)

        with open(path, "w") as f:
            f.write(html)

    readme_content = f"""# Shivalik Research

🌐 https://shivalik-capital.github.io/

*(Formerly titled Shivalik Capital during Q2–Q3 2026; renamed **Shivalik Research** in Q4 2026 to emphasize strictly non-commercial, academic quantitative finance research.)*

**Independent quantitative finance research, market microstructure diagnostics, and bias-corrected empirical testing.**

Shivalik Research is a student-led empirical finance project based in Panchkula, Haryana. No external capital is managed. Every model, assumption, tax/cost wedge, and negative result is published openly alongside reproducible Python code.

---

## Research Archive

- **Q4 2026 (Code & Analytics Live · LaTeX Manuscript In Progress):** *Liquidity Shocks, Turnover Regimes, and Regulatory Friction: Testing Short-Horizon Residual Reversal Across India (NSE Nifty 50) and the U.S. (S&P 500)*
- [Q3 2026 Research Paper — Tri-Factor Composite Momentum](q3-research.html)
- [Q3 2026 Research Note — The True Cost of Turnover](q3-2026.html)
- [Q2 2026 Inception Note](q2-2026.html)

---

## Engine Repository

All data loaders, point-in-time constituent histories, daily $T+1$ Open backtests, and IIMA / Ken French 4-factor regression suites live in [shivalik-capital-engine]({GITHUB_REPO_URL}).

---

## Disclaimer

All content on this site is for academic research and educational transparency only. No real money or external client capital is managed, and nothing published here constitutes financial or investment advice.
"""
    with open(os.path.join(website_dir, "README.md"), "w") as f:
        f.write(readme_content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render Q4 Plotly reports and website HTML.")
    parser.add_argument("--website-dir", default=DEFAULT_WEBSITE_DIR, help="Path to cloned GitHub Pages repo.")
    args = parser.parse_args()

    with open(CHART_JSON) as f:
        cdata = json.load(f)

    standalone_path = os.path.join(ROOT, "charts", "q4_analytics.html")
    with open(standalone_path, "w") as f:
        f.write(build_standalone_charts_html(cdata))

    if args.website_dir and os.path.isdir(args.website_dir):
        index_path = os.path.join(args.website_dir, "index.html")
        with open(index_path, "w") as f:
            f.write(build_index_html(cdata))
        update_subpages_and_readme(args.website_dir)
        print("Successfully updated charts/q4_analytics.html and website files!")
    else:
        print("Successfully updated charts/q4_analytics.html (website dir skipped).")
