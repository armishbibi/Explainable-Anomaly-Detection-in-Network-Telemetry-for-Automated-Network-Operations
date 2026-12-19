import html as html_lib
import tempfile
import textwrap
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lab.extract_and_evaluate import extract_cic_flows, parse_pcap_packets
from predict import MODEL_FILES
from protocol_rules import generate_operator_alert
from xai_explainer import ProtocolXAIExplainer

st.set_page_config(
    page_title="Protocol-Aware Network Anomaly XAI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Design tokens
# ----------------------------------------------------------------------------
BG = "#0B1120"
PANEL = "#0F172A"
CARD = "#131C31"
BORDER = "#24324D"
TEXT = "#E2E8F0"
WHITE = "#F8FAFC"
MUTED = "#94A3B8"
GREEN = "#10B981"
RED = "#EF4444"
CYAN = "#38BDF8"
AMBER = "#F59E0B"
MONO = "ui-monospace, 'Cascadia Code', Consolas, 'Courier New', monospace"
SANS = "'Segoe UI', system-ui, -apple-system, Roboto, Helvetica, Arial, sans-serif"

# ----------------------------------------------------------------------------
# Streamlit version handling (width="stretch" vs use_container_width)
# ----------------------------------------------------------------------------
def _ver(v: str) -> tuple:
    parts = []
    for p in v.split(".")[:2]:
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


_ST_VER = _ver(st.__version__)
WIDE = {"width": "stretch"} if _ST_VER >= (1, 50) else {"use_container_width": True}
WIDE_IMG = {"width": "stretch"} if _ST_VER >= (1, 52) else {"use_container_width": True}

# ----------------------------------------------------------------------------
# Static configuration (file locations + glossary; no data is hardcoded)
# ----------------------------------------------------------------------------
LAB_CAPTURES = {
    "Normal HTTP": Path("lab/pcaps/normal_browsing.pcap"),
    "iPerf Bulk Transfer": Path("lab/pcaps/iperf_transfer.pcap"),
    "Nmap Port Scan": Path("lab/pcaps/nmap_scan.pcap"),
    "hping3 SYN Flood": Path("lab/pcaps/hping3_synflood.pcap"),
}

MODEL_LABELS = {
    "xgboost_lab_adapted": "XGBoost · Lab-Adapted (recommended)",
    "xgboost": "XGBoost · CIC-IDS2017",
    "random_forest": "Random Forest · CIC-IDS2017",
}

GROUP_INFO = {
    "TCP Flags & Handshake": "TCP control flags (SYN, ACK, RST, FIN, PSH...). Shows how connections are opened, held and torn down.",
    "Flow Timing & IAT": "Flow duration and inter-arrival times between packets. Shows how regular or compressed the timing is.",
    "Active & Idle Bursts": "Lengths of active and idle periods. Shows bursty versus steady transmission.",
    "Port & Header Structure": "Destination port, header lengths, initial window and minimum segment size. Shows which service is targeted and how packets are framed.",
    "Packet Size & Payload": "Packet and segment length statistics. Shows payload size and uniformity.",
    "Traffic Volume & Rate": "Packet and byte counts and rates. Shows overall volume and throughput of the flow.",
}

LAB_EVAL = Path("results/metrics/lab_evaluation.csv")
XAI_EVAL = Path("results/xai_evaluation_metrics.csv")
CIC_CMP = Path("results/metrics/cicids2017_model_comparison.csv")
UNSW_CMP = Path("results/metrics/unsw_model_comparison.csv")
CM_FIG = Path("results/figures/lab_confusion_matrices.png")


# ----------------------------------------------------------------------------
# Small HTML helpers
# ----------------------------------------------------------------------------
def H(s: str) -> str:
    """Collapse an HTML snippet to one line so Markdown never treats it as a code block."""
    return "".join(line.strip() for line in s.strip().splitlines())


def esc(x) -> str:
    return html_lib.escape(str(x))


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def md(html_str: str) -> None:
    st.markdown(H(html_str), unsafe_allow_html=True)


def section(title: str, sub: str = "") -> None:
    md(f'<div class="sh"><span></span>{esc(title)}<em>{esc(sub)}</em></div>')


def kpi(label: str, value: str, sub: str, color: str = CYAN) -> str:
    return H(
        f'<div class="kpi" style="--c:{color}">'
        f'<div class="kpi-l">{esc(label)}</div>'
        f'<div class="kpi-v">{esc(value)}</div>'
        f'<div class="kpi-s" style="color:{color}">{esc(sub)}</div>'
        f"</div>"
    )


CSS = """
<style>
.stApp{background:#0B1120;}
.block-container{padding-top:1.3rem;padding-bottom:3rem;max-width:1500px;}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu{visibility:hidden;}
footer{visibility:hidden;}
section[data-testid="stSidebar"]{background:#0F172A;border-right:1px solid #24324D;}
div[data-testid="stVerticalBlockBorderWrapper"]{background:#131C31;border:1px solid #24324D !important;border-radius:12px;}
button[data-baseweb="tab"]{font-weight:600;font-size:.95rem;}
.hero{background:linear-gradient(135deg,#131C31 0%,#0F172A 100%);border:1px solid #24324D;border-radius:14px;padding:18px 22px;margin-bottom:14px;}
.hero-top{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap;}
.eyebrow{color:#38BDF8;font-size:.72rem;letter-spacing:.16em;font-weight:700;}
.title{color:#F8FAFC;font-size:1.65rem;font-weight:700;line-height:1.25;margin:3px 0 2px 0;}
.subtitle{color:#94A3B8;font-size:.9rem;}
.meta{display:flex;gap:8px;flex-wrap:wrap;}
.meta div{background:#0B1120;border:1px solid #24324D;border-radius:8px;padding:6px 12px;font-size:.78rem;color:#94A3B8;}
.meta b{color:#F8FAFC;font-family:ui-monospace,Consolas,monospace;font-weight:600;margin-left:4px;}
.pipe{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-top:16px;}
.pstep{background:#0B1120;border:1px solid #24324D;border-radius:999px;padding:6px 14px;font-size:.8rem;color:#E2E8F0;}
.pstep b{color:#94A3B8;font-family:ui-monospace,Consolas,monospace;margin-right:6px;}
.pstep.hot{border-color:#38BDF8;color:#F8FAFC;}
.pstep.hot b{color:#38BDF8;}
.parrow{color:#475569;font-size:1rem;}
.banner{border-radius:12px;padding:15px 22px;margin:0 0 16px 0;display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;}
.banner .t{font-weight:800;letter-spacing:.07em;font-size:1.2rem;}
.banner .s{font-size:.85rem;opacity:.85;font-family:ui-monospace,Consolas,monospace;}
.banner.ok{background:rgba(16,185,129,.12);border:1px solid #10B981;color:#10B981;}
.banner.bad{background:rgba(239,68,68,.13);border:1px solid #EF4444;color:#EF4444;}
.banner.idle{background:rgba(56,189,248,.10);border:1px solid #38BDF8;color:#38BDF8;}
.banner.warn{background:rgba(245,158,11,.12);border:1px solid #F59E0B;color:#F59E0B;}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;background:currentColor;margin-right:12px;animation:pulse 1.4s infinite;}
@keyframes pulse{0%{opacity:1}50%{opacity:.25}100%{opacity:1}}
.kpi{background:#131C31;border:1px solid #24324D;border-top:3px solid var(--c);border-radius:12px;padding:14px 16px;height:100%;}
.kpi-l{color:#94A3B8;font-size:.7rem;letter-spacing:.12em;text-transform:uppercase;font-weight:700;}
.kpi-v{color:#F8FAFC;font-family:ui-monospace,Consolas,monospace;font-size:1.85rem;font-weight:700;margin:4px 0 2px 0;line-height:1.15;}
.kpi-s{font-size:.78rem;font-family:ui-monospace,Consolas,monospace;}
.sh{display:flex;align-items:center;gap:10px;color:#F8FAFC;font-size:1.02rem;font-weight:700;margin:20px 0 10px 0;}
.sh span{width:4px;height:18px;background:#38BDF8;border-radius:2px;display:inline-block;}
.sh em{color:#94A3B8;font-style:normal;font-weight:400;font-size:.82rem;margin-left:4px;}
.ct{color:#94A3B8;font-size:.72rem;letter-spacing:.12em;text-transform:uppercase;font-weight:700;margin-bottom:2px;}
.badge-row{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:4px;}
.badge{display:inline-block;padding:6px 20px;border-radius:8px;font-weight:800;letter-spacing:.14em;font-size:1.05rem;font-family:ui-monospace,Consolas,monospace;}
.badge.atk{background:rgba(239,68,68,.15);color:#EF4444;border:1px solid #EF4444;}
.badge.ben{background:rgba(16,185,129,.15);color:#10B981;border:1px solid #10B981;}
.cls{color:#F8FAFC;font-weight:600;font-size:1rem;}
.cls i{color:#94A3B8;font-style:normal;font-weight:400;font-size:.8rem;margin-right:6px;}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:2px 0 14px 0;}
.chip{background:#0B1120;border:1px solid #24324D;border-radius:8px;padding:6px 12px;}
.chip span{display:block;font-size:.62rem;color:#94A3B8;letter-spacing:.1em;}
.chip b{font-family:ui-monospace,Consolas,monospace;color:#F8FAFC;font-size:1rem;}
.callout{background:#0B1120;border:1px solid #24324D;border-left:4px solid var(--c);border-radius:10px;padding:11px 14px;margin-bottom:12px;}
.callout .l{color:var(--c);font-size:.68rem;letter-spacing:.14em;font-weight:800;}
.callout .g{color:#F8FAFC;font-size:1.05rem;font-weight:700;margin-top:2px;}
.callout .g code{color:var(--c);background:transparent;font-size:.95rem;margin-left:8px;}
.callout .d{color:#94A3B8;font-size:.8rem;margin-top:2px;}
.lbl{color:#94A3B8;font-size:.68rem;letter-spacing:.14em;font-weight:700;margin:2px 0 5px 0;text-transform:uppercase;}
.box{background:#0B1120;border:1px solid #24324D;border-radius:10px;padding:12px 14px;color:#E2E8F0;line-height:1.55;font-size:.9rem;margin-bottom:12px;}
.box .mut{color:#94A3B8;font-size:.82rem;margin-top:6px;}
.action{border:1px solid var(--c);border-radius:10px;padding:12px 14px;color:#F8FAFC;line-height:1.5;font-size:.93rem;font-weight:500;}
.axis{display:flex;justify-content:center;gap:14px;font-size:.78rem;font-weight:700;letter-spacing:.05em;margin-top:-4px;}
.axis .g{color:#10B981;}
.axis .r{color:#EF4444;}
.axis .sep{color:#475569;}
.note{color:#94A3B8;font-size:.75rem;text-align:center;margin:4px 0 6px 0;}
.side-brand{color:#F8FAFC;font-size:1.05rem;font-weight:700;margin-bottom:6px;}
</style>
"""
st.markdown(H(CSS), unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Plotly helpers
# ----------------------------------------------------------------------------
def style(fig: go.Figure, height: int, margin: dict | None = None, axes: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=margin or dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=SANS, color=TEXT, size=12),
        legend=dict(font=dict(color=TEXT), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=BG, bordercolor=BORDER, font=dict(family=MONO, color=TEXT)),
    )
    if axes:
        fig.update_xaxes(gridcolor=BORDER, linecolor=BORDER, zerolinecolor=BORDER, tickfont=dict(color=MUTED))
        fig.update_yaxes(gridcolor=BORDER, linecolor=BORDER, zerolinecolor=BORDER, tickfont=dict(color=TEXT))
    return fig


def show(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, key=key, **WIDE)


def donut_fig(n_benign: int, n_attack: int) -> go.Figure:
    labels, values, colors = [], [], []
    if n_benign:
        labels.append("Benign"); values.append(n_benign); colors.append(GREEN)
    if n_attack:
        labels.append("Attack"); values.append(n_attack); colors.append(RED)
    total = n_benign + n_attack
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.72,
            sort=False,
            marker=dict(colors=colors, line=dict(color=CARD, width=3)),
            textinfo="percent",
            textfont=dict(family=MONO, size=13, color="#FFFFFF"),
            hovertemplate="%{label}: %{value:,} flows (%{percent})<extra></extra>",
        )
    )
    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:12px;color:{MUTED}'>FLOWS</span>",
        showarrow=False,
        font=dict(size=30, family=MONO, color=WHITE),
    )
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5))
    return style(fig, 300, dict(l=10, r=10, t=10, b=30), axes=False)


def ports_fig(res_df: pd.DataFrame) -> tuple[go.Figure, int]:
    g = res_df.groupby(["Dst Port", "Decision"]).size().unstack(fill_value=0)
    for c in ("BENIGN", "ATTACK"):
        if c not in g.columns:
            g[c] = 0
    g["total"] = g["BENIGN"] + g["ATTACK"]
    n_ports = len(g)
    top = g.sort_values(["total", "ATTACK"], ascending=False).head(10)
    labels = [f"Port {int(p)}" for p in top.index]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Benign", y=labels, x=top["BENIGN"], orientation="h", marker_color=GREEN,
                         hovertemplate="%{y}: %{x:,} benign flows<extra></extra>"))
    fig.add_trace(go.Bar(name="Attack", y=labels, x=top["ATTACK"], orientation="h", marker_color=RED,
                         hovertemplate="%{y}: %{x:,} attack flows<extra></extra>"))
    fig.update_layout(barmode="stack", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_yaxes(autorange="reversed", tickfont=dict(family=MONO, color=TEXT))
    fig.update_xaxes(title_text="Flows", title_font=dict(color=MUTED))
    return style(fig, 300, dict(l=10, r=10, t=30, b=10)), n_ports


def prob_hist_fig(res_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for decision, color in (("BENIGN", GREEN), ("ATTACK", RED)):
        sub = res_df[res_df["Decision"] == decision]
        fig.add_trace(go.Histogram(x=sub["Attack Prob"], name=decision.title(), marker_color=color,
                                   xbins=dict(start=0, end=1, size=0.05),
                                   hovertemplate="P(Attack) %{x}: %{y:,} flows<extra></extra>"))
    fig.update_layout(barmode="stack", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_xaxes(title_text="Attack probability", title_font=dict(color=MUTED), range=[0, 1])
    fig.update_yaxes(title_text="Flows", title_font=dict(color=MUTED))
    return style(fig, 300, dict(l=10, r=10, t=30, b=10))


def gauge_fig(prob: float, decision: str) -> go.Figure:
    color = RED if decision == "ATTACK" else GREEN
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob * 100.0,
            number=dict(suffix="%", valueformat=".2f", font=dict(size=38, family=MONO, color=WHITE)),
            title=dict(text="ATTACK PROBABILITY", font=dict(size=12, color=MUTED)),
            gauge=dict(
                axis=dict(range=[0, 100], tickwidth=1, tickcolor=MUTED, tickfont=dict(color=MUTED, size=10)),
                bar=dict(color=color, thickness=0.28),
                bgcolor="rgba(0,0,0,0)",
                borderwidth=0,
                steps=[
                    dict(range=[0, 50], color=rgba(GREEN, 0.15)),
                    dict(range=[50, 100], color=rgba(RED, 0.15)),
                ],
                threshold=dict(line=dict(color=AMBER, width=3), thickness=0.8, value=50),
            ),
        )
    )
    return style(fig, 210, dict(l=25, r=25, t=35, b=5), axes=False)


def shap_fig(group_scores: dict) -> go.Figure:
    items = sorted(group_scores.items(), key=lambda kv: kv[1])  # largest ends up on top
    names = [k for k, _ in items]
    vals = [float(v) for _, v in items]
    colors = [RED if v > 0 else GREEN if v < 0 else MUTED for v in vals]
    tips = ["<br>".join(textwrap.wrap(GROUP_INFO.get(n, "Protocol behavior group."), 46)) for n in names]
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:+.3f}" for v in vals],
            textposition="outside",
            textfont=dict(family=MONO, size=13, color=WHITE),
            cliponaxis=False,
            customdata=tips,
            hovertemplate="<b>%{y}</b><br>Contribution: %{x:+.4f}<br><br>%{customdata}<extra></extra>",
        )
    )
    m = max((abs(v) for v in vals), default=1.0) or 1.0
    fig.add_vline(x=0, line_color=TEXT, line_width=2)
    fig.update_xaxes(range=[-m * 1.4, m * 1.4], zeroline=False)
    fig.update_yaxes(automargin=True, tickfont=dict(size=13, color=WHITE))
    return style(fig, 370, dict(l=10, r=20, t=10, b=10))


def driver_for(decision: str, exp: dict) -> tuple[str, str, float]:
    """ATTACK -> strongest positive group. BENIGN -> strongest negative group."""
    scores = exp["group_scores"]
    if decision == "ATTACK":
        g = exp["top_group"]
        return "Primary Attack Driver", g, float(scores[g])
    g = min(scores, key=scores.get)
    return "Strongest Normal Signal", g, float(scores[g])


# ----------------------------------------------------------------------------
# Cached backend hooks
# ----------------------------------------------------------------------------
@st.cache_resource
def load_explainer(model_name: str) -> ProtocolXAIExplainer:
    return ProtocolXAIExplainer(model_name)


@st.cache_data(show_spinner=False)
def run_pcap_pipeline(pcap_bytes: bytes, source_name: str, model_name: str):
    explainer = load_explainer(model_name)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pcap") as tmp:
        tmp.write(pcap_bytes)
        tmp_path = Path(tmp.name)

    try:
        t0 = time.perf_counter()
        packets = parse_pcap_packets(tmp_path)
        flows = extract_cic_flows(
            packets,
            label="LIVE_TELEMETRY",
            binary_label=0,
            source_pcap=source_name,
        )
        extract_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        tmp_path.unlink(missing_ok=True)

    if not flows:
        return len(packets), extract_ms, pd.DataFrame(), []

    flow_df = pd.DataFrame(flows)
    shap_results = explainer.explain_shap(flow_df)

    records = []
    for i, exp in enumerate(shap_results):
        alert = generate_operator_alert(exp, flow_df.iloc[i])
        role, drv_group, drv_score = driver_for(alert["status"], exp)
        records.append(
            {
                "Flow ID": i,
                "Dst Port": int(flow_df.iloc[i]["Destination Port"]),
                "Fwd Pkts": int(flow_df.iloc[i]["Total Fwd Packets"]),
                "Bwd Pkts": int(flow_df.iloc[i]["Total Backward Packets"]),
                "Duration (ms)": round(float(flow_df.iloc[i]["Flow Duration"]) / 1000.0, 2),
                "Decision": alert["status"],
                "Attack Prob": round(float(alert["attack_prob"]), 4),
                "Driver Role": role,
                "Driver Group": drv_group,
                "Driver Score": round(drv_score, 4),
                "Suggested Attack": alert["suggested_attack"],
                "Explanation": alert["explanation"],
                "Operator Action": alert["recommended_action"],
                "SHAP Latency (ms)": round(float(exp["latency_ms"]), 4),
            }
        )

    return len(packets), extract_ms, pd.DataFrame(records), shap_results


def discover_models() -> list[str]:
    found = []
    for key, fname in MODEL_FILES.items():
        if "iso" in key.lower() or "iso" in fname.lower():
            continue
        if (Path("models") / fname).exists():
            found.append(key)
    found.sort(key=lambda k: (k != "xgboost_lab_adapted", k))
    return found


def read_csv_safe(path: Path) -> pd.DataFrame | None:
    try:
        if path.exists():
            return pd.read_csv(path)
    except Exception:
        return None
    return None


def metric_value(df, col, model=None, mode_contains=None):
    if df is None or col not in df.columns:
        return None
    sub = df
    if model is not None and "model" in sub.columns:
        sub = sub[sub["model"] == model]
    if mode_contains and "eval_mode" in sub.columns:
        sub = sub[sub["eval_mode"].astype(str).str.contains(mode_contains, case=False, regex=False)]
    if sub.empty:
        return None
    val = pd.to_numeric(sub.iloc[0][col], errors="coerce")
    return None if pd.isna(val) else float(val)


def fmt(v, spec=".4f", suffix=""):
    return "N/A" if v is None else f"{v:{spec}}{suffix}"


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.markdown(H('<div class="side-brand">🛡️ SOC Controls</div>'), unsafe_allow_html=True)

available_models = discover_models()
if not available_models:
    st.sidebar.error("No usable model files found in models/.")
    st.error("No detector models found. Expected files from predict.MODEL_FILES inside the models/ folder.")
    st.stop()

selected_model = st.sidebar.selectbox(
    "Detection Model",
    available_models,
    index=0,
    format_func=lambda k: MODEL_LABELS.get(k, k),
)

source_mode = st.sidebar.radio("Packet Capture Source", ["Virtual Lab Scenario", "Upload Custom .pcap"])

pcap_bytes = None
source_label = ""
capture_title = ""

if source_mode == "Virtual Lab Scenario":
    choice = st.sidebar.selectbox("Lab Capture", list(LAB_CAPTURES.keys()))
    pcap_path = LAB_CAPTURES[choice]
    if pcap_path.exists():
        pcap_bytes = pcap_path.read_bytes()
        source_label = pcap_path.name
        capture_title = choice
    else:
        st.sidebar.error(f"Missing file: {pcap_path}")
else:
    uploaded = st.sidebar.file_uploader("Upload .pcap file", type=["pcap", "cap"])
    st.sidebar.caption("Classic libpcap format only (not pcapng).")
    if uploaded is not None:
        pcap_bytes = uploaded.getvalue()
        source_label = uploaded.name
        capture_title = uploaded.name

filter_option = st.sidebar.selectbox("Table Filter", ["All Flows", "Flagged Attacks Only", "Benign Only"])

st.sidebar.divider()
st.sidebar.caption("EE-353 | Armish & Zainab")

# ----------------------------------------------------------------------------
# Hero header
# ----------------------------------------------------------------------------
steps = [
    ("1", "Raw PCAP", False),
    ("2", "Flow Extraction", False),
    ("3", "ML Detector", False),
    ("4", "Protocol-Grouped SHAP", True),
    ("5", "Operator Action", True),
]
pipe_html = '<span class="parrow">→</span>'.join(
    f'<span class="pstep{" hot" if hot else ""}"><b>{n}</b>{esc(name)}</span>' for n, name, hot in steps
)
md(
    f"""
    <div class="hero">
      <div class="hero-top">
        <div>
          <div class="eyebrow">EE-353 · COMPUTER NETWORKS · SOC CONSOLE</div>
          <div class="title">Protocol-Aware Explainable Network Anomaly Detection</div>
          <div class="subtitle">From raw packets to a plain-English alert and a recommended operator action.</div>
        </div>
        <div class="meta">
          <div>MODEL<b>{esc(MODEL_LABELS.get(selected_model, selected_model))}</b></div>
          <div>CAPTURE<b>{esc(capture_title or "none selected")}</b></div>
        </div>
      </div>
      <div class="pipe">{pipe_html}</div>
    </div>
    """
)

# ----------------------------------------------------------------------------
# Run pipeline (before tabs so the status banner can sit in the header)
# ----------------------------------------------------------------------------
n_pkts, extract_ms = 0, 0.0
res_df = pd.DataFrame()
shap_results: list = []
pipeline_error = None
pipeline_exc = None
ran = False

if pcap_bytes is not None:
    with st.spinner(f"Parsing packets and computing protocol-level SHAP explanations for {source_label}..."):
        try:
            n_pkts, extract_ms, res_df, shap_results = run_pcap_pipeline(pcap_bytes, source_label, selected_model)
            ran = True
        except ValueError as e:
            pipeline_error = (
                f"Could not parse this capture: {e}. If it is a .pcapng file, convert it first with "
                f"`editcap -F pcap in.pcapng out.pcap`."
            )
            pipeline_exc = e
        except Exception as e:  # keep the demo alive on unexpected failures
            pipeline_error = f"Pipeline failed: {type(e).__name__}: {e}"
            pipeline_exc = e

n_flows = len(res_df)
n_attacks = int((res_df["Decision"] == "ATTACK").sum()) if n_flows else 0
n_benign = n_flows - n_attacks

if pipeline_error:
    md(f'<div class="banner warn"><div class="t">PIPELINE ERROR</div><div class="s">{esc(pipeline_error)}</div></div>')
elif not ran:
    md('<div class="banner idle"><div class="t"><span class="dot"></span>AWAITING CAPTURE</div>'
       '<div class="s">Select a lab scenario or upload a .pcap in the sidebar</div></div>')
elif n_flows == 0:
    md('<div class="banner warn"><div class="t">NO IPv4 TCP/UDP FLOWS FOUND</div>'
       f'<div class="s">{esc(source_label)} · {n_pkts:,} packets parsed</div></div>')
elif n_attacks > 0:
    md(f'<div class="banner bad"><div class="t"><span class="dot"></span>THREAT DETECTED — {n_attacks:,} Attack Flows Flagged</div>'
       f'<div class="s">{esc(source_label)} · {n_attacks / n_flows * 100:.1f}% of {n_flows:,} flows</div></div>')
else:
    md(f'<div class="banner ok"><div class="t">ALL CLEAR — No Threats Detected</div>'
       f'<div class="s">{esc(source_label)} · {n_flows:,} flows analysed</div></div>')

if pipeline_exc is not None:
    with st.expander("Technical details"):
        st.exception(pipeline_exc)

tab_live, tab_bench = st.tabs(["Live Telemetry & XAI Console", "Validation & XAI Benchmarks"])

# ----------------------------------------------------------------------------
# TAB 1: Live console
# ----------------------------------------------------------------------------
with tab_live:
    if not ran:
        st.info("Select a virtual lab capture or upload a `.pcap` file in the sidebar to begin.")
    elif n_flows == 0:
        st.warning("No IPv4 TCP/UDP flows were found in this capture.")
    else:
        avg_shap = float(res_df["SHAP Latency (ms)"].mean())

        # KPI row
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(kpi("Packets Parsed", f"{n_pkts:,}", f"{extract_ms:.1f} ms extraction", CYAN), unsafe_allow_html=True)
        k2.markdown(kpi("Bidirectional Flows", f"{n_flows:,}", "TCP / UDP flows", CYAN), unsafe_allow_html=True)
        k3.markdown(
            kpi("Flagged Attack Flows", f"{n_attacks:,}", f"{n_attacks / n_flows * 100:.1f}% of traffic",
                RED if n_attacks else GREEN),
            unsafe_allow_html=True,
        )
        k4.markdown(kpi("Avg SHAP Latency", f"{avg_shap:.3f}", "ms per flow", AMBER), unsafe_allow_html=True)

        # Capture overview
        section("Capture Overview", "benign vs. attack split and where the traffic is going")
        c_left, c_right = st.columns(2, gap="medium")
        with c_left:
            with st.container(border=True):
                md('<div class="ct">Benign vs. Attack Flows</div>')
                show(donut_fig(n_benign, n_attacks), "donut")
        with c_right:
            with st.container(border=True):
                md('<div class="ct">Top Targeted Destination Ports</div>')
                view_mode = st.radio(
                    "Right chart view",
                    ["Ports", "Attack probability distribution"],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="overview_view",
                )
                if view_mode == "Ports":
                    pf, n_ports = ports_fig(res_df)
                    show(pf, "ports")
                    st.caption(f"Showing top {min(10, n_ports)} of {n_ports:,} distinct destination ports, split by decision.")
                else:
                    show(prob_hist_fig(res_df), "hist")
                    st.caption("Distribution of the detector's P(Attack) across all flows in the capture.")

        # Flow inspector
        section("Flow Inspector", "protocol-level explanation and operator action")

        flow_ids = [int(x) for x in res_df["Flow ID"].tolist()]
        label_map = {
            int(f): f"Flow #{int(f)}  |  Port {int(p)}  |  {d} ({pr * 100:.2f}%)"
            for f, p, d, pr in zip(res_df["Flow ID"], res_df["Dst Port"], res_df["Decision"], res_df["Attack Prob"])
        }
        if n_attacks:
            atk = res_df[res_df["Decision"] == "ATTACK"]
            default_id = int(atk.loc[atk["Attack Prob"].idxmax(), "Flow ID"])
        else:
            default_id = 0

        selected_flow_id = st.selectbox(
            "Select flow to inspect (auto-selects the highest-confidence attack, or Flow #0 if all benign)",
            options=flow_ids,
            index=flow_ids.index(default_id),
            format_func=lambda f: label_map[f],
            key=f"flow_sel_{source_label}_{selected_model}",
        )

        row = res_df.iloc[selected_flow_id]
        exp_obj = shap_results[selected_flow_id]
        decision = row["Decision"]
        is_attack = decision == "ATTACK"
        accent = RED if is_attack else GREEN
        group_desc = GROUP_INFO.get(row["Driver Group"], "Protocol behavior group.")

        left, right = st.columns([1.05, 1.0], gap="medium")

        with left:
            with st.container(border=True):
                suggested = esc(row["Suggested Attack"])
                label_txt = "Suggested class" if is_attack else "Classification"
                md(
                    f'<div class="badge-row"><span class="badge {"atk" if is_attack else "ben"}">{decision}</span>'
                    f'<span class="cls"><i>{label_txt}</i>{suggested}</span></div>'
                )
                show(gauge_fig(float(row["Attack Prob"]), decision), "gauge")
                md(
                    f"""
                    <div class="chips">
                      <div class="chip"><span>DST PORT</span><b>{int(row["Dst Port"])}</b></div>
                      <div class="chip"><span>FWD / BWD PKTS</span><b>{int(row["Fwd Pkts"])} / {int(row["Bwd Pkts"])}</b></div>
                      <div class="chip"><span>DURATION</span><b>{row["Duration (ms)"]:,.2f} ms</b></div>
                      <div class="chip"><span>SHAP TIME</span><b>{row["SHAP Latency (ms)"]:.3f} ms</b></div>
                    </div>
                    """
                )
                toward = "Attack" if is_attack else "Benign"
                md(
                    f"""
                    <div class="callout" style="--c:{accent}">
                      <div class="l">{esc(row["Driver Role"]).upper()}</div>
                      <div class="g">{esc(row["Driver Group"])}<code>{row["Driver Score"]:+.4f}</code></div>
                      <div class="d">Pushed this flow furthest toward {toward}. {esc(group_desc)}</div>
                    </div>
                    """
                )
                extra = ""
                if not is_attack:
                    extra = (
                        f'<div class="mut">&#39;{esc(row["Driver Group"])}&#39; contributed '
                        f'{row["Driver Score"]:+.2f} toward the Benign verdict.</div>'
                    )
                md(
                    f'<div class="lbl">Protocol-Level Explanation</div>'
                    f'<div class="box">{esc(row["Explanation"])}{extra}</div>'
                )
                act_color = AMBER if is_attack else GREEN
                md(
                    f'<div class="lbl">Recommended Operator Action</div>'
                    f'<div class="action" style="--c:{act_color};background:{rgba(act_color, 0.10)}">'
                    f'{esc(row["Operator Action"])}</div>'
                )

        with right:
            with st.container(border=True):
                md('<div class="ct">Protocol Behavior Group Attribution (SHAP)</div>')
                show(shap_fig(exp_obj["group_scores"]), "shap")
                md('<div class="axis"><span class="g">← Toward Benign</span><span class="sep">|</span>'
                   '<span class="r">Toward Attack →</span></div>')
                md('<div class="note">Signed sum of SHAP values of the features in each group (model output units). '
                   "Hover a bar to see what the group measures.</div>")
                with st.expander("Raw feature view (what plain SHAP would show)"):
                    raw_df = pd.DataFrame(exp_obj["top_raw_features"], columns=["Raw Feature", "SHAP"])
                    st.dataframe(raw_df, hide_index=True, **WIDE)
                    st.caption("Top 5 individual features pushing toward Attack.")

        # Telemetry table
        section("Extracted Flow Telemetry & Decisions", "search, sort and export")
        view_df = res_df.copy()
        if filter_option == "Flagged Attacks Only":
            view_df = view_df[view_df["Decision"] == "ATTACK"]
        elif filter_option == "Benign Only":
            view_df = view_df[view_df["Decision"] == "BENIGN"]

        q = st.text_input(
            "Search flows",
            placeholder="Search by port, attack name or explanation text...",
            label_visibility="collapsed",
            key="table_search",
        )
        if q.strip():
            hay = (
                view_df["Dst Port"].astype(str) + " " + view_df["Suggested Attack"].astype(str) + " "
                + view_df["Driver Group"].astype(str) + " " + view_df["Explanation"].astype(str) + " "
                + view_df["Operator Action"].astype(str) + " " + view_df["Decision"].astype(str)
            ).str.lower()
            view_df = view_df[hay.str.contains(q.strip().lower(), regex=False)]

        view_df = view_df.sort_values("Attack Prob", ascending=False)
        st.caption(f"Showing {len(view_df):,} of {n_flows:,} flows, sorted by attack probability.")

        table_cols = [
            "Flow ID", "Dst Port", "Decision", "Attack Prob", "Suggested Attack", "Driver Role", "Driver Group",
            "Driver Score", "Fwd Pkts", "Bwd Pkts", "Duration (ms)", "SHAP Latency (ms)", "Explanation", "Operator Action",
        ]
        st.dataframe(
            view_df[table_cols],
            hide_index=True,
            height=380,
            column_config={
                "Flow ID": st.column_config.NumberColumn("Flow ID", format="%d"),
                "Dst Port": st.column_config.NumberColumn("Dst Port", format="%d"),
                "Decision": st.column_config.TextColumn("Decision"),
                "Attack Prob": st.column_config.ProgressColumn("Attack Prob", min_value=0.0, max_value=1.0, format="%.4f"),
                "Driver Score": st.column_config.NumberColumn("Driver Score", format="%+.4f"),
                "Fwd Pkts": st.column_config.NumberColumn("Fwd Pkts", format="%d"),
                "Bwd Pkts": st.column_config.NumberColumn("Bwd Pkts", format="%d"),
                "Duration (ms)": st.column_config.NumberColumn("Duration (ms)", format="%.2f"),
                "SHAP Latency (ms)": st.column_config.NumberColumn("SHAP Latency (ms)", format="%.3f"),
                "Explanation": st.column_config.TextColumn("Explanation", width="large"),
                "Operator Action": st.column_config.TextColumn("Operator Action", width="large"),
            },
            **WIDE,
        )
        st.download_button(
            "Download Explanations CSV",
            data=view_df[table_cols].to_csv(index=False).encode("utf-8"),
            file_name=f"{Path(source_label).stem}_xai_report.csv",
            mime="text/csv",
            key="dl_csv",
        )

# ----------------------------------------------------------------------------
# TAB 2: Validation & XAI benchmarks
# ----------------------------------------------------------------------------
def card_chart(title: str, fig: go.Figure | None, key: str, note: str = "") -> None:
    with st.container(border=True):
        md(f'<div class="ct">{esc(title)}</div>')
        if fig is None:
            st.caption("Data not available (CSV or required columns missing).")
        else:
            show(fig, key)
        if note:
            st.caption(note)


def mode_color(mode: str) -> str:
    m = str(mode).lower()
    if "zero" in m:
        return AMBER
    if "adapt" in m:
        return GREEN
    return CYAN


with tab_bench:
    lab_df = read_csv_safe(LAB_EVAL)
    xai_df = read_csv_safe(XAI_EVAL)
    cic_df = read_csv_safe(CIC_CMP)
    unsw_df = read_csv_safe(UNSW_CMP)

    section("Headline Results", "pulled directly from the result CSVs")

    cic_f1 = metric_value(cic_df, "f1_score", model="XGBoost")
    unsw_f1 = metric_value(unsw_df, "f1_score", model="XGBoost")
    lab_f1 = metric_value(lab_df, "f1_score", model="XGBoost", mode_contains="Domain-Adapted")
    zs_f1 = metric_value(lab_df, "f1_score", model="XGBoost", mode_contains="Zero-Shot")

    raw_ag = grp_ag = None
    n_sets = 0
    if xai_df is not None and {"Raw_SHAP_LIME_Agreement_%", "Grouped_SHAP_LIME_Agreement_%"}.issubset(xai_df.columns):
        raw_ag = float(pd.to_numeric(xai_df["Raw_SHAP_LIME_Agreement_%"], errors="coerce").mean())
        grp_ag = float(pd.to_numeric(xai_df["Grouped_SHAP_LIME_Agreement_%"], errors="coerce").mean())
        n_sets = len(xai_df)

    b1, b2, b3, b4, b5 = st.columns(5)
    b1.markdown(kpi("CIC-IDS2017 F1", fmt(cic_f1), "XGBoost · public test split", CYAN), unsafe_allow_html=True)
    b2.markdown(kpi("UNSW-NB15 F1", fmt(unsw_f1), "XGBoost · public test split", CYAN), unsafe_allow_html=True)
    b3.markdown(kpi("Live Lab F1", fmt(lab_f1), "XGBoost · domain-adapted", GREEN), unsafe_allow_html=True)

    if zs_f1 is not None and lab_f1 is not None:
        b4.markdown(
            kpi("Zero-Shot → Adapted", f"{zs_f1:.3f} → {lab_f1:.3f}", f"{lab_f1 - zs_f1:+.3f} F1 (XGBoost)",
                GREEN if lab_f1 >= zs_f1 else AMBER),
            unsafe_allow_html=True,
        )
    else:
        b4.markdown(kpi("Zero-Shot → Adapted", "N/A", "lab_evaluation.csv missing", AMBER), unsafe_allow_html=True)

    if raw_ag is not None and grp_ag is not None:
        b5.markdown(
            kpi("SHAP–LIME Agreement", f"{raw_ag:.0f}% → {grp_ag:.0f}%", f"{grp_ag - raw_ag:+.0f} pts raw → grouped (mean of {n_sets})",
                GREEN if grp_ag >= raw_ag else AMBER),
            unsafe_allow_html=True,
        )
    else:
        b5.markdown(kpi("SHAP–LIME Agreement", "N/A", "xai_evaluation_metrics.csv missing", AMBER), unsafe_allow_html=True)

    section("Comparisons", "plotted live from the CSV files")

    # Chart C: detectors on public datasets
    fig_pub = None
    models = ["XGBoost", "Random Forest", "Isolation Forest"]
    model_colors = {"XGBoost": CYAN, "Random Forest": "#64748B", "Isolation Forest": AMBER}
    datasets = [("CIC-IDS2017", cic_df), ("UNSW-NB15", unsw_df)]
    traces = []
    for m in models:
        ys = [metric_value(d, "f1_score", model=m) for _, d in datasets]
        if any(y is not None for y in ys):
            traces.append((m, ys))
    if traces:
        fig_pub = go.Figure()
        for m, ys in traces:
            fig_pub.add_trace(go.Bar(name=m, x=[n for n, _ in datasets], y=ys, marker_color=model_colors[m],
                                     text=[fmt(y, ".3f") if y is not None else "" for y in ys],
                                     textposition="outside", textfont=dict(family=MONO, color=WHITE)))
        fig_pub.update_layout(barmode="group", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
        fig_pub.update_yaxes(range=[0, 1.12], title_text="F1 score", title_font=dict(color=MUTED))
        style(fig_pub, 330, dict(l=10, r=10, t=30, b=10))

    # Chart A: zero-shot vs adapted on live lab
    fig_lab = None
    if lab_df is not None and {"eval_mode", "model", "f1_score"}.issubset(lab_df.columns):
        fig_lab = go.Figure()
        for mode in lab_df["eval_mode"].unique():
            sub = lab_df[lab_df["eval_mode"] == mode]
            fig_lab.add_trace(go.Bar(name=str(mode), x=sub["model"], y=sub["f1_score"], marker_color=mode_color(mode),
                                     text=[f"{v:.3f}" for v in sub["f1_score"]], textposition="outside",
                                     textfont=dict(family=MONO, color=WHITE)))
        fig_lab.update_layout(barmode="group", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
        fig_lab.update_yaxes(range=[0, 1.12], title_text="F1 score", title_font=dict(color=MUTED))
        style(fig_lab, 330, dict(l=10, r=10, t=30, b=10))

    r1a, r1b = st.columns(2, gap="medium")
    with r1a:
        card_chart("Detector F1 on Public Benchmarks", fig_pub, "bench_pub")
    with r1b:
        card_chart(
            "Live Lab: Zero-Shot vs. Domain-Adapted (F1)", fig_lab, "bench_lab",
            "Zero-shot is scored on all lab flows; adapted models are scored on the 75% held-out lab flows.",
        )

    # Chart B: explanation quality
    fig_q = None
    if xai_df is not None and "Dataset" in xai_df.columns:
        series = [
            ("Raw_SHAP_LIME_Agreement_%", "Raw SHAP–LIME agreement", AMBER),
            ("Grouped_SHAP_LIME_Agreement_%", "Grouped SHAP–LIME agreement", CYAN),
            ("Grouped_LIME_Stability_%", "Grouped LIME stability", GREEN),
            ("Suggested_Attack_Accuracy_%", "Suggested attack-type accuracy", "#A78BFA"),
        ]
        fig_q = go.Figure()
        added = False
        for col, name, color in series:
            if col in xai_df.columns:
                vals = pd.to_numeric(xai_df[col], errors="coerce")
                fig_q.add_trace(go.Bar(name=name, x=xai_df["Dataset"], y=vals, marker_color=color,
                                       text=[f"{v:.0f}%" if pd.notna(v) else "" for v in vals],
                                       textposition="outside", textfont=dict(family=MONO, color=WHITE)))
                added = True
        if added:
            fig_q.update_layout(barmode="group", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
            fig_q.update_yaxes(range=[0, 118], title_text="Percent", title_font=dict(color=MUTED))
            style(fig_q, 330, dict(l=10, r=10, t=60, b=10))
        else:
            fig_q = None

    # Chart D: latency
    fig_lat = None
    if xai_df is not None and {"Dataset", "SHAP_Latency_ms", "LIME_Latency_ms"}.issubset(xai_df.columns):
        fig_lat = go.Figure()
        for col, name, color in (("SHAP_Latency_ms", "SHAP (protocol-grouped)", CYAN), ("LIME_Latency_ms", "LIME", AMBER)):
            vals = pd.to_numeric(xai_df[col], errors="coerce")
            fig_lat.add_trace(go.Bar(name=name, x=xai_df["Dataset"], y=vals, marker_color=color,
                                     text=[f"{v:.2f} ms" if pd.notna(v) else "" for v in vals],
                                     textposition="outside", textfont=dict(family=MONO, color=WHITE)))
        fig_lat.update_layout(barmode="group", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
        fig_lat.update_yaxes(type="log", title_text="ms per explanation (log scale)", title_font=dict(color=MUTED))
        style(fig_lat, 330, dict(l=10, r=10, t=30, b=10))

    r2a, r2b = st.columns(2, gap="medium")
    with r2a:
        card_chart("Explanation Quality (%)", fig_q, "bench_xai")
    with r2b:
        card_chart("Explanation Latency: SHAP vs. LIME", fig_lat, "bench_lat")

    # Confusion matrices
    if CM_FIG.exists():
        section("Live Virtual Lab Confusion Matrices", "top row zero-shot, bottom row domain-adapted")
        with st.container(border=True):
            st.image(str(CM_FIG), **WIDE_IMG)

    # Raw tables
    section("Raw Result Tables")
    for title, df in (
        ("Live lab evaluation (lab_evaluation.csv)", lab_df),
        ("Protocol-grouped XAI evaluation (xai_evaluation_metrics.csv)", xai_df),
        ("CIC-IDS2017 model comparison", cic_df),
        ("UNSW-NB15 model comparison", unsw_df),
    ):
        with st.expander(title):
            if df is None:
                st.caption("File not found.")
            else:
                st.dataframe(df, hide_index=True, **WIDE)