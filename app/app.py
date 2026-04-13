import streamlit as st
import pickle
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import time

# ── Matplotlib dark theme ─────────────────────────────────────────────────────
matplotlib.rcParams.update({
    "figure.facecolor":  "#0e1117",
    "axes.facecolor":    "#1c1f26",
    "axes.edgecolor":    "#2a2d35",
    "axes.labelcolor":   "#aaaaaa",
    "xtick.color":       "#666666",
    "ytick.color":       "#666666",
    "text.color":        "#e0e0e0",
    "grid.color":        "#2a2d35",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "font.size":         10,
    "axes.titlesize":    12,
    "axes.titleweight":  "medium",
    "axes.titlepad":     12,
    "legend.frameon":    False,
    "legend.fontsize":   9,
})

LANE_COLORS = ["#378ADD", "#4ade80", "#fbbf24", "#f87171"]
LANE_LABELS = ["Lane 1", "Lane 2", "Lane 3", "Lane 4"]
L_COLS      = ["lane1_vehicle_count", "lane2_vehicle_count",
               "lane3_vehicle_count", "lane4_vehicle_count"]

PERIOD_ORDER  = ["Morning Peak", "School Hours", "Afternoon", "Evening Peak", "Night"]
PERIOD_COLORS = {
    "Morning Peak": "#f87171",
    "Evening Peak": "#f97316",
    "Afternoon":    "#378ADD",
    "School Hours": "#fbbf24",
    "Night":        "#4ade80",
}
BAR_PERIOD_COLORS = ["#f87171", "#fbbf24", "#378ADD", "#f87171", "#4ade80"]

# ── Load model & data ─────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return pickle.load(open("models/time_model.pkl", "rb"))

@st.cache_data
def load_data():
    df = pd.read_excel("traffic_data.xlsx")
    df.columns = df.columns.str.strip().str.lower()
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col], errors="ignore")
        except Exception:
            pass
    return df

time_model = load_model()
df         = load_data()

# ── Column discovery (numeric only) ──────────────────────────────────────────
def find_num_col(keys):
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    for col in numeric_cols:
        for k in keys:
            if k in col:
                return col
    return None

lane_cols   = [find_num_col([f"lane{i+1}", f"lane {i+1}"]) for i in range(4)]
density_col = find_num_col(["density"])
time_col    = find_num_col(["green_time", "recommended", "signal_time"])

# ── Page config & CSS ─────────────────────────────────────────────────────────
st.set_page_config(layout="wide", page_title="Traffic Control System", page_icon="🚦")

st.markdown("""
<style>
html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: #0e1117 !important;
    color: #e0e0e0;
}
[data-testid="stSidebar"] {
    background-color: #13151c !important;
    border-right: 1px solid #2a2d35;
}
[data-testid="stSidebar"] * { color: #e0e0e0 !important; }
[data-testid="stMetric"] {
    background-color: #1c1f26;
    border: 0.5px solid #2a2d35;
    border-radius: 12px;
    padding: 14px 18px;
}
[data-testid="stMetricLabel"] p { color: #888 !important; font-size: 12px !important; }
[data-testid="stMetricValue"]   { color: #ffffff !important; font-size: 24px !important; font-weight: 500 !important; }
[data-testid="stNumberInput"] input {
    background: #1c1f26 !important;
    border: 0.5px solid #2a2d35 !important;
    color: #fff !important;
    border-radius: 8px !important;
    font-size: 18px !important;
    font-weight: 500 !important;
}
[data-testid="stButton"] > button {
    background: #1c3a5e !important;
    border: 1px solid #185FA5 !important;
    color: #85B7EB !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    padding: 10px 28px !important;
    font-size: 14px !important;
}
[data-testid="stButton"] > button:hover { background: #1e4a7a !important; }
hr { border-color: #2a2d35; }
.tl-card {
    background: #1c1f26;
    border: 0.5px solid #2a2d35;
    border-radius: 12px;
    padding: 20px 10px;
    text-align: center;
}
.tl-card.green-card { background: #1a2e22; border-color: #2d5a3d; }
.tl-dot { width: 36px; height: 36px; border-radius: 50%; margin: 0 auto 10px; }
.tl-dot.red-dot   { background: #f87171; }
.tl-dot.green-dot { background: #4ade80; }
.tl-lane  { font-size: 13px; color: #888; margin-bottom: 4px; }
.tl-state { font-size: 15px; font-weight: 500; }
.tl-time  { font-size: 22px; font-weight: 500; color: #4ade80; margin-top: 4px; }
.sec-label {
    font-size: 11px; font-weight: 500; color: #555;
    letter-spacing: 0.07em; text-transform: uppercase; margin-bottom: 10px;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def show_signal_lights(green_idx, green_time):
    cols = st.columns(4)
    for i, col in enumerate(cols):
        is_green  = (i == green_idx)
        dot_cls   = "green-dot" if is_green else "red-dot"
        card_cls  = "green-card" if is_green else ""
        state     = "GREEN" if is_green else "STOP"
        s_color   = "#4ade80" if is_green else "#f87171"
        time_html = f"<div class='tl-time'>{green_time}s</div>" if is_green else ""
        col.markdown(
            f"<div class='tl-card {card_cls}'>"
            f"<div class='tl-dot {dot_cls}'></div>"
            f"<div class='tl-lane'>Lane {i+1}</div>"
            f"<div class='tl-state' style='color:{s_color};'>{state}</div>"
            f"{time_html}</div>",
            unsafe_allow_html=True,
        )

def congestion_info(density):
    if density < 15:
        return "Low",      "#4ade80", "#1a2e22"
    elif density < 35:
        return "Moderate", "#fbbf24", "#2e2a14"
    elif density < 60:
        return "High",     "#f97316", "#2e1e10"
    else:
        return "Critical", "#f87171", "#2e1414"


# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.markdown("## 🚦 Traffic Control")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate to", ["Dashboard", "Graphs"],
                        label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.markdown(
    "<small style='color:#444;'>Density-Based Traffic Control System</small>",
    unsafe_allow_html=True,
)


# ═════════════════════════════════════════════════════════════════
#  PAGE 1 — DASHBOARD
# ═════════════════════════════════════════════════════════════════
if page == "Dashboard":

    st.markdown("## 🚦 Density-Based Traffic Control — Dashboard")
    st.markdown("---")

    st.markdown("<div class='sec-label'>Step 1 — Enter number of vehicles in each lane</div>",
                unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    lane1 = col1.number_input("Lane 1", min_value=0, max_value=500, step=1, value=0)
    lane2 = col2.number_input("Lane 2", min_value=0, max_value=500, step=1, value=0)
    lane3 = col3.number_input("Lane 3", min_value=0, max_value=500, step=1, value=0)
    lane4 = col4.number_input("Lane 4", min_value=0, max_value=500, step=1, value=0)

    lanes   = [lane1, lane2, lane3, lane4]
    total   = sum(lanes)
    density = total / 4.0
    max_idx = lanes.index(max(lanes))
    cong_label, cong_color, cong_bg = congestion_info(density)

    st.markdown("")
    st.markdown("<div class='sec-label'>Step 2 — Live traffic summary</div>",
                unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total vehicles",   total)
    m2.metric("Avg density",      f"{density:.1f}")
    m3.metric("Busiest lane",     f"Lane {max_idx + 1}  ({lanes[max_idx]} veh)")
    m4.metric("Congestion level", cong_label)

    st.markdown("---")
    st.markdown("<div class='sec-label'>Step 3 — Lane load comparison</div>",
                unsafe_allow_html=True)

    fig_bar, ax_bar = plt.subplots(figsize=(9, 2.2))
    bars = ax_bar.barh(LANE_LABELS[::-1], lanes[::-1],
                       color=LANE_COLORS[::-1], height=0.5, zorder=3)
    ax_bar.bar_label(bars,
                     labels=[f"{v} vehicles" for v in lanes[::-1]],
                     padding=5, color="#e0e0e0", fontsize=9)
    if total > 0:
        ax_bar.axvline(density, color="#fbbf24", linewidth=1.4,
                       linestyle="--", label=f"Avg density: {density:.1f}")
        ax_bar.legend(fontsize=8, loc="lower right")
    ax_bar.set_xlim(0, max(lanes + [1]) * 1.3)
    ax_bar.set_xlabel("Number of vehicles")
    ax_bar.grid(True, axis="x", zorder=0)
    fig_bar.tight_layout()
    st.pyplot(fig_bar)
    plt.close(fig_bar)

    st.markdown(
        f"<div style='background:#1c1f26;border:0.5px solid #2a2d35;"
        f"border-radius:8px;padding:10px 16px;margin:4px 0 0;'>"
        f"<span style='font-size:12px;color:#666;'>Overall density: </span>"
        f"<span style='font-size:14px;font-weight:500;color:{cong_color};'>"
        f"{density:.1f}&nbsp;&nbsp;"
        f"<span style='background:{cong_bg};color:{cong_color};"
        f"padding:2px 12px;border-radius:20px;font-size:12px;'>"
        f"{cong_label} traffic</span></span></div>",
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("<div class='sec-label'>Step 4 — Predict and allocate signal</div>",
                unsafe_allow_html=True)

    _, btn_col, _ = st.columns([1, 2, 1])
    run = btn_col.button("🚀 Predict & Allocate Signal", use_container_width=True)

    if run:
        if total == 0:
            st.warning("Enter at least one vehicle count before predicting.")
        else:
            feature_row = [[lane1, lane2, lane3, lane4, density, 1]]
            green_time  = int(time_model.predict(feature_row)[0])
            green_time  = max(10, min(green_time, 120))

            st.markdown("---")
            st.markdown("<div class='sec-label'>Prediction result</div>",
                        unsafe_allow_html=True)

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Green lane",  f"Lane {max_idx + 1}")
            r2.metric("Green time",  f"{green_time}s")
            r3.metric("Density",     f"{density:.1f}")
            r4.metric("Congestion",  cong_label)

            st.markdown("")
            st.markdown("<div class='sec-label'>Signal allocation</div>",
                        unsafe_allow_html=True)
            show_signal_lights(max_idx, green_time)

            st.markdown("")
            st.markdown("<div class='sec-label'>Lane-by-lane breakdown</div>",
                        unsafe_allow_html=True)

            breakdown = pd.DataFrame({
                "Lane":           LANE_LABELS,
                "Vehicles":       lanes,
                "Share (%)":      [f"{v/total*100:.1f}%" if total > 0 else "0%" for v in lanes],
                "Signal":         ["GREEN" if i == max_idx else "STOP" for i in range(4)],
                "Green time (s)": [green_time if i == max_idx else "—" for i in range(4)],
            })

            def highlight_row(row):
                if row["Signal"] == "GREEN":
                    return ["background-color:#1a2e22;color:#4ade80"] * len(row)
                return ["background-color:#231c1c;color:#c87171"] * len(row)

            st.dataframe(
                breakdown.style.apply(highlight_row, axis=1),
                use_container_width=True,
                hide_index=True,
            )

            rec = {
                "Low":      "Low traffic — short green cycle is sufficient.",
                "Moderate": "Moderate load — standard cycle assigned. Monitor queues.",
                "High":     "Heavy congestion — extended green time applied to busiest lane.",
                "Critical": "Critical congestion! Maximum signal time applied. Consider manual override.",
            }[cong_label]
            st.info(f"💡  {rec}")

            st.markdown("---")
            st.markdown("<div class='sec-label'>Live signal countdown</div>",
                        unsafe_allow_html=True)

            light_ph = st.empty()
            timer_ph = st.empty()
            prog_ph  = st.empty()

            for t in range(green_time, 0, -1):
                with light_ph.container():
                    show_signal_lights(max_idx, t)
                timer_ph.markdown(
                    f"<h2 style='text-align:center;color:#fbbf24;margin:8px 0;'>"
                    f"⏱️ {t}s remaining</h2>",
                    unsafe_allow_html=True,
                )
                prog_ph.progress((green_time - t + 1) / green_time)
                time.sleep(1)

            light_ph.empty()
            prog_ph.progress(1.0)
            timer_ph.markdown(
                "<h2 style='text-align:center;color:#f87171;margin:8px 0;'>"
                "🔴 Cycle complete — all lanes STOP</h2>",
                unsafe_allow_html=True,
            )


# ═════════════════════════════════════════════════════════════════
#  PAGE 2 — GRAPHS
# ═════════════════════════════════════════════════════════════════
elif page == "Graphs":

    st.markdown("## 📊 Traffic Analytics — Graphs")
    st.markdown("---")

    required = L_COLS + ["avg_density", "recommended_green_time_sec",
                         "period_of_day", "green_lane"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        st.error(f"Missing columns in dataset: {missing}")
        st.stop()

    df["total_vehicles"] = df[L_COLS].sum(axis=1)

    # Summary metrics
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total records",          f"{len(df):,}")
    s2.metric("Avg density",            f"{df['avg_density'].mean():.1f}")
    s3.metric("Avg green time",         f"{df['recommended_green_time_sec'].mean():.1f}s")
    s4.metric("Most common green lane", df["green_lane"].mode()[0])

    st.markdown("---")

    # ── ROW 1: Density by period | Green time by period ──────────
    st.markdown("<div class='sec-label'>Traffic patterns by time of day</div>",
                unsafe_allow_html=True)
    g1, g2 = st.columns(2)

    with g1:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        vals = df.groupby("period_of_day")["avg_density"].mean().reindex(PERIOD_ORDER)
        bars = ax.bar(PERIOD_ORDER, vals.values,
                      color=BAR_PERIOD_COLORS, width=0.55, zorder=3)
        ax.bar_label(bars, fmt="%.1f", padding=3, color="#e0e0e0", fontsize=9)
        ax.set_title("Avg traffic density by time of day")
        ax.set_xlabel("Period of day")
        ax.set_ylabel("Avg density")
        ax.set_ylim(0, vals.max() * 1.28)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(True, axis="y", zorder=0)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with g2:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        vals2 = df.groupby("period_of_day")["recommended_green_time_sec"].mean().reindex(PERIOD_ORDER)
        bars = ax.bar(PERIOD_ORDER, vals2.values,
                      color=BAR_PERIOD_COLORS, width=0.55, zorder=3)
        ax.bar_label(bars, fmt="%.1fs", padding=3, color="#e0e0e0", fontsize=9)
        ax.set_title("Avg recommended green time by time of day")
        ax.set_xlabel("Period of day")
        ax.set_ylabel("Green time (seconds)")
        ax.set_ylim(0, vals2.max() * 1.28)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(True, axis="y", zorder=0)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("---")

    # ── ROW 2: Avg vehicles per lane | Green lane frequency ───────
    st.markdown("<div class='sec-label'>Lane-level statistics</div>",
                unsafe_allow_html=True)
    g3, g4 = st.columns(2)

    with g3:
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        avgs = [df[c].mean() for c in L_COLS]
        bars = ax.bar(LANE_LABELS, avgs, color=LANE_COLORS, width=0.5, zorder=3)
        ax.bar_label(bars, fmt="%.1f veh", padding=3, color="#e0e0e0", fontsize=9)
        ax.set_title("Average vehicle count per lane")
        ax.set_ylabel("Avg vehicles")
        ax.set_ylim(0, max(avgs) * 1.3)
        ax.grid(True, axis="y", zorder=0)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with g4:
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        freq = df["green_lane"].value_counts().reindex(["LANE1","LANE2","LANE3","LANE4"])
        bars = ax.bar(LANE_LABELS, freq.values, color=LANE_COLORS, width=0.5, zorder=3)
        ax.bar_label(bars, fmt="%d times", padding=3, color="#e0e0e0", fontsize=9)
        ax.set_title("How often each lane gets the green signal")
        ax.set_ylabel("Count (out of 400 records)")
        ax.set_ylim(0, freq.max() * 1.25)
        ax.grid(True, axis="y", zorder=0)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("---")

    # ── ROW 3: Scatter density vs green time | Grouped bar by period
    st.markdown("<div class='sec-label'>Density and green time relationships</div>",
                unsafe_allow_html=True)
    g5, g6 = st.columns(2)

    with g5:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        for period, grp in df.groupby("period_of_day"):
            ax.scatter(grp["avg_density"], grp["recommended_green_time_sec"],
                       color=PERIOD_COLORS[period], alpha=0.55, s=22,
                       label=period, zorder=3)
        x = df["avg_density"].values
        y = df["recommended_green_time_sec"].values
        m, b = np.polyfit(x, y, 1)
        xline = np.linspace(x.min(), x.max(), 200)
        ax.plot(xline, m * xline + b, color="#ffffff", linewidth=1.8,
                linestyle="--", label=f"Trend (slope={m:.2f})", zorder=4)
        ax.set_title("Density vs recommended green time")
        ax.set_xlabel("Avg density")
        ax.set_ylabel("Green time (seconds)")
        ax.legend(ncol=2, fontsize=7.5)
        ax.grid(True, zorder=0)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with g6:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        x_pos = np.arange(len(PERIOD_ORDER))
        width = 0.2
        for i, (col, lbl, clr) in enumerate(zip(L_COLS, LANE_LABELS, LANE_COLORS)):
            vals3 = [df[df["period_of_day"] == p][col].mean() for p in PERIOD_ORDER]
            ax.bar(x_pos + i * width - 1.5 * width, vals3,
                   width=width, color=clr, label=lbl, zorder=3, alpha=0.9)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(PERIOD_ORDER, fontsize=8)
        ax.set_title("Avg vehicles per lane by time of day")
        ax.set_ylabel("Avg vehicles")
        ax.legend(ncol=4, fontsize=8)
        ax.grid(True, axis="y", zorder=0)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("---")
    with st.expander("🔍  Preview dataset (first 50 rows)"):
        st.dataframe(
            df.head(50).style.background_gradient(subset=L_COLS, cmap="YlGn"),
            use_container_width=True,
        )