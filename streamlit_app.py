"""
NSE terminal: Streamlit front end (trading-app style)
=====================================================
Layout inspired by broker apps: a market strip on top, a watchlist on the left,
and a price chart with plain-language signal cards on the right.

It imports the analysis functions directly, so no separate API server is needed.
That is what lets Streamlit Community Cloud host the app for free:

    1. Push this repo to GitHub (streamlit_app.py, nse_analysis_api.py, requirements.txt).
    2. On share.streamlit.io, create an app from the repo and set the main file to streamlit_app.py.

Your watchlist and selected stock are saved in the page address (the URL), so
bookmarking the page keeps them.

Run it locally with:   streamlit run streamlit_app.py
"""

import html
import re
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from fastapi import HTTPException
from plotly.subplots import make_subplots

import nse_analysis_api as nse

st.set_page_config(page_title="NSE terminal", page_icon="📈", layout="wide", initial_sidebar_state="collapsed")

# Dark palette: deep navy background, bright green/red for price moves, blue-to-violet accent
BG, PANEL, CARD, LINE, GRID = "#0B0F17", "#121826", "#161E30", "#252F45", "#1E2740"
TEXT, MUTED = "#E6EAF2", "#8B95A7"
GAIN, LOSS, AMBER = "#26D07C", "#FF5C6C", "#F5B14C"
ACCENT, ACCENT2 = "#5B8DEF", "#8B6CFF"
IST = timezone(timedelta(hours=5, minutes=30))  # India has no daylight saving, so a fixed offset is exact

DEFAULT_WATCHLIST = ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "SBIN", "ITC"]
INDEX_TICKERS = {"NIFTY 50": "^NSEI", "SENSEX": "^BSESN", "BANK NIFTY": "^NSEBANK"}
RANGES = {"1M": 21, "3M": 63, "6M": 126, "1Y": 252, "2Y": 504}
SECTIONS = ["Technicals", "Fundamentals", "Risk", "Backtest"]
MAX_WATCHLIST = 25
SYMBOL_RE = re.compile(r"^[A-Z0-9&.\-]{1,20}$")

STRATEGY_LABELS = {
    "ma_cross": "Moving average crossover",
    "rsi_reversion": "RSI buy low, sell high",
    "macd_cross": "MACD crossover",
    "bollinger_bounce": "Bollinger band bounce",
}
SORT_LABELS = {
    "rsi_14": "RSI",
    "pct_of_52w_high": "Closeness to 52-week high",
    "adx_14": "Trend strength (ADX)",
    "macd_histogram": "MACD histogram",
    "bollinger_percent_b": "Bollinger %B",
    "return_1m_pct": "1-month return",
    "return_3m_pct": "3-month return",
    "current_price": "Price",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
.stApp {
    background:
        radial-gradient(900px 480px at 6% -8%, rgba(91,141,239,0.18), transparent 60%),
        radial-gradient(800px 440px at 100% 0%, rgba(139,108,255,0.14), transparent 60%),
        __BG__;
}
.stApp, .stMarkdown, .stButton button, input, textarea, [data-baseweb="select"] {
    font-family: 'Inter', -apple-system, 'Segoe UI', Roboto, sans-serif;
}
footer, #MainMenu {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 2.6rem; padding-bottom: 3rem; max-width: 1400px;}

.topbar {display:flex; align-items:center; gap:26px; padding:12px 18px; border:1px solid __LINE__; border-radius:14px;
         background: linear-gradient(135deg, rgba(91,141,239,0.12), rgba(139,108,255,0.07) 55%, rgba(255,255,255,0.01)), __PANEL__;
         margin-bottom:12px; flex-wrap:wrap; box-shadow:0 8px 28px rgba(0,0,0,0.35);}
.brand {font-weight:800; font-size:19px; letter-spacing:-0.02em; color:__TEXT__;}
.brand span {background:linear-gradient(90deg, __ACCENT__, __ACCENT2__); -webkit-background-clip:text;
             background-clip:text; color:transparent; font-weight:700;}
.indices {display:flex; gap:12px; flex:1; flex-wrap:wrap;}
.idx {display:flex; gap:9px; align-items:baseline; font-size:13px; padding:6px 12px; border-radius:10px;
      background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.06);}
.idx-name {color:__MUTED__; font-weight:500;}
.idx-val {font-weight:600; font-variant-numeric:tabular-nums; color:__TEXT__;}
.up {color:__GAIN__;} .down {color:__LOSS__;} .flat {color:__MUTED__;}
.chg {font-weight:600; font-variant-numeric:tabular-nums;}
.mkt {font-size:12px; font-weight:600; padding:5px 12px; border-radius:999px; border:1px solid __LINE__;
      color:__MUTED__; display:flex; align-items:center; gap:7px; white-space:nowrap; background:rgba(255,255,255,0.03);}
.mkt .dot {width:7px; height:7px; border-radius:50%; background:__MUTED__;}
.mkt.open {color:__GAIN__; border-color:rgba(38,208,124,0.4); background:rgba(38,208,124,0.10);}
.mkt.open .dot {background:__GAIN__; animation:pulse 1.8s infinite;}
@keyframes pulse {0%{box-shadow:0 0 0 0 rgba(38,208,124,0.55);} 70%{box-shadow:0 0 0 7px rgba(38,208,124,0);} 100%{box-shadow:0 0 0 0 rgba(38,208,124,0);}}

.panel-title {font-size:12px; font-weight:700; color:__MUTED__; text-transform:uppercase; letter-spacing:.08em; margin:2px 0 8px;}
.panel-title::before {content:''; display:inline-block; width:3px; height:12px; border-radius:2px; margin-right:8px;
                      background:linear-gradient(__ACCENT__, __ACCENT2__); vertical-align:-1px;}
.stock-head .sym {font-size:28px; font-weight:800; letter-spacing:-0.02em; color:__TEXT__;}
.stock-head .exch {font-size:11px; font-weight:600; color:__MUTED__; border:1px solid __LINE__;
                   border-radius:5px; padding:1px 7px; margin-left:9px; vertical-align:middle;}
.stock-head .px {font-size:34px; font-weight:700; font-variant-numeric:tabular-nums; margin-top:2px; color:__TEXT__;}
.stock-head .px .chg {font-size:15px; margin-left:12px; padding:4px 11px; border-radius:9px; vertical-align:middle;}
.stock-head .px .chg.up {background:rgba(38,208,124,0.14);}
.stock-head .px .chg.down {background:rgba(255,92,108,0.14);}
.stock-head .sub {font-size:12px; color:__MUTED__; margin-top:4px;}

.kpis {display:grid; grid-template-columns:repeat(auto-fit,minmax(112px,1fr)); gap:10px; margin:14px 0 10px;}
.kpi {border:1px solid __LINE__; border-radius:12px; padding:9px 13px; background:linear-gradient(180deg, __CARD__, __PANEL__);}
.kpi .l {font-size:11px; color:__MUTED__; font-weight:500; text-transform:uppercase; letter-spacing:.05em;}
.kpi .v {font-size:15px; font-weight:600; font-variant-numeric:tabular-nums; margin-top:3px; color:__TEXT__;}

.card {border:1px solid __LINE__; border-radius:14px; padding:15px 17px; margin-bottom:12px; min-height:128px;
       background:linear-gradient(180deg, __CARD__, __PANEL__); box-shadow:0 4px 18px rgba(0,0,0,0.25);
       transition:border-color .15s, transform .15s;}
.card:hover {border-color:rgba(91,141,239,0.55); transform:translateY(-1px);}
.card .t {font-size:12px; color:__MUTED__; font-weight:500;}
.card .n {font-size:23px; font-weight:700; margin:5px 0 7px; font-variant-numeric:tabular-nums; color:__TEXT__;}
.card .d {font-size:12px; color:__MUTED__; margin-top:9px; line-height:1.5;}
.pill {display:inline-block; font-size:12px; font-weight:600; padding:3px 10px; border-radius:999px;}
.pill.up {background:rgba(38,208,124,0.15); color:#3EE08F;}
.pill.down {background:rgba(255,92,108,0.15); color:#FF7A88;}
.pill.warn {background:rgba(245,177,76,0.15); color:__AMBER__;}
.pill.neutral {background:rgba(139,149,167,0.16); color:#B4BDCC;}
.summary {font-size:14px; margin:4px 0 14px; color:__TEXT__;}
.note {font-size:12px; color:__MUTED__;}
.banner {border-radius:10px; padding:10px 14px; font-size:13px; margin:0 0 12px;}
.banner.warn {background:rgba(245,177,76,0.10); color:#F5C97A; border:1px solid rgba(245,177,76,0.35);}

.stButton > button, [data-testid="stFormSubmitButton"] > button {
    border-radius:10px; font-weight:600; border:1px solid __LINE__; background:__CARD__; color:__TEXT__; transition:all .15s;}
.stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
    border-color:__ACCENT__; box-shadow:0 0 0 3px rgba(91,141,239,0.20); color:#fff;}
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primary"],
button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"] {
    background:linear-gradient(135deg, __ACCENT__, __ACCENT2__); border:none; color:#fff;}
[data-testid="stDataFrame"] {border:1px solid __LINE__; border-radius:12px; overflow:hidden;}
[data-testid="stExpander"] {border:1px solid __LINE__; border-radius:12px; background:__PANEL__;}
[data-testid="stForm"] {border:1px solid __LINE__; border-radius:14px; background:rgba(18,24,38,0.6);}
</style>
"""
for _k, _v in {"__BG__": BG, "__PANEL__": PANEL, "__CARD__": CARD, "__LINE__": LINE, "__TEXT__": TEXT, "__MUTED__": MUTED,
               "__GAIN__": GAIN, "__LOSS__": LOSS, "__AMBER__": AMBER, "__ACCENT__": ACCENT, "__ACCENT2__": ACCENT2}.items():
    CSS = CSS.replace(_k, _v)


# ── cached wrappers: one Yahoo download serves many clicks ─────────────────

@st.cache_data(ttl=120, show_spinner=False)
def run_quotes(tickers):
    return nse.compute_quotes(list(tickers))


@st.cache_data(ttl=900, show_spinner=False)
def run_analysis(symbol):
    return nse.analyze_stock(symbol)


@st.cache_data(ttl=900, show_spinner=False)
def run_backtest(symbol, strategy, years, capital, cost_pct, fast, slow, rsi_buy, rsi_sell):
    return nse.compute_backtest(symbol, strategy, years, capital, cost_pct, fast, slow, rsi_buy, rsi_sell)


@st.cache_data(ttl=900, show_spinner=False)
def run_screen(symbols, rsi_lt, rsi_gt, ma_trend, pct_52w_gt, adx_gt, macd_pos, sort_by, order, limit):
    return nse.compute_screen(list(symbols) if symbols else None, "large_caps", rsi_lt, rsi_gt, ma_trend,
                              pct_52w_gt, adx_gt, macd_pos, sort_by, order, limit)


@st.cache_data(ttl=900, show_spinner=False)
def run_risk(symbol, years):
    return nse.compute_risk(symbol, years)


def call(fn, *args):
    """Run a function and return (data, friendly_error). Never lets an exception reach the screen."""
    try:
        return fn(*args), None
    except HTTPException as e:
        return None, str(e.detail)
    except (nse.DataNotFound, nse.AnalysisInputError, nse.DataUnavailable) as e:
        return None, str(e)
    except Exception as e:
        return None, ("Something went wrong while loading data. Yahoo Finance may be busy, "
                      f"so try Refresh in a minute. (Details: {e})")


# ── small helpers ─────────────────────────────────────────────────────────

def esc(x):
    return html.escape(str(x))


def fmt(value, suffix="", digits=2):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "n/a"
    if isinstance(value, (int, float)):
        return f"{value:,.{digits}f}{suffix}"
    return f"{value}{suffix}"


def indian(n):
    """12345678 -> 1,23,45,678"""
    return nse._inr(n).replace("₹", "")


def cls_for(x):
    return "up" if x and x > 0 else "down" if x and x < 0 else "flat"


def normalize_symbol(raw):
    s = (raw or "").upper().strip()
    if s.endswith(".NS"):
        s = s[:-3]
    return s if SYMBOL_RE.match(s) else None


def market_status():
    now = datetime.now(IST)
    minutes = now.hour * 60 + now.minute
    is_open = now.weekday() < 5 and 9 * 60 + 15 <= minutes < 15 * 60 + 30
    return is_open, now


def pill(text, kind):
    return f"<span class='pill {kind}'>{esc(text)}</span>"


def card(title, number, pill_html, description):
    return (f"<div class='card'><div class='t'>{esc(title)}</div><div class='n'>{esc(number)}</div>"
            f"{pill_html}<div class='d'>{esc(description)}</div></div>")


def color_change(v):
    if isinstance(v, (int, float)) and not pd.isna(v):
        return f"color: {GAIN}" if v > 0 else f"color: {LOSS}" if v < 0 else ""
    return ""


def style_changes(df, cols, formats):
    styler = df.style.format(formats, na_rep="n/a")
    apply_map = getattr(styler, "map", None) or styler.applymap
    return apply_map(color_change, subset=cols)


# ── state, saved in the page address so a bookmark keeps it ──────────────

def init_state():
    qp = st.query_params
    if "watchlist" not in st.session_state:
        saved = [normalize_symbol(x) for x in (qp.get("w", "") or "").split(",")]
        wl = list(dict.fromkeys(s for s in saved if s))[:MAX_WATCHLIST]
        st.session_state.watchlist = wl or DEFAULT_WATCHLIST.copy()
    if "symbol" not in st.session_state:
        st.session_state.symbol = normalize_symbol(qp.get("s", "")) or st.session_state.watchlist[0]
    st.session_state.setdefault("wl_version", 0)
    st.session_state.setdefault("last_table_sel", None)
    st.session_state.setdefault("nav", "Watchlist")
    st.session_state.setdefault("section", "Technicals")
    st.session_state.setdefault("range", "6M")
    st.session_state.setdefault("ctype", "Line")
    st.session_state.setdefault("search_error", None)


def sync_url():
    st.query_params["s"] = st.session_state.symbol
    st.query_params["w"] = ",".join(st.session_state.watchlist)


def _on_search():
    raw = st.session_state.get("search_box", "")
    sym = normalize_symbol(raw)
    if sym:
        st.session_state.symbol = sym
        st.session_state.search_error = None
    elif raw.strip():
        st.session_state.search_error = f"'{html.escape(raw.strip()[:20])}' does not look like an NSE symbol. Try TCS or HDFCBANK."
    st.session_state.search_box = ""


def _toggle_watch(sym):
    wl = st.session_state.watchlist
    if sym in wl:
        wl.remove(sym)
    elif len(wl) < MAX_WATCHLIST:
        wl.append(sym)
    st.session_state.wl_version += 1
    st.session_state.last_table_sel = None


def _save_watchlist(key):
    parsed = [normalize_symbol(x) for x in re.split(r"[,\s]+", st.session_state.get(key, ""))]
    st.session_state.watchlist = list(dict.fromkeys(s for s in parsed if s))[:MAX_WATCHLIST]
    st.session_state.wl_version += 1
    st.session_state.last_table_sel = None


def _refresh():
    nse.expire_cache()
    st.cache_data.clear()
    st.session_state.pop("saw_stale", None)


def _open_stock(sym):
    st.session_state.symbol = sym
    st.session_state.nav = "Watchlist"


# ── top bar ───────────────────────────────────────────────────────────────

def render_topbar():
    is_open, now = market_status()
    quotes, _ = call(run_quotes, tuple(INDEX_TICKERS.values()))
    chips = ""
    for name, q in zip(INDEX_TICKERS, quotes or []):
        if q["ok"]:
            chips += (f"<div class='idx'><span class='idx-name'>{name}</span>"
                      f"<span class='idx-val'>{q['price']:,.2f}</span>"
                      f"<span class='chg {cls_for(q['change_pct'])}'>{q['change_pct']:+.2f}%</span></div>")
    if not chips:
        chips = "<span class='note'>Index levels are not available right now.</span>"
    status = "Market open" if is_open else "Market closed"
    st.markdown(
        f"<div class='topbar'><div class='brand'>NSE <span>terminal</span></div>"
        f"<div class='indices'>{chips}</div>"
        f"<div class='mkt {'open' if is_open else ''}'><span class='dot'></span>{status} · {now.strftime('%d %b, %H:%M')} IST</div></div>",
        unsafe_allow_html=True)


# ── watchlist panel ───────────────────────────────────────────────────────

def watchlist_panel():
    wl = st.session_state.watchlist
    st.markdown("<div class='panel-title'>Watchlist</div>", unsafe_allow_html=True)
    st.text_input("Search", key="search_box", placeholder="Search a symbol, e.g. TCS",
                  label_visibility="collapsed", on_change=_on_search)
    if st.session_state.search_error:
        st.caption(st.session_state.search_error)

    if not wl:
        st.info("Your watchlist is empty. Search for a stock above, then press Add to watchlist.")
    else:
        quotes, err = call(run_quotes, tuple(wl))
        if err:
            st.error(err)
        else:
            rows = [{"Symbol": q["symbol"], "Price": q.get("price"), "Change %": q.get("change_pct")} for q in quotes]
            df = pd.DataFrame(rows)
            event = st.dataframe(
                style_changes(df, ["Change %"], {"Price": "{:,.2f}", "Change %": "{:+.2f}%"}),
                hide_index=True, on_select="rerun", selection_mode="single-row",
                key=f"wl_table_{st.session_state.wl_version}", height=min(40 + 35 * len(df), 420))
            picked = list(event.selection.rows)
            sel_sym = df.iloc[picked[0]]["Symbol"] if picked else None
            if sel_sym and sel_sym != st.session_state.last_table_sel:
                st.session_state.symbol = sel_sym
            st.session_state.last_table_sel = sel_sym
            failed = [q["symbol"] for q in quotes if not q["ok"]]
            if failed:
                st.caption("No price found for: " + ", ".join(failed) + ". Check the spelling.")

    with st.expander("Edit watchlist"):
        key = f"wl_edit_{st.session_state.wl_version}"
        st.text_area("Symbols, separated by commas", value=", ".join(wl), key=key, height=90)
        st.button("Save watchlist", on_click=_save_watchlist, args=(key,))
        st.caption("Bookmark this page to keep your watchlist. It is saved in the page address.")


# ── stock panel ───────────────────────────────────────────────────────────

def polish(fig, height, legend_y=1.08):
    """Dark, transparent chart styling shared by every chart."""
    fig.update_layout(template="plotly_dark", height=height, margin=dict(l=0, r=0, t=8, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=MUTED, family="Inter, sans-serif"),
                      legend=dict(orientation="h", y=legend_y, x=0, font=dict(color=TEXT)),
                      hoverlabel=dict(bgcolor=CARD, bordercolor=LINE, font=dict(color=TEXT)))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=LINE)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


def build_chart(hist, n, kind, show_ma):
    close = hist["Close"]
    view = hist.tail(n)
    went_up = view["Close"].iloc[-1] >= view["Close"].iloc[0]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.03)
    y_range = None
    if kind == "Candles":
        fig.add_trace(go.Candlestick(x=view.index, open=view["Open"], high=view["High"], low=view["Low"],
                                     close=view["Close"], increasing_line_color=GAIN, decreasing_line_color=LOSS,
                                     name="Price"), row=1, col=1)
    else:
        floor = float(view["Close"].min()) * 0.985
        y_range = [floor, float(view["Close"].max()) * 1.01]
        fig.add_trace(go.Scatter(x=view.index, y=[floor] * len(view), mode="lines", line=dict(width=0),
                                 hoverinfo="skip", showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=view.index, y=view["Close"], mode="lines", name="Price", fill="tonexty",
                                 fillcolor="rgba(38,208,124,0.14)" if went_up else "rgba(255,92,108,0.14)",
                                 line=dict(color=GAIN if went_up else LOSS, width=2.4)), row=1, col=1)
    if show_ma:
        for window, color in ((50, AMBER), (200, ACCENT2)):
            ma = close.rolling(window).mean().loc[view.index]
            fig.add_trace(go.Scatter(x=view.index, y=ma, mode="lines", name=f"{window}-day average",
                                     line=dict(color=color, width=1.4)), row=1, col=1)
    if "Volume" in view.columns:
        colors = [GAIN if c >= o else LOSS for c, o in zip(view["Close"], view["Open"])]
        fig.add_trace(go.Bar(x=view.index, y=view["Volume"], marker_color=colors, opacity=0.45,
                             name="Volume", showlegend=False), row=2, col=1)
    polish(fig, 450)
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])], showgrid=False, rangeslider_visible=False)
    fig.update_yaxes(tickprefix="₹", row=1, col=1)
    if y_range:
        fig.update_yaxes(range=y_range, row=1, col=1)
    fig.update_yaxes(showgrid=False, row=2, col=1, showticklabels=False)
    fig.update_layout(hovermode="x unified")
    return fig


def stock_panel(symbol):
    hist, err = call(nse.get_history, nse._to_ticker(symbol), "2y")
    if err:
        st.error(err)
        st.button("Try again", on_click=_refresh, key="retry_stock")
        return
    if hist is None or len(hist) < 2:
        st.error(f"No price data found for {symbol}. Check the spelling, or search for another stock.")
        return

    last, prev = hist.iloc[-1], hist.iloc[-2]
    price, prev_close = float(last["Close"]), float(prev["Close"])
    change, change_pct = price - prev_close, (price / prev_close - 1) * 100
    c = cls_for(change)
    arrow = "▲" if change > 0 else "▼" if change < 0 else "–"
    in_wl = symbol in st.session_state.watchlist

    left, right = st.columns([4, 1.4])
    left.markdown(
        f"<div class='stock-head'><div class='sym'>{esc(symbol)}<span class='exch'>NSE</span></div>"
        f"<div class='px'>₹{price:,.2f}<span class='chg {c}'>{arrow} {abs(change):,.2f} ({change_pct:+.2f}%)</span></div>"
        f"<div class='sub'>Price as of {hist.index[-1].strftime('%d %b %Y')} · from Yahoo Finance, may be delayed</div></div>",
        unsafe_allow_html=True)
    right.button("★ In watchlist" if in_wl else "☆ Add to watchlist", key="star", on_click=_toggle_watch, args=(symbol,))

    year = hist.tail(252)
    kpis = [("Open", f"₹{last['Open']:,.2f}"), ("High", f"₹{last['High']:,.2f}"), ("Low", f"₹{last['Low']:,.2f}"),
            ("Prev. close", f"₹{prev_close:,.2f}"),
            ("Volume", indian(last["Volume"]) if pd.notna(last.get("Volume")) else "n/a"),
            ("52-week high", f"₹{year['High'].max():,.2f}"), ("52-week low", f"₹{year['Low'].min():,.2f}")]
    st.markdown("<div class='kpis'>" + "".join(
        f"<div class='kpi'><div class='l'>{l}</div><div class='v'>{v}</div></div>" for l, v in kpis) + "</div>",
        unsafe_allow_html=True)

    c1, c2, c3 = st.columns([3, 2, 2])
    rng = c1.segmented_control("Range", list(RANGES), key="range", label_visibility="collapsed") or "6M"
    kind = c2.segmented_control("Chart type", ["Line", "Candles"], key="ctype", label_visibility="collapsed") or "Line"
    show_ma = c3.toggle("Moving averages", value=False, key="show_ma")
    st.plotly_chart(build_chart(hist, RANGES[rng], kind, show_ma),
                    config={"displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"]})

    section = st.segmented_control("Section", SECTIONS, key="section", label_visibility="collapsed") or "Technicals"
    if section == "Technicals":
        show_technicals(symbol)
    elif section == "Fundamentals":
        show_fundamentals(symbol)
    elif section == "Risk":
        show_risk(symbol)
    else:
        show_backtest(symbol)


# ── sections ──────────────────────────────────────────────────────────────

def read_rsi(v):
    if v is None:
        return "n/a", "neutral"
    return ("Overbought", "warn") if v >= 70 else ("Oversold", "warn") if v <= 30 else ("Neutral", "neutral")


def show_technicals(symbol):
    data, err = call(run_analysis, symbol)
    if err:
        st.error(err)
        return
    if data["corporate_action_flag"]:
        st.markdown(f"<div class='banner warn'>{esc(data['corporate_action_note'])}</div>", unsafe_allow_html=True)
    t = data["technical"]

    rsi_text, rsi_kind = read_rsi(t["rsi_14"])
    trend = t["ma_trend"]
    adx = t["adx_14"]
    macd = t["macd_histogram"]
    pb = t["bollinger_percent_b"]
    near = t["pct_of_52w_high"]
    items = [
        ("RSI (14)", fmt(t["rsi_14"]), rsi_text, rsi_kind,
         "A 0 to 100 score of how fast the price moved lately. Above 70 can mean it ran up too fast; below 30, that it fell too fast."),
        ("Long-term trend", (trend or "n/a").capitalize(), (trend or "n/a").capitalize(),
         "up" if trend == "bullish" else "down" if trend == "bearish" else "neutral",
         "Bullish when the 50-day average price is above the 200-day average."),
        ("Trend strength (ADX)", fmt(adx), "Strong trend" if adx is not None and adx >= 25 else "Weak trend",
         "up" if adx is not None and adx >= 25 else "neutral",
         "Above about 25 means the stock is moving firmly in one direction, up or down."),
        ("Momentum (MACD histogram)", fmt(macd), "Momentum up" if macd is not None and macd > 0 else "Momentum down",
         "up" if macd is not None and macd > 0 else "down",
         "Above zero means buying pressure is currently stronger than selling pressure."),
        ("Bollinger %B", fmt(pb, digits=2),
         "Above upper band" if pb is not None and pb > 1 else "Below lower band" if pb is not None and pb < 0 else "Inside bands",
         "warn" if pb is not None and (pb > 1 or pb < 0) else "neutral",
         "Shows where the price sits within its usual range. Outside the bands is unusual."),
        ("Closeness to 52-week high", fmt(near, "%", 1),
         "Near the high" if near is not None and near >= 90 else "Well below the high" if near is not None and near < 70 else "In between",
         "up" if near is not None and near >= 90 else "down" if near is not None and near < 70 else "neutral",
         "At 90%, a stock that peaked at ₹100 now trades at ₹90."),
    ]
    counts = {"up": 0, "down": 0, "warn": 0, "neutral": 0}
    for _, _, _, kind, _ in items:
        counts[kind] += 1
    st.markdown(
        f"<div class='summary'><b>Signal summary:</b> {pill(str(counts['up']) + ' positive', 'up')} "
        f"{pill(str(counts['down']) + ' negative', 'down')} {pill(str(counts['warn'] + counts['neutral']) + ' neutral or caution', 'neutral')}</div>",
        unsafe_allow_html=True)
    for row in (items[:3], items[3:]):
        cols = st.columns(3)
        for col, (title, number, text, kind, desc) in zip(cols, row):
            col.markdown(card(title, number, pill(text, kind), desc), unsafe_allow_html=True)
    st.caption("A plain-language reading of standard indicators. It is not a recommendation to buy or sell.")


def show_fundamentals(symbol):
    data, err = call(run_analysis, symbol)
    if err:
        st.error(err)
        return
    f = data["fundamentals"]
    cap = f.get("market_cap_cr")
    items = [
        ("Market cap", f"₹{indian(cap)} Cr" if cap else "n/a", "The total value of all the company's shares."),
        ("Earnings growth, year on year", fmt(f.get("yoy_earnings_growth_pct"), "%"),
         "How much profit grew compared with the same quarter last year."),
        ("Revenue growth, year on year", fmt(f.get("yoy_revenue_growth_pct"), "%"),
         "How much sales grew compared with the same quarter last year."),
        ("Operating margin", fmt(f.get("operating_margin_pct"), "%"),
         "Of every ₹100 of sales, this much is left after running costs, before interest and tax."),
        ("Net margin", fmt(f.get("net_margin_pct"), "%"),
         "Of every ₹100 of sales, this much finally becomes profit."),
        ("Return on equity", fmt(f.get("roe_pct"), "%"),
         "Profit earned on every ₹100 of shareholders' money. Annualised from one quarter, so a rough guide."),
        ("Debt to equity", fmt(f.get("debt_to_equity")),
         "Borrowed money compared with the owners' money. Lower means less debt."),
    ]
    for start in range(0, len(items), 3):
        cols = st.columns(3)
        for col, (title, number, desc) in zip(cols, items[start:start + 3]):
            col.markdown(card(title, number, "", desc), unsafe_allow_html=True)
    st.caption("Figures come from the latest quarterly statements on Yahoo Finance and can be incomplete for some companies.")


def show_risk(symbol):
    years = st.slider("Look-back period (years)", 1, 5, 3, key="risk_years")
    d, err = call(run_risk, symbol, years)
    if err:
        st.error(err)
        return
    beta_kind = "warn" if d["beta"] > 1.2 else "up" if d["beta"] < 0.8 else "neutral"
    items = [
        ("Beta vs Nifty 50", fmt(d["beta"]), d["beta_note"], "neutral" if beta_kind == "neutral" else beta_kind),
        ("Yearly volatility", fmt(d["annual_volatility_pct"], "%"),
         f"How much the price swings in a year. The Nifty 50 swung {fmt(d['nifty_annual_volatility_pct'], '%')}.", "neutral"),
        ("Worst fall", fmt(d["max_drawdown_pct"], "%"),
         f"The deepest drop from a peak, between {d['max_drawdown_peak_date']} and {d['max_drawdown_trough_date']}.", "neutral"),
        ("Sharpe ratio", fmt(d["sharpe"]), "Return earned for each unit of risk. Higher is better.", "neutral"),
    ]
    cols = st.columns(4)
    for col, (title, number, desc, kind) in zip(cols, items):
        col.markdown(card(title, number, "", desc), unsafe_allow_html=True)
    st.write(d["bad_day_note"])

    rel = {k: v for k, v in d["relative_performance"].items() if v}
    if rel:
        labels = {"1m": "1 month", "3m": "3 months", "6m": "6 months", "1y": "1 year"}
        fig = go.Figure()
        fig.add_trace(go.Bar(x=[labels[k] for k in rel], y=[v["stock_pct"] for v in rel.values()],
                             name=d["symbol"].replace(".NS", ""), marker_color=ACCENT))
        fig.add_trace(go.Bar(x=[labels[k] for k in rel], y=[v["nifty_pct"] for v in rel.values()],
                             name="Nifty 50", marker_color="#4A5670"))
        polish(fig, 300, legend_y=1.12)
        fig.update_layout(barmode="group", yaxis_title="Return (%)")
        st.plotly_chart(fig)
        latest_key, latest = list(rel.items())[-1]
        gap = latest["outperformance_pts"]
        st.write(f"Over {labels[latest_key]}, the stock is {abs(gap):.1f} percentage points "
                 f"{'ahead of' if gap >= 0 else 'behind'} the Nifty 50.")

    atr = d["atr"]
    if atr:
        st.markdown("<div class='panel-title' style='margin-top:14px'>Stop-loss guide</div>", unsafe_allow_html=True)
        cols = st.columns(3)
        cols[0].markdown(card("Typical daily swing (ATR)", f"₹{atr['atr_14']:,.2f}", "",
                              f"About {atr['atr_pct_of_price']}% of the price."), unsafe_allow_html=True)
        cols[1].markdown(card("Stop-loss at 2 × ATR", f"₹{atr['stop_loss_2x_atr']:,.2f}", "",
                              "Two typical swings below today's price, so ordinary noise is less likely to trigger it."),
                         unsafe_allow_html=True)
        cols[2].markdown(card("Distance from price", fmt(atr["stop_distance_pct"], "%"), "",
                              f"On ₹100 invested, the stop sits about ₹{atr['stop_distance_pct']:.1f} below."),
                         unsafe_allow_html=True)


def show_backtest(symbol):
    st.write("Test a trading rule on past prices to see what your money would have become, and how bumpy the ride was.")
    with st.form("backtest_form"):
        c1, c2, c3 = st.columns(3)
        strategy = c1.selectbox("Rule", list(STRATEGY_LABELS), format_func=STRATEGY_LABELS.get)
        years = c2.slider("History (years)", 1, 10, 5)
        capital = c3.number_input("Starting money (₹)", min_value=1000, value=100000, step=10000)
        c4, c5, c6, c7, c8 = st.columns(5)
        cost = c4.number_input("Cost per trade (%)", min_value=0.0, max_value=2.0, value=0.1, step=0.05,
                               help="Brokerage, taxes and slippage together, charged on every buy and sell.")
        fast = c5.number_input("Fast average (days)", min_value=5, max_value=100, value=50, help="Used by the moving average rule.")
        slow = c6.number_input("Slow average (days)", min_value=20, max_value=300, value=200, help="Used by the moving average rule.")
        rsi_buy = c7.number_input("Buy below RSI", min_value=5, max_value=50, value=30, help="Used by the RSI rule.")
        rsi_sell = c8.number_input("Sell above RSI", min_value=50, max_value=95, value=70, help="Used by the RSI rule.")
        submitted = st.form_submit_button("Run backtest", type="primary")

    if submitted:
        with st.spinner("Replaying the rule on past prices..."):
            data, err = call(run_backtest, symbol, strategy, years, float(capital), cost,
                             int(fast), int(slow), float(rsi_buy), float(rsi_sell))
        st.session_state["backtest"] = {"symbol": symbol, "data": data, "err": err}

    result = st.session_state.get("backtest")
    if not result or result["symbol"] != symbol:
        return
    if result["err"]:
        st.error(result["err"])
        return

    d = result["data"]
    st.subheader(f"{symbol}: {STRATEGY_LABELS[d['strategy']]}")
    (st.success if d["beat_buy_and_hold"] else st.info)(d["summary"])
    names = [("This rule", d["strategy_stats"]), ("Buy and hold", d["buy_hold_stats"]), ("Nifty 50", d["nifty_stats"])]
    table = [{"": n, "Final value (₹)": fmt(s["final_value"], digits=0), "Total return (%)": fmt(s["total_return_pct"]),
              "Yearly return (%)": fmt(s["cagr_pct"]), "Worst fall (%)": fmt(s["max_drawdown_pct"]),
              "Sharpe ratio": fmt(s["sharpe"])} for n, s in names if s]
    st.dataframe(pd.DataFrame(table), hide_index=True)

    ss = d["strategy_stats"]
    cols = st.columns(4)
    cols[0].markdown(card("Trades", str(ss["trades"]), "", "Number of buys and sells made."), unsafe_allow_html=True)
    cols[1].markdown(card("Winning trades", fmt(ss["win_rate_pct"], "%", 0), "", "Share of finished trades that made money."), unsafe_allow_html=True)
    cols[2].markdown(card("Average trade", fmt(ss["avg_trade_pct"], "%"), "", "Typical profit or loss per finished trade."), unsafe_allow_html=True)
    cols[3].markdown(card("Time invested", fmt(ss["time_invested_pct"], "%", 0), "", "Share of days the money was in the stock, not cash."), unsafe_allow_html=True)

    curve = pd.DataFrame(d["equity_curve"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curve["date"], y=curve["strategy"], name="This rule", line=dict(width=2.6, color=GAIN)))
    fig.add_trace(go.Scatter(x=curve["date"], y=curve["buy_hold"], name="Buy and hold", line=dict(width=1.6, color=AMBER)))
    if curve["nifty"].notna().any():
        fig.add_trace(go.Scatter(x=curve["date"], y=curve["nifty"], name="Nifty 50", line=dict(width=1.4, dash="dot", color=MUTED)))
    polish(fig, 400, legend_y=1.1)
    fig.update_layout(yaxis_title="Value of your money (₹)")
    st.plotly_chart(fig)

    with st.expander(f"All trades ({len(d['trades'])})"):
        if d["trades"]:
            st.dataframe(pd.DataFrame(d["trades"]), hide_index=True)
        else:
            st.write("The rule never triggered a trade in this period.")
    with st.expander("How this was calculated"):
        for line in d["assumptions"]:
            st.write(f"- {line}")


# ── screener page ─────────────────────────────────────────────────────────

def show_screener():
    st.markdown("<div class='panel-title'>Screener</div>", unsafe_allow_html=True)
    st.write("Scan many stocks at once and keep only those that pass every filter you set.")
    with st.form("screen_form"):
        source = st.radio("Stocks to scan", ["Built-in large-cap list", "My own symbols"], horizontal=True)
        own = st.text_area("Your symbols, separated by commas", placeholder="TCS, INFY, WIPRO, HDFCBANK",
                           help="Only used when 'My own symbols' is selected. Up to 100 symbols.", height=70)
        c1, c2, c3 = st.columns(3)
        rsi_range = c1.slider("RSI between", 0, 100, (0, 100), help="Below 30 is often called oversold; above 70, overbought.")
        trend = c2.selectbox("Long-term trend", ["Any", "bullish", "bearish"])
        near_high = c3.slider("At least this close to the 52-week high (%)", 0, 100, 0)
        c4, c5, c6 = st.columns(3)
        adx_min = c4.slider("Trend strength (ADX) at least", 0, 60, 0)
        macd_pos = c5.checkbox("MACD histogram above zero")
        limit = c6.number_input("Show up to", min_value=5, max_value=100, value=20, step=5)
        c7, c8 = st.columns(2)
        sort_by = c7.selectbox("Sort by", list(SORT_LABELS), format_func=SORT_LABELS.get)
        order = c8.radio("Order", ["Lowest first", "Highest first"], horizontal=True)
        submitted = st.form_submit_button("Scan", type="primary")

    if submitted:
        symbols = tuple(s for s in (normalize_symbol(x) for x in re.split(r"[,\s]+", own)) if s) if source == "My own symbols" else ()
        if source == "My own symbols" and not symbols:
            st.session_state["screen"] = {"data": None, "err": "Type at least one symbol, or switch to the built-in list."}
        else:
            with st.spinner("Scanning stocks. The first scan can take up to a minute..."):
                data, err = call(run_screen, symbols,
                                 rsi_range[1] if rsi_range[1] < 100 else None,
                                 rsi_range[0] if rsi_range[0] > 0 else None,
                                 None if trend == "Any" else trend,
                                 near_high if near_high > 0 else None,
                                 adx_min if adx_min > 0 else None,
                                 macd_pos, sort_by, "asc" if order == "Lowest first" else "desc", int(limit))
            st.session_state["screen"] = {"data": data, "err": err}

    result = st.session_state.get("screen")
    if not result:
        return
    if result["err"]:
        st.error(result["err"])
        return

    d = result["data"]
    st.write(f"Scanned **{d['scanned']}** stocks, **{d['matched']}** passed your filters. Select a row to open that stock.")
    if d["results"]:
        df = pd.DataFrame(d["results"])
        df["symbol"] = df["symbol"].str.replace(".NS", "", regex=False)
        df = df.rename(columns={
            "symbol": "Symbol", "current_price": "Price (₹)", "rsi_14": "RSI", "ma_trend": "Trend",
            "adx_14": "ADX", "pct_of_52w_high": "% of 52-week high", "macd_histogram": "MACD histogram",
            "bollinger_percent_b": "Bollinger %B", "return_1m_pct": "1-month (%)", "return_3m_pct": "3-month (%)",
            "corporate_action_flag": "Check split or demerger"})
        event = st.dataframe(
            style_changes(df, ["1-month (%)", "3-month (%)"], {"Price (₹)": "{:,.2f}", "1-month (%)": "{:+.2f}", "3-month (%)": "{:+.2f}"}),
            hide_index=True, on_select="rerun", selection_mode="single-row", key="screen_table")
        picked = list(event.selection.rows)
        if picked:
            sym = df.iloc[picked[0]]["Symbol"]
            st.button(f"Open {sym}", type="primary", on_click=_open_stock, args=(sym,))
    else:
        st.info("No stock passed every filter. Loosen one or two filters and scan again.")
    if d["failed"]:
        with st.expander(f"{len(d['failed'])} symbols could not be loaded"):
            st.write(", ".join(f.replace(".NS", "") for f in d["failed"]))
            st.caption("Usually a renamed ticker, a recent listing with under a year of history, or Yahoo Finance being busy.")
    st.caption("The built-in list is a starting point close to the Nifty 50, not the official index. Edit UNIVERSES in nse_analysis_api.py to change it.")


# ── page ──────────────────────────────────────────────────────────────────

st.markdown(CSS, unsafe_allow_html=True)
init_state()
nse.reset_stale_flag()

render_topbar()
banner = st.empty()

nav_col, refresh_col = st.columns([6, 1.2])
nav = nav_col.segmented_control("Page", ["Watchlist", "Screener"], key="nav", label_visibility="collapsed") or "Watchlist"
refresh_col.button("↻ Refresh data", on_click=_refresh, help="Fetch the latest prices from Yahoo Finance.")

if nav == "Watchlist":
    left, main = st.columns([1.05, 3], gap="large")
    with left:
        watchlist_panel()
    with main:
        stock_panel(st.session_state.symbol)
else:
    show_screener()

status = nse.data_status()
if status["stale"]:
    st.session_state["saw_stale"] = status["last_ok"]
if "saw_stale" in st.session_state:
    when = st.session_state["saw_stale"]
    stamp = datetime.fromtimestamp(when, IST).strftime("%H:%M") if when else "earlier"
    banner.markdown(
        f"<div class='banner warn'>Yahoo Finance is slow right now, so some figures come from a saved copy "
        f"(last refreshed around {stamp} IST). Press Refresh data to try again.</div>", unsafe_allow_html=True)

st.markdown("<div class='note' style='margin-top:24px'>Prices come from Yahoo Finance and can be delayed. "
            "This is an educational tool, not investment advice.</div>", unsafe_allow_html=True)
sync_url()
