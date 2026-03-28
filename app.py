"""OptiPrice India — Neural-Augmented Options Pricing Engine for Indian Equities."""

import streamlit as st

from src.data.yahoo_fetcher import compute_historical_volatility
from src.models import GreeksResult, PricingResult
from src.models.bayesian_tree import greeks as bayes_greeks
from src.models.bayesian_tree import price as bayes_price
from src.models.black_scholes import greeks as bs_greeks
from src.models.black_scholes import price as bs_price
from src.ui.charts import (
    create_convergence_plot,
    create_greeks_radar,
    create_posterior_histogram,
    create_price_comparison_bar,
)
from src.ui.components import render_greeks_table, render_price_card
from src.ui.sidebar import render_sidebar
from src.ui.styles import inject_custom_css
from src.utils.config import BAYESIAN_COLOR, BS_COLOR, VOLATILITY_LOOKBACK_OPTIONS

st.set_page_config(
    page_title="OptiPrice India",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

st.title("OptiPrice India")
st.caption("Neural-Augmented Options Pricing Engine for Indian Equities")

# ── Sidebar: stock selection + configuration ──
ctx = render_sidebar()

# ── Main content area ──
if not ctx["symbol"] or not ctx["stock_data"]:
    st.markdown(
        "👈 **Search and select a stock** from the sidebar to begin pricing options."
    )
    st.stop()

if not ctx["submitted"]:
    st.info(
        f"Selected: **{ctx['symbol']}** — "
        f"₹{ctx['stock_data']['current_price']:,.2f}. "
        "Configure options in the sidebar and click **Calculate**."
    )
    st.stop()

# ── Run pricing models ──
S = ctx["stock_data"]["current_price"]
K = ctx["K"]
T = ctx["T"]
r = ctx["r"]
sigma = ctx["sigma"]
q = ctx["q"]
option_type = ctx["option_type"]

pricing_results: list[PricingResult] = []
greeks_results: list[GreeksResult] = []

# Black-Scholes (always runs)
with st.spinner("Computing Black-Scholes..."):
    bs_result = bs_price(S, K, T, r, sigma, q, option_type)
    bs_greeks_result = bs_greeks(S, K, T, r, sigma, q, option_type)
    pricing_results.append(bs_result)
    greeks_results.append(bs_greeks_result)

# Bayesian Binomial Tree
with st.spinner("Computing Bayesian Binomial Tree..."):
    # Build vol_history from multiple lookback windows
    vol_history: list[float] | None = None
    hist = ctx.get("historical")
    if hist is not None and not hist.empty and "Close" in hist.columns:
        vol_history = [
            compute_historical_volatility(hist["Close"], window=w)
            for w in VOLATILITY_LOOKBACK_OPTIONS
        ]

    bayes_result = bayes_price(
        S, K, T, r, sigma, q, option_type, vol_history=vol_history,
    )
    bayes_greeks_result = bayes_greeks(S, K, T, r, sigma, q, option_type)
    pricing_results.append(bayes_result)
    greeks_results.append(bayes_greeks_result)

# ── Display results ──
st.markdown("---")

# Price cards row
st.subheader("Option Prices")
cols = st.columns(3)

with cols[0]:
    render_price_card(bs_result, bs_greeks_result, BS_COLOR, "card-bs")

with cols[1]:
    render_price_card(bayes_result, bayes_greeks_result, BAYESIAN_COLOR, "card-bayesian")

# Placeholder for NN (Phase 4)
with cols[2]:
    st.markdown(
        '<div class="model-card card-nn" style="opacity:0.3;">'
        '<div style="font-size:0.70rem; text-transform:uppercase; letter-spacing:0.08em; '
        'color:#8888a0;">Neural Ensemble</div>'
        '<div style="font-size:1.2rem; color:#8888a0;">Coming in Phase 4</div>'
        '</div>',
        unsafe_allow_html=True,
    )

st.markdown("---")

# Tabs for detailed views
tab_prices, tab_greeks, tab_bayesian = st.tabs(["Prices", "Greeks", "Bayesian"])

with tab_prices:
    st.plotly_chart(
        create_price_comparison_bar(pricing_results),
        use_container_width=True,
    )

with tab_greeks:
    render_greeks_table(greeks_results)
    st.plotly_chart(
        create_greeks_radar(greeks_results),
        use_container_width=True,
    )

with tab_bayesian:
    if bayes_result.posterior_samples is not None and bayes_result.confidence_interval is not None:
        st.plotly_chart(
            create_posterior_histogram(
                bayes_result.posterior_samples,
                bayes_result.price,
                bayes_result.confidence_interval,
            ),
            use_container_width=True,
        )

    # Convergence plot: run tree at various step counts
    from src.models.bayesian_tree import _crr_tree

    convergence_steps = [10, 20, 50, 100, 200, 500]
    convergence_data = [
        (steps, _crr_tree(S, K, T, r, sigma, q, option_type, steps))
        for steps in convergence_steps
    ]
    st.plotly_chart(
        create_convergence_plot(convergence_data, bs_result.price),
        use_container_width=True,
    )
