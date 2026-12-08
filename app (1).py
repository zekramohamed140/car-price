import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BLACK, MAROON, DARK_RED, RED = "#000000", "#830000", "#BC0202", "#FF0000"
HEADER = "#F5F5F5"

st.set_page_config(page_title="Used Car Price Predictor", page_icon="🚗", layout="wide")

st.markdown(
    f"""
    <style>
      .stApp {{ background: {BLACK}; }}
      h1, h2, h3, h4, [data-testid="stHeading"], [data-testid="stHeading"] * {{ color: {HEADER} !important; }}
      [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {{ color: {HEADER} !important; opacity: 0.8; }}
      div[data-testid="stForm"] {{ border: 1px solid {DARK_RED}; border-radius: 12px;
                                   background: {BLACK}; }}
      .stButton > button, div[data-testid="stFormSubmitButton"] > button {{
          background: {DARK_RED}; color: white; border: 1px solid {RED};
          border-radius: 8px; font-weight: 600; width: 100%; }}
      .stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {{
          background: {RED}; border-color: {RED}; color: white; }}
      .price-card {{ background: linear-gradient(135deg, {MAROON}, {DARK_RED});
                     border: 1px solid {RED}; border-radius: 14px; padding: 24px;
                     text-align: center; margin-top: 12px; }}
      .price-card .label {{ color: #f3c2c2; font-size: 0.95rem; }}
      .price-card .value {{ color: white; font-size: 2.6rem; font-weight: 700; }}
      .price-card .range {{ color: #f3c2c2; font-size: 0.95rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_assets():
    model = joblib.load("model.joblib")
    with open("options.json") as f:
        opts = json.load(f)
    with open("metrics.json") as f:
        metrics = json.load(f)
    return model, opts, metrics


model, opts, metrics = load_assets()
rng = opts["numeric_ranges"]

st.title("🚗 Used Car Price Predictor")
st.caption("Estimate the resale price of a used car in India (₹) from its details.")

# Make / Model sit outside the form so the Model list updates when Make changes.
c1, c2 = st.columns(2)
make = c1.selectbox("Make", opts["Make"])
model_name = c2.selectbox("Model", opts["Models by Make"][make])

specs = opts["Model specs"].get(model_name, {})
defaults = opts["Model defaults"].get(model_name, {})


def spec(col, cast=float):
    v = specs.get(col)
    return cast(v if v is not None else rng[col]["median"])


def idx(col, default):
    choices = opts[col]
    return choices.index(default) if default in choices else 0


with st.form("car_form"):
    st.subheader("Usage")
    a, b, c = st.columns(3)
    year = a.number_input("Year", int(rng["Year"]["min"]), 2026, 2017, step=1)
    km = b.number_input("Kilometers driven", 0, 2_000_000, 50_000, step=1000)
    owner = c.selectbox("Owner", opts["Owner"], index=idx("Owner", "First"))

    d, e, f = st.columns(3)
    location = d.selectbox("Location", opts["Location"])
    color = e.selectbox("Color", opts["Color"])
    seller = f.selectbox("Seller type", opts["Seller Type"], index=idx("Seller Type", "Individual"))

    st.subheader("Mechanics")
    g, h, i = st.columns(3)
    fuel = g.selectbox("Fuel type", opts["Fuel Type"],
                       index=idx("Fuel Type", defaults.get("Fuel Type")))
    trans = h.selectbox("Transmission", opts["Transmission"],
                        index=idx("Transmission", defaults.get("Transmission")))
    drive = i.selectbox("Drivetrain", opts["Drivetrain"],
                        index=idx("Drivetrain", defaults.get("Drivetrain")))

    j, k, l = st.columns(3)
    engine = j.number_input("Engine (cc)", 500.0, 7000.0, spec("Engine"), step=50.0)
    power = k.number_input("Max power (bhp)", 20.0, 800.0, spec("Max Power"), step=1.0)
    torque = l.number_input("Max torque (Nm)", 20.0, 1500.0, spec("Max Torque"), step=1.0)

    st.subheader("Dimensions")
    m, n, o = st.columns(3)
    length = m.number_input("Length (mm)", 2500.0, 6000.0, spec("Length"), step=10.0)
    width = n.number_input("Width (mm)", 1300.0, 2300.0, spec("Width"), step=10.0)
    height = o.number_input("Height (mm)", 1000.0, 2500.0, spec("Height"), step=10.0)

    p, q = st.columns(2)
    seats = p.number_input("Seating capacity", 2, 10, int(spec("Seating Capacity")), step=1)
    tank = q.number_input("Fuel tank (L)", 15.0, 120.0, spec("Fuel Tank Capacity"), step=1.0)

    submitted = st.form_submit_button("Predict price")

if submitted:
    row = pd.DataFrame([{
        "Make": make, "Model": model_name, "Year": year, "Kilometer": km,
        "Fuel Type": fuel, "Transmission": trans, "Location": location,
        "Color": color, "Owner": owner, "Seller Type": seller, "Engine": engine,
        "Max Power": power, "Max Torque": torque, "Drivetrain": drive,
        "Length": length, "Width": width, "Height": height,
        "Seating Capacity": seats, "Fuel Tank Capacity": tank,
    }])
    price = float(np.expm1(model.predict(row)[0]))
    mape = metrics["results"][metrics["best"]]["MAPE_pct"] / 100
    lo, hi = price * (1 - mape), price * (1 + mape)
    st.markdown(
        f"""<div class="price-card">
              <div class="label">Estimated price</div>
              <div class="value">₹ {price:,.0f}</div>
              <div class="range">Typical range: ₹ {lo:,.0f} – ₹ {hi:,.0f}</div>
            </div>""",
        unsafe_allow_html=True,
    )

with st.expander("About the model"):
    r = metrics["results"][metrics["best"]]
    st.write(
        f"Model: **{metrics['best']}** trained on {metrics['n_rows']:,} listings "
        f"(log-price target). Held-out test: R² = {r['R2_log']:.3f} (log scale), "
        f"MAE ≈ ₹{r['MAE_price']:,.0f}, MAPE ≈ {r['MAPE_pct']:.1f}%."
    )
