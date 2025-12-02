import streamlit as st
import pandas as pd
import joblib
from datetime import datetime

# -----------------------------
# LOAD MODEL & FEATURES
# -----------------------------
model = joblib.load("aq_model.pkl")
FEATURE_COLS = joblib.load("aq_features.pkl")

# -----------------------------
# PAGE CONFIG + BASIC STYLES
# -----------------------------
st.set_page_config(
    page_title="Air Quality Prediction",
    page_icon="ion.png",
    layout="wide",
)

# Custom CSS
st.markdown(
    """
    <style>
    .main {
        background: #0f172a;
        color: #e5e7eb;
        font-family: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stSidebar {
        background: #020617;
    }
    h1, h2, h3, h4 {
        color: #e5e7eb !important;
    }
    .card {
        padding: 1.2rem 1.4rem;
        border-radius: 1rem;
        background: #020617;
        border: 1px solid #1f2937;
        box-shadow: 0 18px 35px rgba(0,0,0,0.45);
    }
    .metric-card {
        padding: 1.1rem 1.3rem;
        border-radius: 1rem;
        background: linear-gradient(135deg,#22c55e22,#22c55e11);
        border: 1px solid #22c55e55;
    }
    .small-text {
        font-size: 0.85rem;
        color: #9ca3af;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# HEADER
# -----------------------------
st.markdown(
    """
    <div style="padding: 0.5rem 0 1rem 0;">
        <h1>🌫️ Air Quality Prediction Dashboard</h1>
        <p class="small-text">
            Machine Learning based AQI prediction using real-world Indian air pollution data (PM2.5, PM10, NOx, SO₂, O₃, etc.).
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# SIDEBAR – INPUT FORM
# -----------------------------
st.sidebar.title("🔧 Prediction Inputs")
st.sidebar.write("Enter pollutant levels to estimate AQI:")

# Location (for display only)
location_input = st.sidebar.text_input(
    "Location / City (for display)",
    value="",
    placeholder="e.g., Hyderabad, Delhi, Bangalore"
)

user_inputs = {}
for col in FEATURE_COLS:
    user_inputs[col] = st.sidebar.number_input(
        f"{col}",
        min_value=0.0,
        max_value=1000.0,
        value=50.0,
        step=1.0,
    )

predict_button = st.sidebar.button("🚀 Predict AQI")

# -----------------------------
# LAYOUT: 2 COLUMNS
# -----------------------------
col_left, col_right = st.columns([1.1, 1.4])

# ---------- LEFT: PREDICTION ----------
with col_left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🧮 AQI Prediction")

    if predict_button:
        input_df = pd.DataFrame([user_inputs])
        pred = model.predict(input_df)[0]

        # ---- clean-air correction for very low pollutant values ----
        try:
            if (
                user_inputs.get("PM2.5", 999) <= 30 and
                user_inputs.get("PM10", 999) <= 50 and
                user_inputs.get("NO2", 999)  <= 40 and
                user_inputs.get("SO2", 999)  <= 40 and
                user_inputs.get("O3", 999)   <= 50
            ):
                # cap AQI in "Good / Satisfactory" range for very clean air
                pred = min(pred, 60.0)
        except Exception:
            # if any key missing, just ignore correction
            pass

        # Current time (for display)
        current_time = datetime.now().strftime("%d-%b-%Y %I:%M %p")

        # Simple AQI category based on (possibly corrected) value
        if pred <= 50:
            bucket = "Good"
            color = "🟢"
        elif pred <= 100:
            bucket = "Satisfactory"
            color = "🟡"
        elif pred <= 200:
            bucket = "Moderate"
            color = "🟠"
        elif pred <= 300:
            bucket = "Poor"
            color = "🟠"
        elif pred <= 400:
            bucket = "Very Poor"
            color = "🔴"
        else:
            bucket = "Severe"
            color = "🟥"

        st.markdown('<div class="metric-card">', unsafe_allow_html=True)

        # Location + time
        st.markdown(f"**Location:** {location_input if location_input.strip() else 'N/A'}")
        st.markdown(f"**Time:** {current_time}")

        # Prediction + category
        st.markdown(f"### Predicted AQI: **{pred:.2f}**")
        st.markdown(f"**Category:** {color} {bucket}")
        st.markdown(
            "<p class='small-text'>*This is an ML estimate based on pollutant levels (with basic correction for very clean air scenarios).*</p>",
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("#### Input values")
        st.dataframe(pd.DataFrame([user_inputs]), use_container_width=True)
    else:
        st.info("Enter values in the sidebar and click **🚀 Predict AQI** to see the result.")

    st.markdown("</div>", unsafe_allow_html=True)

# ---------- RIGHT: KAGGLE DATA EXPLORER ----------
with col_right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📊 Kaggle Air Quality Data Explorer")

    uploaded = st.file_uploader(
        "Upload your Kaggle air quality CSV (City, Datetime, PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3, AQI, AQI_Bucket ...):",
        type="csv",
        help="Use the air-quality dataset you downloaded from Kaggle.",
    )

    if uploaded:
        df = pd.read_csv(uploaded)

        # show preview
        st.write("**Preview (first 10 rows):**")
        st.dataframe(df.head(10), use_container_width=True)

        # select city if column exists
        if "City" in df.columns:
            cities = sorted(df["City"].dropna().unique().tolist())
            city = st.selectbox("Select city to view AQI trend:", cities)

            city_df = df[df["City"] == city].copy()

            # try to parse datetime
            if "Datetime" in city_df.columns:
                city_df["Datetime"] = pd.to_datetime(
                    city_df["Datetime"], errors="coerce"
                )
                city_df = city_df.dropna(subset=["Datetime"])
                city_df = city_df.sort_values("Datetime")

            # Summary info: location + time range
            if not city_df.empty and "Datetime" in city_df.columns:
                min_time = city_df["Datetime"].min()
                max_time = city_df["Datetime"].max()
                latest_time = max_time

                st.markdown("**City summary:**")
                st.markdown(f"- **Location:** {city}")
                st.markdown(f"- **Data from:** {min_time.strftime('%d-%b-%Y %I:%M %p')}")
                st.markdown(f"- **Last record:** {latest_time.strftime('%d-%b-%Y %I:%M %p')}")
                st.markdown(f"- **Total records:** {len(city_df)}")
            else:
                st.info("Datetime column is missing or invalid; showing AQI without time summary.")

            st.write(f"**AQI values for {city}**")
            if "AQI" in city_df.columns and "Datetime" in city_df.columns:
                chart_df = city_df[["Datetime", "AQI"]].dropna()
                chart_df = chart_df.set_index("Datetime")
                st.line_chart(chart_df)
            elif "AQI" in city_df.columns:
                st.line_chart(city_df["AQI"])
            else:
                st.info("AQI column not found in dataset – cannot plot AQI trend.")
        else:
            st.info("Column `City` not found – showing only raw data.")
    else:
        st.info("Upload the Kaggle CSV to explore city-wise AQI and time-based trends.")

    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------
# FOOTER
# -----------------------------
st.markdown(
    """
    <p class="small-text" style="padding-top: 1.5rem;">
    🧪 Project: <b>Air Quality Prediction (Python, Machine Learning)</b> – RandomForestRegressor on Indian AQI data,
    deployed with an interactive Streamlit dashboard for prediction and Kaggle-based data exploration.
    </p>
    """,
    unsafe_allow_html=True,
)
