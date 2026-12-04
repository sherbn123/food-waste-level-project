import streamlit as st
import pandas as pd
import joblib
import os


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="FoodWise | Food Waste Prediction",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# MODEL PERFORMANCE
# =====================================================

MODEL_NAME = "Decision Tree"
ACCURACY = 92.31


# =====================================================
# PREMIUM PAGE DESIGN
# =====================================================

st.markdown("""
<style>

/* Import font */
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

/* Main page */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #F7F8F3 0%, #EEF3EF 55%, #E8F0EC 100%);
    color: #203B35;
}

.block-container {
    max-width: 1280px;
    padding-top: 2.2rem;
    padding-bottom: 2.5rem;
}

/* Main headings */
h1, h2, h3 {
    font-family: 'Manrope', sans-serif !important;
    color: #153F38 !important;
    letter-spacing: -0.5px;
}

h1 {
    font-weight: 800 !important;
    font-size: 2.65rem !important;
}

h2 {
    font-weight: 750 !important;
}

h3 {
    font-weight: 700 !important;
}

/* Body text */
p, label, .stCaption {
    color: #536B63;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #123F39 0%, #174D43 55%, #1C5A4A 100%);
    border-right: 1px solid rgba(255,255,255,0.08);
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] .stCaption {
    color: #F3F7F1 !important;
}

section[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.18);
}

/* Input labels */
div[data-testid="stWidgetLabel"] p {
    color: #284C42 !important;
    font-weight: 600;
}

/* Text and number input fields */
div[data-baseweb="input"] > div {
    background: #FFFFFF;
    border: 1px solid #D5E2DA;
    border-radius: 11px;
    transition: all 0.2s ease;
}

div[data-baseweb="input"] > div:focus-within {
    border: 1px solid #287B65;
    box-shadow: 0 0 0 3px rgba(40,123,101,0.12);
}

/* Select boxes */
div[data-baseweb="select"] > div {
    background: #FFFFFF;
    border: 1px solid #D5E2DA;
    border-radius: 11px;
}

div[data-baseweb="select"] > div:focus-within {
    border-color: #287B65;
    box-shadow: 0 0 0 3px rgba(40,123,101,0.12);
}

/* Primary action button */
.stButton > button {
    width: 100%;
    min-height: 54px;
    border: 1px solid #D6B66B;
    border-radius: 13px;
    background: linear-gradient(110deg, #174D43 0%, #24745F 58%, #2D8068 100%);
    color: #FFFFFF !important;
    font-family: 'Manrope', sans-serif;
    font-size: 16px;
    font-weight: 800;
    letter-spacing: 0.2px;
    box-shadow: 0 7px 18px rgba(23,77,67,0.20);
    transition: all 0.22s ease;
}

.stButton > button p {
    color: #FFFFFF !important;
    font-weight: 800;
}

.stButton > button:hover {
    background: linear-gradient(110deg, #103D35 0%, #1B6654 58%, #26745F 100%);
    border: 1px solid #E4C77E;
    color: #FFFFFF !important;
    box-shadow: 0 10px 24px rgba(23,77,67,0.28);
    transform: translateY(-2px);
}

.stButton > button:active {
    transform: translateY(0px);
    box-shadow: 0 4px 10px rgba(23,77,67,0.18);
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #FFFFFF 0%, #F7FAF6 100%);
    padding: 22px 24px;
    border-radius: 16px;
    border: 1px solid #DCE7DF;
    box-shadow: 0 5px 16px rgba(31,67,54,0.06);
}

div[data-testid="stMetricLabel"] {
    color: #60766C !important;
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    color: #174D43 !important;
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
}

/* Alerts / prediction messages */
div[data-testid="stAlert"] {
    border-radius: 13px;
    border: 1px solid rgba(30,70,55,0.10);
    padding: 15px 18px;
}

/* Dividers */
hr {
    border-color: #D7E3DA;
    margin-top: 1.2rem;
    margin-bottom: 1.2rem;
}

/* Footer text */
.footer-text {
    color: #71867C;
    text-align: center;
    font-size: 13px;
    padding: 12px 0 4px 0;
}

/* Responsive title */
@media (max-width: 700px) {
    h1 {
        font-size: 2rem !important;
    }
    .block-container {
        padding-top: 1rem;
    }
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD MODEL AND PREPROCESSOR
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

try:
    model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
    sc = joblib.load(os.path.join(BASE_DIR, "sc.pkl"))
    saved_columns = joblib.load(os.path.join(BASE_DIR, "columns.pkl"))

    feature_columns = [
        col for col in saved_columns
        if col != "Waste_Level"
    ]

except Exception as e:
    st.error(f"Unable to load model files: {e}")
    st.stop()


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:
    st.title("🌿 FoodWise")
    st.caption("SMART FOOD WASTE MANAGEMENT")

    st.divider()

    st.subheader("About the Project")
    st.write("""
    FoodWise is a Machine Learning application
    designed to predict food waste levels using
    inventory, storage and business information.
    """)

    st.divider()

    st.subheader("Project Objectives")
    st.write("🌱 Reduce food waste")
    st.write("📊 Understand waste patterns")
    st.write("📦 Improve inventory management")
    st.write("♻️ Encourage sustainability")

    st.divider()

    st.subheader("Technologies Used")
    st.write("🐍 Python")
    st.write("📊 Pandas")
    st.write("🤖 Machine Learning")
    st.write("🎨 Streamlit")

    st.divider()
    st.caption("Machine Learning Project")


# =====================================================
# MAIN HEADER
# =====================================================

st.title("🌿 FoodWise")
st.subheader("Intelligent Food Waste Prediction System")

st.write("""
A machine learning-based solution to understand and predict
food waste levels for smarter inventory management.
""")

st.success(
    "Make smarter inventory decisions. "
    "Reduce food waste. Build a sustainable future."
)

st.divider()


# =====================================================
# MODEL PERFORMANCE DASHBOARD
# =====================================================

st.header("📊 Model Performance")
st.write("Performance of the trained Machine Learning model.")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        label="Model Accuracy",
        value=f"{ACCURACY:.2f}%"
    )

with col2:
    st.metric(
        label="Algorithm Used",
        value=MODEL_NAME
    )

st.divider()


# =====================================================
# INVENTORY DETAILS
# =====================================================

st.header("📦 Inventory Information")
st.write("Enter the inventory details to predict the food waste level.")

col1, col2, col3 = st.columns(3)

with col1:
    Purchase_Quantity = st.number_input(
        "Purchase Quantity",
        min_value=0,
        value=100
    )

    Units_Sold = st.number_input(
        "Units Sold",
        min_value=0,
        value=80
    )

with col2:
    Remaining_Stock = st.number_input(
        "Remaining Stock",
        min_value=0,
        value=20
    )

    Shelf_Life_Days = st.number_input(
        "Shelf Life (Days)",
        min_value=0.0,
        value=5.0
    )

with col3:
    Storage_Temperature = st.number_input(
        "Storage Temperature",
        value=10.0
    )

    Daily_Demand = st.number_input(
        "Daily Demand",
        min_value=0.0,
        value=90.0
    )

st.divider()


# =====================================================
# FOOD AND BUSINESS INFORMATION
# =====================================================

st.header("🍎 Food & Business Information")

col4, col5 = st.columns(2)

with col4:
    Business_Type = st.selectbox(
        "Business Type",
        [
            "Cafeteria",
            "Cloud Kitchen",
            "Restaurant",
            "Supermarket"
        ]
    )

    Food_Category = st.selectbox(
        "Food Category",
        [
            "Bakery",
            "Dairy",
            "Fruits",
            "Meat",
            "Prepared Food",
            "Vegetables"
        ]
    )

with col5:
    Weather = st.selectbox(
        "Weather Condition",
        [
            "Cloudy",
            "Hot",
            "Rainy",
            "Sunny"
        ]
    )

    Promotion = st.selectbox(
        "Promotion Available",
        [
            "No",
            "Yes"
        ]
    )

st.divider()


# =====================================================
# PREDICTION
# =====================================================

st.header("🤖 Food Waste Prediction")

st.write(
    "Enter the details above and generate a prediction "
    "using the trained Machine Learning model."
)

if st.button("🌿  PREDICT FOOD WASTE LEVEL", use_container_width=True):

    input_data = pd.DataFrame({
        "Purchase_Quantity": [Purchase_Quantity],
        "Units_Sold": [Units_Sold],
        "Remaining_Stock": [Remaining_Stock],
        "Shelf_Life_Days": [Shelf_Life_Days],
        "Storage_Temperature": [Storage_Temperature],
        "Daily_Demand": [Daily_Demand],
        "Business_Type": [Business_Type],
        "Food_Category": [Food_Category],
        "Promotion": [Promotion],
        "Weather": [Weather]
    })


    # ---------------- ENCODING ----------------

    input_data = pd.get_dummies(
        input_data,
        columns=[
            "Business_Type",
            "Food_Category",
            "Promotion",
            "Weather"
        ],
        drop_first=True,
        dtype=int
    )


    # ---------------- FEATURE MATCHING ----------------

    input_data = input_data.reindex(
        columns=feature_columns,
        fill_value=0
    )


    # ---------------- FEATURE COUNT CHECK ----------------

    if input_data.shape[1] != sc.n_features_in_:

        st.error(
            f"""
            Feature mismatch!

            Input features: {input_data.shape[1]}

            Scaler expects: {sc.n_features_in_}

            Please check your Colab training columns
            and saved columns.pkl file.
            """
        )

    else:

        try:

            # ---------------- SCALING ----------------

            input_scaled = sc.transform(input_data.values)


            # ---------------- PREDICTION ----------------

            prediction = model.predict(input_scaled)
            result = str(prediction[0])


            # ---------------- DISPLAY FINAL RESULT ----------------

            st.divider()
            st.subheader("🌱 Your Final Prediction")

            if result.lower() == "low":

                st.success("🟢 LOW FOOD WASTE LEVEL")
                st.markdown("### Excellent! 🌿")
                st.write(
                    "The predicted food waste level is low. "
                    "Continue maintaining proper inventory management practices."
                )

            elif result.lower() == "medium":

                st.warning("🟡 MEDIUM FOOD WASTE LEVEL")
                st.markdown("### Attention Needed! ⚠️")
                st.write(
                    "The predicted food waste level is medium. "
                    "Consider improving stock monitoring and demand planning."
                )

            elif result.lower() == "high":

                st.error("🔴 HIGH FOOD WASTE LEVEL")
                st.markdown("### Action Required! 🚨")
                st.write(
                    "The predicted food waste level is high. "
                    "Review purchasing, storage and inventory management practices."
                )

            else:

                st.info(f"🌿 Predicted Food Waste Level: {result}")

            st.balloons()

        except Exception as e:
            st.error(f"Prediction error: {e}")


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    '<div class="footer-text">'
    '🌿 <b>FoodWise – Food Waste Prediction System</b><br><br>'
    'Machine Learning | Data Science | Sustainability<br>'
    'Building a smarter and greener future.'
    '</div>',
    unsafe_allow_html=True
)
