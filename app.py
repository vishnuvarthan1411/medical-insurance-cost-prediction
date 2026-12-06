
import streamlit as st
import pandas as pd
import joblib

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="InsureAI Dashboard",
    page_icon="🏥",
    layout="wide"
)

# ---------------- CSS DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background: #202e61;
    color: white;
}

[data-testid="stSidebar"] {
    background: #354b91;
    border-right: 1px solid #4963a5;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.block-container {
    padding-top: 2rem;
    max-width: 1500px;
}

h1, h2, h3, p, label {
    color: white !important;
}

.kpi {
    padding: 23px;
    border-radius: 15px;
    min-height: 130px;
    box-shadow: 0 8px 22px rgba(0,0,0,.18);
}

.kpi h4 {
    font-size: 14px;
    margin: 0;
    color: white;
}

.kpi h2 {
    font-size: 29px;
    margin: 12px 0 4px;
    color: white;
}

.kpi p {
    font-size: 12px;
    opacity: .85;
    margin: 0;
}

.kpi1 { background: #12bfae; }
.kpi2 { background: #5275e9; }
.kpi3 { background: #ed874d; }

.panel {
    background: #354987;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #465da0;
    min-height: 150px;
}

.panel h4 {
    color: white;
    font-size: 16px;
}

div[data-testid="stMetric"] {
    background: #354987;
    padding: 15px;
    border-radius: 12px;
}

.stButton > button,
.stFormSubmitButton > button {
    background: #087cf0;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: bold;
    width: 100%;
}

hr {
    border-color: #52659d;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD DATA AND MODEL ----------------

@st.cache_resource
def load_model():
    return joblib.load("insurance_model.pkl")

@st.cache_data
def load_data():
    data = pd.read_csv("insurance[1].csv")
    return data.drop_duplicates()

try:
    model = load_model()
    df = load_data()
except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()


# ---------------- SIDEBAR ----------------

st.sidebar.markdown("# 🏥 InsureAI")
st.sidebar.caption("MEDICAL INSURANCE ANALYTICS")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    ["Dashboard", "Predictor", "Model Insights"]
)

st.sidebar.divider()
st.sidebar.markdown("### Project Information")
st.sidebar.caption("Supervised Machine Learning")
st.sidebar.caption("Optimized Random Forest")
st.sidebar.caption("Python + Streamlit")


# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.markdown("# Dashboard")
    st.caption("Medical Insurance Cost Analytics")

    total = len(df)
    avg_charge = df["charges"].mean()
    avg_bmi = df["bmi"].mean()
    smoker_percent = (df["smoker"] == "yes").mean() * 100

    # KPI CARDS

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(f"""
        <div class="kpi kpi1">
            <h4>Total Customers</h4>
            <h2>{total:,}</h2>
            <p>Records in the insurance dataset</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="kpi kpi2">
            <h4>Average Insurance Charges</h4>
            <h2>${avg_charge:,.0f}</h2>
            <p>Average recorded customer charges</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="kpi kpi3">
            <h4>Average BMI</h4>
            <h2>{avg_bmi:.1f}</h2>
            <p>Average BMI across customers</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # MAIN ANALYTICS CHART

    left, right = st.columns([2, 1])

    with left:
        st.markdown("### Insurance Charges by Age")

        age_data = df.copy()
        age_data["Age Group"] = pd.cut(
            age_data["age"],
            bins=[17, 25, 35, 45, 55, 65, 100],
            labels=["18-25", "26-35", "36-45",
                    "46-55", "56-65", "65+"]
        )

        age_chart = (
            age_data.groupby("Age Group", observed=False)["charges"]
            .mean()
            .reset_index()
        )

        st.bar_chart(
            age_chart,
            x="Age Group",
            y="charges"
        )

    with right:
        st.markdown("### Customer Overview")

        st.markdown(f"""
        <div class="panel">
            <h4>Smoking Customers</h4>
            <h2>{smoker_percent:.1f}%</h2>
            <p>Percentage of customers recorded as smokers</p>
            <br>
            <h4>Average BMI</h4>
            <h2>{avg_bmi:.1f}</h2>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # BOTTOM PANELS

    a, b, c = st.columns(3)

    with a:
        st.markdown("### Charges by Smoking")

        smoker_data = (
            df.groupby("smoker")["charges"]
            .mean()
            .reset_index()
        )

        st.bar_chart(
            smoker_data,
            x="smoker",
            y="charges"
        )

    with b:
        st.markdown("### Charges by Region")

        region_data = (
            df.groupby("region")["charges"]
            .mean()
            .reset_index()
        )

        st.bar_chart(
            region_data,
            x="region",
            y="charges"
        )

    with c:
        st.markdown("### Customer Information")

        st.markdown(f"""
        <div class="panel">
            <h4>Total Records</h4>
            <h2>{total:,}</h2>
            <hr>
            <p>Average Age: {df["age"].mean():.1f} years</p>
            <p>Average Children: {df["children"].mean():.1f}</p>
            <p>Average BMI: {avg_bmi:.1f}</p>
        </div>
        """, unsafe_allow_html=True)


# ---------------- PREDICTOR ----------------

elif page == "Predictor":

    st.markdown("# Insurance Cost Predictor")
    st.caption("Enter customer information to estimate insurance charges.")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Age", 18, 100, 25
            )

            bmi = st.number_input(
                "BMI", 10.0, 60.0, 23.5
            )

            smoker = st.selectbox(
                "Smoking Status", ["no", "yes"]
            )

        with col2:
            sex = st.selectbox(
                "Gender", ["male", "female"]
            )

            children = st.number_input(
                "Number of Children", 0, 10, 0
            )

            region = st.selectbox(
                "Region",
                ["southwest", "southeast",
                 "northwest", "northeast"]
            )

        submitted = st.form_submit_button(
            "Predict Insurance Charges"
        )

    if submitted:

        new_customer = pd.DataFrame({
            "age": [age],
            "sex": [sex],
            "bmi": [bmi],
            "children": [children],
            "smoker": [smoker],
            "region": [region]
        })

        prediction = model.predict(new_customer)[0]

        st.success("Prediction generated successfully!")

        st.markdown(f"""
        <div class="kpi kpi1">
            <h4>Estimated Insurance Charges</h4>
            <h2>${prediction:,.2f}</h2>
            <p>Machine Learning prediction</p>
        </div>
        """, unsafe_allow_html=True)

        with st.expander("View Customer Details"):
            st.dataframe(new_customer)


# ---------------- MODEL INSIGHTS ----------------

elif page == "Model Insights":

    st.markdown("# Model Performance")
    st.caption("Optimized Random Forest Regression")

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("R² Score", "90.33%")
    m2.metric("MAE", "2,371.48")
    m3.metric("RMSE", "4,214.86")
    m4.metric("MSE", "17.77M")

    st.markdown("### Project Workflow")

    st.markdown("""
    1. Dataset collection
    2. Exploratory Data Analysis
    3. Data cleaning
    4. Categorical encoding
    5. Feature scaling
    6. Model training
    7. Model comparison
    8. RandomizedSearchCV optimization
    9. Final model evaluation
    10. Streamlit deployment
    """)

    st.info(
        "R² measures variance explained by the model. "
        "It does not represent prediction accuracy."
    )


# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    "<center>InsureAI | Medical Insurance Cost Prediction "
    "| Supervised Machine Learning</center>",
    unsafe_allow_html=True
)

