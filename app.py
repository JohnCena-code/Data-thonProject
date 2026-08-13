import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from datetime import datetime


# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------

st.set_page_config(
    page_title="AI Income Prediction",
    page_icon="💰",
    layout="wide"
)


# -------------------------------------------------
# LOAD MODEL FILES
# -------------------------------------------------

model = joblib.load("income_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoders = joblib.load("label_encoders-2.pkl")


# -------------------------------------------------
# SESSION STATE
# -------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []


# -------------------------------------------------
# CUSTOM CSS
# -------------------------------------------------

st.markdown(
"""
<style>

.title {
font-size:45px;
font-weight:bold;
}

.card {
padding:20px;
border-radius:15px;
background:white;
box-shadow:0px 4px 15px rgba(0,0,0,0.1);
}

</style>
""",
unsafe_allow_html=True
)


# -------------------------------------------------
# HEADER
# -------------------------------------------------

st.markdown(
"""
<div class="title">
💰 AI Income Prediction Dashboard
</div>

<p>
Machine Learning based income classification system
</p>

<hr>
""",
unsafe_allow_html=True
)


# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Prediction",
        "📊 Model Performance",
        "📜 Prediction History",
        "📖 About"
    ]
)


# =================================================
# PAGE 1 : PREDICTION
# =================================================

if page == "🏠 Prediction":

    st.subheader("🔍 Enter Person Details")


    col1, col2 = st.columns(2)


    with col1:

        age = st.slider(
            "Age",
            17,
            90,
            30
        )
        fnlwgt = st.number_input(
            "Final Weight (fnlwgt)",
            min_value=10000,
            max_value=1000000,
            value=150000
        )



        workclass = st.selectbox(
            "Work Class",
            label_encoders["workclass"].classes_
        )


        education = st.selectbox(
            "Education",
            label_encoders["education"].classes_
        )


        education_num = st.slider(
            "Education Number",
            1,
            16,
            10
        )


        marital_status = st.selectbox(
            "Marital Status",
            label_encoders["marital.status"].classes_
        )


        occupation = st.selectbox(
            "Occupation",
            label_encoders["occupation"].classes_
        )


    with col2:

        relationship = st.selectbox(
            "Relationship",
            label_encoders["relationship"].classes_
        )


        race = st.selectbox(
            "Race",
            label_encoders["race"].classes_
        )


        sex = st.selectbox(
            "Gender",
            label_encoders["sex"].classes_
        )
        native_country = st.selectbox(
            "Native Country",
            label_encoders["native.country"].classes_
        )


        capital_gain = st.number_input(
            "Capital Gain",
            min_value=0
        )


        capital_loss = st.number_input(
            "Capital Loss",
            min_value=0
        )


        hours = st.slider(
            "Hours per Week",
            1,
            100,
            40
        )


    st.divider()


    if st.button(
        "🚀 Predict Income",
        use_container_width=True
    ):


        input_data = pd.DataFrame(
        {
            "age":[age],
            "fnlwgt":[fnlwgt],
            "workclass":[workclass],
            "education":[education],
            "education.num":[education_num],
            "marital.status":[marital_status],
            "occupation":[occupation],
            "relationship":[relationship],
            "race":[race],
            "sex":[sex],
            "native.country":[native_country],
            "capital.gain":[capital_gain],
            "capital.loss":[capital_loss],
            "hours.per.week":[hours]
        })


        for col in input_data.columns:

            if col in label_encoders:

                input_data[col] = (
                    label_encoders[col]
                    .transform(input_data[col])
                )


        prediction = model.predict(input_data)
        

        if prediction[0] == 1:

            result = ">50K"

            st.success(
                "💰 Predicted Income: Above $50K"
            )

        else:

            result = "<=50K"

            st.info(
                "💵 Predicted Income: Below or Equal to $50K"
            )


        st.session_state.history.append(
            {
                "Time":
                datetime.now().strftime("%H:%M:%S"),

                "Prediction":
                result
            }
        )


# =================================================
# PAGE 2 : MODEL PERFORMANCE
# =================================================

elif page == "📊 Model Performance":


    st.subheader(
        "📊 Model Performance Comparison"
    )


    performance = pd.DataFrame(
    {
        "Model":
        [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "Gradient Boosting"
        ],

        "Accuracy":
        [
            0.825580,
            0.809304,
            0.856287,
            0.865960
        ]
    })


    col1, col2, col3 = st.columns(3)


    col1.metric(
        "Best Model",
        "Gradient Boosting"
    )


    col2.metric(
        "Accuracy",
        "86.59%"
    )


    col3.metric(
        "Dataset",
        "Adult Income"
    )


    fig = px.bar(
        performance,
        x="Model",
        y="Accuracy",
        text="Accuracy"
    )


    fig.update_traces(
        texttemplate="%{text:.2%}"
    )


    st.plotly_chart(
        fig,
        use_container_width=True
    )


    st.dataframe(
        performance,
        use_container_width=True
    )


# =================================================
# PAGE 3 : HISTORY
# =================================================

elif page == "📜 Prediction History":


    st.subheader(
        "📜 Prediction History"
    )


    if len(st.session_state.history)==0:

        st.warning(
            "No predictions available yet."
        )

    else:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True
        )


# =================================================
# PAGE 4 : ABOUT
# =================================================

elif page == "📖 About":


    st.subheader(
        "🤖 About Project"
    )


    st.write(
    """
    ### AI Income Prediction System

    This application predicts whether a person's
    income is greater than $50K using Machine Learning.

    **Dataset:**
    Adult Income Dataset (Kaggle)

    **Models Used:**
    - Logistic Regression
    - Decision Tree
    - Random Forest
    - Gradient Boosting


    **Final Model:**
    Gradient Boosting

    **Accuracy:**
    86.59%

    **Technology Stack:**
    - Python
    - Pandas
    - Scikit-learn
    - Streamlit
    - Plotly

    """
    )


# -------------------------------------------------
# FOOTER
# -------------------------------------------------

st.markdown(
"""
<hr>

<center>
❤️ Built using Machine Learning + Streamlit
</center>
""",
unsafe_allow_html=True
)