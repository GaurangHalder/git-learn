import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split




st.set_page_config(
    page_title="Study Hours ML Dashboard",
    page_icon="📚",
    layout="wide",
)

FEATURES_COLS = ["difficulty", "credits", "current_grade", "days_left", "target_grade"]
TARGET_COL = "required_hours"


@st.cache_data
def load_data(filepath: str = "student_data.csv") -> pd.DataFrame:
    return pd.read_csv(filepath)


@st.cache_resource
def train_models(filepath: str = "student_data.csv"):
    data = load_data(filepath)
    X = data[FEATURES_COLS].values
    y = data[TARGET_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)

    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)

    metrics = {
        "Linear Regression": {
            "model": lr_model,
            "rmse": float(np.sqrt(mean_squared_error(y_test, lr_pred))),
            "r2": float(r2_score(y_test, lr_pred)),
            "mae": float(mean_absolute_error(y_test, lr_pred)),
            "y_pred": lr_pred,
        },
        "Random Forest": {
            "model": rf_model,
            "rmse": float(np.sqrt(mean_squared_error(y_test, rf_pred))),
            "r2": float(r2_score(y_test, rf_pred)),
            "mae": float(mean_absolute_error(y_test, rf_pred)),
            "y_pred": rf_pred,
        },
    }
    return metrics, y_test


def allocate_budget(raw_preds: np.ndarray, total_budget: float) -> list[float]:
    total_raw = float(np.sum(raw_preds))
    scaling_factor = (total_budget / total_raw) if total_raw > 0 else 0.0
    return [round(float(h) * scaling_factor, 1) for h in raw_preds]


def get_default_courses() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Course Name": "Subject 1",
                "difficulty": 4.5,
                "credits": 4,
                "current_grade": 72.0,
                "days_left": 4,
                "target_grade": 90.0,
            },
            {
                "Course Name": "Subject 2",
                "difficulty": 4.0,
                "credits": 3,
                "current_grade": 65.0,
                "days_left": 12,
                "target_grade": 85.0,
            },
            {
                "Course Name": "Subject 3",
                "difficulty": 2.5,
                "credits": 3,
                "current_grade": 82.0,
                "days_left": 8,
                "target_grade": 92.0,
            },
            {
                "Course Name": "Subject 4",
                "difficulty": 1.5,
                "credits": 2,
                "current_grade": 88.0,
                "days_left": 18,
                "target_grade": 95.0,
            },
        ]
    )


def main():
    st.title("📚 Study Hours Recommender — ML Dashboard")
    st.caption(
        "Comparing **Linear Regression** and **Random Forest Regressor** trained on `student_data.csv`, "
        "with an interactive study schedule allocator."
    )

    metrics, y_test = train_models("student_data.csv")
    lr_m = metrics["Linear Regression"]
    rf_m = metrics["Random Forest"]

    # --- SECTION 1: MODEL COMPARISON ---
    st.header("1. Model Comparison")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Linear Regression")
        m1, m2, m3 = st.columns(3)
        m1.metric("RMSE (hrs)", f"{lr_m['rmse']:.3f}")
        m2.metric("R² Score", f"{lr_m['r2']:.3f}")
        m3.metric("MAE (hrs)", f"{lr_m['mae']:.3f}")

    with col2:
        st.subheader("Random Forest Regressor")
        m1, m2, m3 = st.columns(3)
        m1.metric(
            "RMSE (hrs)",
            f"{rf_m['rmse']:.3f}",
            delta=f"{rf_m['rmse'] - lr_m['rmse']:.3f}",
            delta_color="inverse",
        )
        m2.metric(
            "R² Score",
            f"{rf_m['r2']:.3f}",
            delta=f"{rf_m['r2'] - lr_m['r2']:.3f}",
        )
        m3.metric(
            "MAE (hrs)",
            f"{rf_m['mae']:.3f}",
            delta=f"{rf_m['mae'] - lr_m['mae']:.3f}",
            delta_color="inverse",
        )

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.subheader("Actual vs. Predicted (Test Set)")
        comp_df = pd.DataFrame(
            {
                "Actual": y_test,
                "Linear Regression": lr_m["y_pred"],
                "Random Forest": rf_m["y_pred"],
            }
        ).reset_index(drop=True)
        st.line_chart(comp_df)

    with chart_col2:
        st.subheader("Random Forest Feature Importance")
        rf_model = rf_m["model"]
        fi_df = pd.DataFrame(
            {
                "Feature": FEATURES_COLS,
                "Importance": rf_model.feature_importances_,
            }
        ).set_index("Feature")
        st.bar_chart(fi_df)

    st.divider()

    # --- SECTION 2: INTERACTIVE WORKING MODEL ---
    st.header("2. Interactive Study Schedule Recommender")

    with st.sidebar:
        st.header("⚙️ Configuration")
        model_choice = st.radio(
            "Select Prediction Model",
            ["Random Forest", "Linear Regression", "Compare Both"],
            index=0,
        )
        total_budget = st.number_input(
            "Available Study Hours / Week",
            min_value=1.0,
            max_value=100.0,
            value=22.0,
            step=0.5,
        )
        if st.button("Reset to Demo Courses"):
            st.session_state["courses_df"] = get_default_courses()

    if "courses_df" not in st.session_state:
        st.session_state["courses_df"] = get_default_courses()

    st.write(
        "Edit existing courses, add new rows, or delete rows below to get a personalized study schedule:"
    )
    edited_df = st.data_editor(
        st.session_state["courses_df"],
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "Course Name": st.column_config.TextColumn("Course Name", required=True),
            "difficulty": st.column_config.NumberColumn(
                "Difficulty (1-5)", min_value=1.0, max_value=5.0, step=0.5
            ),
            "credits": st.column_config.NumberColumn(
                "Credits (1-4)", min_value=1, max_value=4, step=1
            ),
            "current_grade": st.column_config.NumberColumn(
                "Current Grade (%)", min_value=0.0, max_value=100.0, step=1.0
            ),
            "days_left": st.column_config.NumberColumn(
                "Days Left", min_value=1, max_value=365, step=1
            ),
            "target_grade": st.column_config.NumberColumn(
                "Target Grade (%)", min_value=0.0, max_value=100.0, step=1.0
            ),
        },
    )

    valid_df = edited_df.dropna(subset=FEATURES_COLS)
    if valid_df.empty:
        st.warning("Please enter at least one complete course row to generate a schedule.")
        return

    X_input = valid_df[FEATURES_COLS].values
    course_names = valid_df["Course Name"].fillna("Untitled Course").tolist()

    if model_choice == "Compare Both":
        lr_raw = lr_m["model"].predict(X_input)
        rf_raw = rf_m["model"].predict(X_input)
        lr_alloc = allocate_budget(lr_raw, total_budget)
        rf_alloc = allocate_budget(rf_raw, total_budget)

        result_df = pd.DataFrame(
            {
                "Course Name": course_names,
                "LR Estimate (hrs/wk)": np.round(lr_raw, 1),
                "LR Target (hrs/wk)": lr_alloc,
                "RF Estimate (hrs/wk)": np.round(rf_raw, 1),
                "RF Target (hrs/wk)": rf_alloc,
            }
        )
        st.subheader(f"Recommended Study Schedule ({total_budget} hrs/week total)")
        st.dataframe(result_df, use_container_width=True, hide_index=True)

        chart_df = pd.DataFrame(
            {
                "Linear Regression (hrs/wk)": lr_alloc,
                "Random Forest (hrs/wk)": rf_alloc,
            },
            index=course_names,
        )
        st.bar_chart(chart_df)
    else:
        selected_model = metrics[model_choice]["model"]
        raw_preds = selected_model.predict(X_input)
        allocated = allocate_budget(raw_preds, total_budget)
        daily_mins = [round((h / 6) * 60) for h in allocated]

        result_df = pd.DataFrame(
            {
                "Course Name": course_names,
                "ML Estimate (hrs/wk)": np.round(raw_preds, 1),
                "Weekly Target (hrs/wk)": allocated,
                "Daily Target (mins/day, 6-day wk)": daily_mins,
            }
        )
        st.subheader(
            f"Recommended Study Schedule — {model_choice} ({total_budget} hrs/week total)"
        )
        st.dataframe(result_df, use_container_width=True, hide_index=True)

        chart_df = pd.DataFrame(
            {"Weekly Target (hrs/wk)": allocated},
            index=course_names,
        )
        st.bar_chart(chart_df)


if __name__ == "__main__":
    main()

