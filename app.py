import streamlit as st
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Medical Recommendation System",
    layout="centered"
)

st.title("Medical Recommendation System")
st.write("Predict disease and recommend medicine based on symptoms.")

# -----------------------------
# Load data
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("medical data.csv")

df = load_data()

# -----------------------------
# Preprocessing (FIXED)
# -----------------------------
df_ml = df.copy()

# SAFELY process Symptoms column
df_ml["Symptoms"] = (
    df_ml["Symptoms"]
    .fillna("")                  # handle NaN
    .astype(str)                 # force string
    .apply(lambda x: [
        s.strip() for s in x.split(",") if s.strip()
    ])
)

# Encode symptoms
mlb = MultiLabelBinarizer()
X = mlb.fit_transform(df_ml["Symptoms"])
X = pd.DataFrame(X, columns=mlb.classes_)

# Encode disease labels
le = LabelEncoder()
y = le.fit_transform(df_ml["Disease"])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Train model
# -----------------------------
@st.cache_resource
def train_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model

model = train_model(X_train, y_train)

# -----------------------------
# Recommendation function
# -----------------------------
def recommend_medicine(symptoms_list):
    input_features = mlb.transform([symptoms_list])
    disease_encoded = model.predict(input_features)
    disease = le.inverse_transform(disease_encoded)[0]

    medicine = (
        df_ml[df_ml["Disease"] == disease]["Medicine"]
        .mode()
        .iloc[0]
    )

    return disease, medicine

# -----------------------------
# Streamlit UI
# -----------------------------
st.subheader("Select Symptoms")

selected_symptoms = st.multiselect(
    "Symptoms",
    options=sorted(mlb.classes_)
)

if st.button("Get Recommendation"):
    if not selected_symptoms:
        st.warning("Please select at least one symptom.")
    else:
        disease, medicine = recommend_medicine(selected_symptoms)

        st.success("Recommendation Generated")
        st.markdown(f"**Predicted Disease:** {disease}")
        st.markdown(f"**Recommended Medicine:** {medicine}")

# -----------------------------
# Dataset preview
# -----------------------------
with st.expander("View Medical Dataset"):
    st.dataframe(df)
