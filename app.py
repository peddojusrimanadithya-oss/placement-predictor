import streamlit as st
import pandas as pd
import numpy as np
import shap
import google.generativeai as genai
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# ─────────────────────────────────────────────
# SYSTEM CONFIGURATION
# ─────────────────────────────────────────────
st.set_page_config(layout="wide", page_title="XAI Placement Predictor")

GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY")

try:
    genai.configure(api_key=GEMINI_API_KEY)
    # MAY 2026 UPDATE: gemini-1.5-flash is now legacy/unsupported in some regions.
    # We try the new stable version first, then fallback.
    try:
        llm_model = genai.GenerativeModel("gemini-2.5-flash")
    except Exception:
        llm_model = genai.GenerativeModel("gemini-1.5-flash")
except Exception:
    llm_model = None

# ─────────────────────────────────────────────
# 1. CORE PREDICTIVE ENGINE (LOAD PRE-TRAINED)
# ─────────────────────────────────────────────
@st.cache_resource
def load_predictive_engine():
    model_path = "placement_model.joblib"
    
    # Check if pre-trained model exists
    if os.path.exists(model_path):
        try:
            data = joblib.load(model_path)
            rf_model = data["model"]
            feature_names = data["feature_names"]
            
            # Recreate a dummy dataframe structure for SHAP background
            # (SHAP TreeExplainer just needs the structure/names)
            X_dummy = pd.DataFrame(columns=feature_names)
            explainer = shap.TreeExplainer(rf_model)
            return rf_model, explainer, X_dummy
        except Exception as e:
            st.error(f"Error loading pre-trained model: {e}")
            return None, None, None
    else:
        st.error("❌ 'placement_model.joblib' not found. Please run the training script first.")
        return None, None, None

model, explainer, X_background = load_predictive_engine()

if model is None:
    st.stop()

# ─────────────────────────────────────────────
# 2. USER INPUT INTERFACE
# ─────────────────────────────────────────────
st.title("🎓 Intelligent Placement Predictor & Advisor")
st.markdown("---")

st.sidebar.header("📚 Academic Performance")
cgpa = st.sidebar.slider("CGPA", 0.0, 10.0, 7.5, 0.1)
ssc_marks = st.sidebar.slider("SSC Marks (%)", 0, 100, 80)
hsc_marks = st.sidebar.slider("HSC Marks (%)", 0, 100, 80)

st.sidebar.header("💻 Technical Skills")
internships = st.sidebar.slider("Internships", 0, 5, 1)
projects = st.sidebar.slider("Projects", 0, 10, 2)
certs = st.sidebar.slider("Workshops / Certifications", 0, 10, 2)

st.sidebar.header("🧠 Behavioral & Extra")
aptitude = st.sidebar.slider("Aptitude Test Score", 0, 100, 70)
soft_skills = st.sidebar.slider("Soft Skills Rating", 1.0, 5.0, 3.5, 0.1)
extra_curr = st.sidebar.selectbox("Extracurricular Activities", ["Yes", "No"])
placement_training = st.sidebar.selectbox("Placement Training", ["Yes", "No"])

st.sidebar.markdown("---")
st.sidebar.header("🎯 Target Simulator")
target_prob = st.sidebar.slider("Target Placement Probability (%)", 50, 100, 85)

input_data = {
    "CGPA": cgpa,
    "Internships": internships,
    "Projects": projects,
    "Workshops/Certifications": certs,
    "AptitudeTestScore": aptitude,
    "SoftSkillsRating": soft_skills,
    "ExtracurricularActivities": 1 if extra_curr == "Yes" else 0,
    "PlacementTraining": 1 if placement_training == "Yes" else 0,
    "SSC_Marks": ssc_marks,
    "HSC_Marks": hsc_marks,
}

# Enforce exact column order from training data
input_df = pd.DataFrame([input_data])[X_background.columns]

# ─────────────────────────────────────────────
# 3. PROBABILITY CALCULATION
# ─────────────────────────────────────────────
# Get probability for Class 1 (Placed)
placement_prob = model.predict_proba(input_df)[0][1] * 100

col_metric1, col_metric2, col_metric3 = st.columns(3)
with col_metric1:
    st.metric(label="📊 Estimated Placement Probability", value=f"{placement_prob:.2f}%")
with col_metric2:
    prediction_label = "✅ Likely Placed" if placement_prob >= 50 else "⚠️ At Risk"
    st.metric(label="Prediction", value=prediction_label)
with col_metric3:
    gap = target_prob - placement_prob
    gap_label = f"+{gap:.1f}% needed" if gap > 0 else "🎯 Target Reached!"
    st.metric(label=f"Gap to {target_prob}% Target", value=gap_label)

st.markdown("---")

# ─────────────────────────────────────────────
# 4. SHAP FEATURE CONTRIBUTION ANALYSIS
# ─────────────────────────────────────────────
st.header("1. 📈 Performance Analysis")

# Get SHAP values
shap_values = explainer.shap_values(input_df)

# Handle different SHAP output formats (v0.45+ vs older versions)
if isinstance(shap_values, list):
    # Older versions return a list [class0_vals, class1_vals]
    class1_shap = shap_values[1]
    base_val = explainer.expected_value[1]
else:
    # Newer versions might return an array with shape (1, n_features, 2)
    if len(shap_values.shape) == 3:
        class1_shap = shap_values[0, :, 1]
        base_val = explainer.expected_value[1]
    else:
        # For some models, it returns (1, n_features) directly for class 1
        class1_shap = shap_values[0]
        base_val = explainer.expected_value

# Convert to percentage
base_prob = base_val * 100
shap_vals_pct = class1_shap.flatten() * 100

contributions = []
for feature, sv in zip(X_background.columns, shap_vals_pct):
    display_name = feature.replace("_", " ")
    contributions.append((display_name, float(sv)))

contributions.sort(key=lambda x: x[1], reverse=True)

strengths  = [(f, v) for f, v in contributions if v > 0]
weaknesses = [(f, v) for f, v in contributions if v <= 0]

strengths_total  = sum(v for _, v in strengths)
weaknesses_total = sum(v for _, v in weaknesses)
net_effect       = strengths_total + weaknesses_total

# Waterfall table
st.markdown(f"""
| | Probability |
|---|---|
| 📊 Baseline (average student) | `{base_prob:.2f}%` |
| 🟢 Total boost from strengths | `+{strengths_total:.2f}%` |
| 🔴 Total drag from weaknesses | `{weaknesses_total:.2f}%` |
| ➡️ Net effect on you | `{net_effect:+.2f}%` |
| **🎯 Your final probability** | **`{base_prob + net_effect:.2f}%`** |
""")

st.caption("✅ Note: Your final probability is the Baseline + the Net Effect of your specific profile features.")
st.markdown("---")

col1, col2 = st.columns(2)
with col1:
    st.subheader("🟢 Strengths")
    if not strengths:
        st.write("No positive contributions detected.")
    for feature, val in strengths:
        bar_width = min(int(abs(val) * 5), 100)
        st.success(f"**{feature}**: +{val:.2f}%")
        st.progress(bar_width)

with col2:
    st.subheader("🔴 Weaknesses")
    if not weaknesses:
        st.write("No negative contributions detected.")
    for feature, val in weaknesses:
        bar_width = min(int(abs(val) * 5), 100)
        st.error(f"**{feature}**: {val:.2f}%")
        st.progress(bar_width)

# ─────────────────────────────────────────────
# 5. GENERATIVE AI CAREER ADVISOR
# ─────────────────────────────────────────────
st.header("2. 🤖 AI Career Advisor")
st.caption("Get a personalized roadmap based on your profile.")

if st.button("🚀 Generate Personalized Action Plan"):
    if GEMINI_API_KEY == "YOUR_GEMINI_API_KEY":
        st.warning("⚠️ Please replace YOUR_GEMINI_API_KEY at the top of the script with your actual key.")
    elif llm_model is None:
        st.error("Could not initialize Gemini. Check your API key.")
    else:
        weak_features_str = ", ".join([f[0] for f in weaknesses]) if weaknesses else "None detected"
        strong_features_str = ", ".join([f[0] for f in strengths]) if strengths else "None detected"
        
        prompt = f"""
You are a friendly, direct senior career coach. Talk TO the student personally.
STUDENT PROFILE: {placement_prob:.1f}% probability, CGPA: {cgpa}, Aptitude: {aptitude}, Soft Skills: {soft_skills}/5.
STRENGTHS: {strong_features_str}
WEAKNESSES: {weak_features_str}

IMPORTANT: Do NOT suggest increasing internships, projects, or certifications as those are already covered in our simulator. Focus on HOW to improve quality, specific niche skills, or behavioral strategies.

Keep it very short (max 150 words total). Use this format:
- **Hey! Here's the deal:** (1-2 sentences of direct, conversational coaching)
- **Top 2 Actions:** (Short, punchy bullets on quality/strategy, NOT quantity)
- **Skill Boost:** (1 specific course/cert name + platform)
- **The "X-Factor":** (One unique insight about their specific profile)
"""
        with st.spinner("🔄 Generating your personalized roadmap..."):
            try:
                response = llm_model.generate_content(prompt)
                st.markdown(response.text)
            except Exception as e:
                st.error(f"API Error: {e}")

st.markdown("---")

# ─────────────────────────────────────────────
# 6. WHAT-IF TARGET SIMULATOR
# ─────────────────────────────────────────────
st.header("3. 🎯 Target Probability Simulator")

if placement_prob >= target_prob:
    st.success(
        f"🎉 You've already hit your target! "
        f"Current probability ({placement_prob:.1f}%) ≥ Target ({target_prob}%)."
    )
else:
    st.info(f"You need **+{target_prob - placement_prob:.1f}%** more to reach your {target_prob}% target.")
    
    adjustable_weights = {
        "Internships": 8.0,
        "SoftSkillsRating": 6.0,
        "Projects": 5.0,
        "Workshops/Certifications": 4.0,
        "AptitudeTestScore": 0.5,
    }
    
    gap = target_prob - placement_prob
    needed_adjustments = {}
    remaining_gap = gap
    
    # Prioritize weak features first
    priority_features = [f[0].replace(" ", "") for f in weaknesses]
    all_features = priority_features + [f for f in adjustable_weights if f not in priority_features]
    
    for feat_key in all_features:
        if feat_key not in adjustable_weights or remaining_gap <= 0:
            continue
        
        weight = adjustable_weights[feat_key]
        max_units = 100 if feat_key == "AptitudeTestScore" else 5
        units = min(np.ceil(remaining_gap / weight), max_units)
        
        if units > 0:
            needed_adjustments[feat_key] = units
            remaining_gap -= units * weight
            
    st.subheader("📋 Required Improvements to Reach Target")
    
    # Prepare data for a clean table
    improvement_data = []
    for feature, amount in needed_adjustments.items():
        display = feature.replace("_", " ")
        current_val = input_data.get(feature, 0)
        
        if feature == "AptitudeTestScore":
            target_val = f"{min(int(current_val + amount), 100)}+"
            current_display = str(int(current_val))
        elif feature == "SoftSkillsRating":
            target_val = f"{min(round(current_val + (amount/10), 1), 5.0)}+"
            current_display = f"{current_val}/5.0"
        else:
            target_val = f"{int(current_val + amount)}+"
            current_display = str(int(current_val))
            
        improvement_data.append({
            "Area of Improvement": display,
            "Current Value": current_display,
            "Required Target": f"**{target_val}**"
        })
    
    if improvement_data:
        st.table(pd.DataFrame(improvement_data))
    else:
        st.write("No specific adjustments identified.")
    
    if remaining_gap > 0:
        st.error(
            f"⚠️ Even with all suggested changes, there may be a remaining gap of ~{remaining_gap:.1f}%. "
            f"Consider also completing Placement Training and joining Extracurricular Activities."
        )
