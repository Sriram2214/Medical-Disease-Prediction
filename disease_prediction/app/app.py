import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image

import sys
import datetime
import json
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.predictor import Predictor
from database import init_db, create_user, verify_user, add_record, get_records

try:
    from fpdf import FPDF
except ImportError:
    FPDF = None

def generate_pdf_report(patient_name, doctor_name, disease, text_res, risk_level, probability, advice, patient_data):
    if FPDF is None: return b""
    pdf = FPDF()
    pdf.add_page()
    
    # Hospital Header
    pdf.set_font("Arial", 'B', 24)
    pdf.set_text_color(2, 132, 199)
    pdf.cell(200, 15, txt="MEDITRACK NEXUS HOSPITAL", ln=True, align='C')
    
    pdf.set_font("Arial", 'I', 12)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(200, 10, txt="Advanced Clinical AI Decision Support Report", ln=True, align='C')
    pdf.line(10, 35, 200, 35)
    
    # Patient Details
    pdf.ln(10)
    pdf.set_font("Arial", 'B', 12)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(100, 10, txt=f"Patient Name: {patient_name}", ln=False)
    pdf.cell(100, 10, txt=f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True)
    pdf.cell(100, 10, txt=f"Attending Doctor: Dr. {doctor_name}", ln=True)
    
    pdf.line(10, 65, 200, 65)
    
    # Clinical Input Data
    pdf.ln(10)
    pdf.set_font("Arial", 'B', 14)
    pdf.set_text_color(2, 132, 199)
    pdf.cell(200, 10, txt="Clinical Examination Values", ln=True)
    pdf.set_font("Arial", '', 10)
    pdf.set_text_color(0, 0, 0)
    
    col = 0
    if isinstance(patient_data, str):
        try:
            patient_data = json.loads(patient_data)
        except:
            patient_data = {}
            
    if not isinstance(patient_data, dict):
        patient_data = {}
        
    for key, val in patient_data.items():
        # Format keys beautifully
        display_key = key.replace('_', ' ').title()
        display_val = str(round(val, 2)) if isinstance(val, float) else str(val)
        
        pdf.cell(95, 8, txt=f" {display_key}: {display_val}", border=1, ln=(col % 2 != 0))
        col += 1
        
    if col % 2 != 0:
        pdf.ln(8) # move to next line if ended on odd column
        
    pdf.ln(5)
    curr_y = pdf.get_y()
    pdf.line(10, curr_y, 200, curr_y)
    
    # AI Diagnosis
    pdf.ln(10)
    pdf.set_font("Arial", 'B', 16)
    pdf.set_text_color(2, 132, 199)
    pdf.cell(200, 10, txt="AI Diagnostic Summary", ln=True)
    
    pdf.set_font("Arial", '', 12)
    pdf.set_text_color(0,0,0)
    pdf.cell(50, 10, txt="Screening For:", ln=False)
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(150, 10, txt=disease, ln=True)
    
    pdf.set_font("Arial", '', 12)
    pdf.cell(50, 10, txt="AI Result:", ln=False)
    if text_res.upper() == "DETECTED" or text_res.upper() == "POSITIVE":
        pdf.set_text_color(220, 38, 38)
        text_res_disp = "DETECTED"
    else:
        pdf.set_text_color(22, 163, 74)
        text_res_disp = "CLEAR"
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(150, 10, txt=text_res_disp, ln=True)
    
    pdf.set_text_color(0,0,0)
    pdf.set_font("Arial", '', 12)
    pdf.cell(50, 10, txt="Risk Level:", ln=False)
    pdf.set_font("Arial", 'B', 12)
    prob_disp = probability * 100 if probability <= 1.0 else probability
    pdf.cell(150, 10, txt=f"{risk_level} ({prob_disp:.2f}%)", ln=True)
    
    # Doctor Advice
    pdf.ln(5)
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 10, txt="Medical Advice:", ln=True)
    pdf.set_font("Arial", 'I', 12)
    pdf.multi_cell(0, 10, txt=advice)
    
    # Footer
    pdf.set_y(260)
    pdf.set_font("Arial", 'I', 8)
    pdf.set_text_color(128, 128, 128)
    pdf.cell(0, 10, 'This is an AI-generated clinical support document. Please consult a licensed specialist for final diagnosis.', align='C')
    
    return pdf.output(dest='S').encode('latin1')


# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="MediTrack AI Portal", layout="wide", page_icon="🏥")

# --- INITIALIZE DATABASE ---
init_db()

# --- CUSTOM ADVANCED CSS ---
st.markdown("""
    <style>
    /* Reset & Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    h1, h2, h3 {
        color: #0f172a !important;
        font-weight: 800 !important;
        letter-spacing: -0.5px;
    }
    
    /* Clean Premium Medical Background */
    .stApp {
        background-color: #f1f5f9; /* Slate 100 */
        background-image: none;
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%) !important;
        border-right: none;
        box-shadow: 4px 0 25px rgba(0,0,0,0.15);
    }
    
    [data-testid="stSidebar"] * {
        color: #f8fafc !important;
    }
    
    /* Elegant Navigation Pills */
    div[role="radiogroup"] {
        gap: 8px;
    }
    div[role="radiogroup"] > label > div:first-child {
        display: none !important; /* Hide circles */
    }
    div[role="radiogroup"] > label {
        background: rgba(255, 255, 255, 0.05);
        padding: 12px 20px;
        border-radius: 12px;
        color: #cbd5e1 !important;
        font-weight: 600;
        transition: 0.2s all ease-in-out;
        cursor: pointer;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    div[role="radiogroup"] > label:hover {
        background: rgba(255, 255, 255, 0.1);
        transform: translateX(4px);
    }
    div[role="radiogroup"] > label[data-checked="true"] {
        background: linear-gradient(90deg, #0ea5e9, #38bdf8) !important;
        color: #ffffff !important;
        font-weight: 700;
        box-shadow: 0 4px 15px rgba(14, 165, 233, 0.4);
        border: none;
    }
    
    /* Premium Action Buttons */
    div.stButton > button {
        background: linear-gradient(135deg, #0ea5e9, #2563eb) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 12px 24px;
        font-weight: 600;
        letter-spacing: 0.5px;
        transition: 0.3s all;
        box-shadow: 0 10px 20px -10px rgba(37, 99, 235, 0.5) !important;
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 15px 25px -10px rgba(37, 99, 235, 0.6) !important;
    }
    
    /* Clean Inputs */
    .stTextInput>div>div>input, .stSelectbox>div>div>div {
        background: #ffffff !important;
        color: #0f172a !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 10px !important;
        font-size: 15px;
        padding: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }
    .stTextInput>div>div>input:focus, .stSelectbox>div>div>div:focus {
        border-color: #38bdf8 !important;
        box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.2) !important;
    }
    
    .stSlider > div > div > div > div {
        background-color: #38bdf8 !important;
    }
    
    /* Glassmorphism Containers (Expanders / Alerts) */
    .stAlert {
        background: #ffffff !important;
        border: none !important;
        border-left: 5px solid #0ea5e9 !important;
        border-radius: 12px;
        color: #334155 !important;
        box-shadow: 0 10px 25px -5px rgba(0,0,0,0.05);
    }
    [data-testid="stExpander"] {
        background: #ffffff !important;
        border: none !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 15px rgba(0,0,0,0.03);
    }
    [data-testid="stExpander"] * {
        color: #334155 !important;
    }
    
    /* General Text Color */
    p, label, .stMarkdown, .stText {
        color: #475569 !important;
    }
    
    /* Dataframes styling */
    [data-testid="stDataFrame"] {
        background: #ffffff;
        border-radius: 12px;
        border: none;
        box-shadow: 0 10px 30px -10px rgba(0,0,0,0.05);
    }
    
    /* Glowing Spinning Hospital Logo (Red Circle Plus) */
    @keyframes spinCircle {
        0% { transform: rotateY(0deg) scale(1); box-shadow: 0 0 15px rgba(220, 38, 38, 0.3); }
        50% { transform: rotateY(180deg) scale(1.05); box-shadow: 0 0 35px rgba(220, 38, 38, 0.8), 0 0 15px rgba(220, 38, 38, 0.5) inset; }
        100% { transform: rotateY(360deg) scale(1); box-shadow: 0 0 15px rgba(220, 38, 38, 0.3); }
    }
    .spinning-cross {
        width: 90px;
        height: 90px;
        background-color: white;
        border: 4px solid #dc2626; /* Red border */
        border-radius: 50%; /* Circle shape */
        color: #dc2626 !important; /* Red Plus */
        font-size: 65px;
        font-weight: 900;
        display: flex;
        align-items: center;
        justify-content: center;
        margin: 15px auto 30px auto;
        animation: spinCircle 4s infinite linear;
        text-shadow: 0 0 5px rgba(220, 38, 38, 0.5);
    }
    .spinning-cross span {
        margin-top: -5px; /* Perfect centering */
    }
    
    </style>
""", unsafe_allow_html=True)

# --- SESSION STATE ---
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'username' not in st.session_state:
    st.session_state.username = ""

# --- CONDITIONAL LOGIN CSS ---
if not st.session_state.logged_in:
    st.markdown("""
        <style>
        /* Hide Sidebar and Header on Login Page */
        [data-testid="collapsedControl"] { display: none !important; }
        [data-testid="stHeader"] { display: none !important; }
        [data-testid="stSidebar"] { display: none !important; }
        
        /* Stunning Medical Background */
        .stApp {
            background-image: linear-gradient(rgba(10, 25, 47, 0.8), rgba(10, 25, 47, 0.9)), url('https://images.unsplash.com/photo-1551076805-e1869033e561?q=80&w=2000&auto=format&fit=crop');
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }
        
        /* Target Middle Column for Glassmorphism */
        [data-testid="column"]:nth-child(2) {
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            border: 1px solid rgba(255, 255, 255, 0.15);
            border-radius: 24px;
            padding: 40px 30px;
            box-shadow: 0 30px 60px rgba(0, 0, 0, 0.4);
            margin-top: 5vh;
        }
        
        /* Neon Accents for Text */
        h1 { color: #38bdf8 !important; text-shadow: 0 0 20px rgba(56, 189, 248, 0.5); font-weight: 800 !important; }
        h3, p, label { color: #e2e8f0 !important; }
        
        /* Tabs Styling */
        .stTabs [data-baseweb="tab-list"] { background: transparent; gap: 20px; }
        .stTabs [data-baseweb="tab"] { color: #94a3b8; font-size: 18px; padding-bottom: 10px; }
        .stTabs [aria-selected="true"] { color: #38bdf8 !important; border-bottom-color: #38bdf8 !important; border-bottom-width: 3px !important; }
        
        /* Transparent Input Fields */
        .stTextInput>div>div>input {
            background: rgba(255, 255, 255, 0.05) !important;
            color: white !important;
            border: 1px solid rgba(255, 255, 255, 0.2) !important;
            border-radius: 10px;
        }
        .stTextInput>div>div>input:focus {
            border-color: #38bdf8 !important;
            box-shadow: 0 0 15px rgba(56, 189, 248, 0.4) !important;
        }
        
        /* Glowing Login Button */
        div.stButton > button {
            background: linear-gradient(90deg, #0ea5e9, #38bdf8) !important;
            border-radius: 50px !important;
            text-transform: uppercase;
            letter-spacing: 2px;
            box-shadow: 0 0 20px rgba(56, 189, 248, 0.5) !important;
            margin-top: 20px;
        }
        div.stButton > button:hover {
            box-shadow: 0 0 30px rgba(56, 189, 248, 0.8) !important;
        }
        </style>
    """, unsafe_allow_html=True)

# --- SETUP PREDICTOR ---
predictor = Predictor(models_dir="models/saved_models")

# ==========================================
# AUTHENTICATION (LOGIN / SIGNUP)
# ==========================================
def auth_page():
    col1, col2, col3 = st.columns([1, 1.2, 1])
    
    with col2:
        st.markdown("<h1 style='text-align: center;'>🌐 MediTrack Nexus</h1>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; font-size: 18px; margin-bottom: 30px;'>Next-Gen Clinical Decision Support</p>", unsafe_allow_html=True)
        
        tab1, tab2 = st.tabs(["🔐 Secure Login", "📝 Register Clinic"])
        
        with tab1:
            st.markdown("<br>", unsafe_allow_html=True)
            user_login = st.text_input("Doctor ID / Username", key="login_user")
            pass_login = st.text_input("Access PIN / Password", type='password', key="login_pass")
            
            if st.button("ENTER NEXUS PORTAL", use_container_width=True):
                if verify_user(user_login, pass_login):
                    st.session_state.logged_in = True
                    st.session_state.username = user_login
                    st.rerun()
                else:
                    st.error("Access Denied. Invalid ID or PIN.")
        
        with tab2:
            st.markdown("<br>", unsafe_allow_html=True)
            new_user = st.text_input("Choose Doctor ID", key="reg_user")
            new_pass = st.text_input("Choose Access PIN", type='password', key="reg_pass")
            confirm_pass = st.text_input("Confirm Access PIN", type='password')
            
            if st.button("REGISTER CLEARANCE", use_container_width=True):
                if new_user and new_pass and new_pass == confirm_pass:
                    if create_user(new_user, new_pass):
                        st.success("Clearance Granted! Please switch to Login.")
                    else:
                        st.error("Doctor ID already exists in database.")
                else:
                    st.error("PIN mismatch or incomplete fields.")

# ==========================================
# MAIN DASHBOARD (AFTER LOGIN)
# ==========================================
def main_dashboard():
    # Sidebar Logo (Red Circle Plus)
    st.sidebar.markdown('<div class="spinning-cross"><span>✚</span></div>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.markdown(f"<h3 style='text-align: center;'>👨‍⚕️ Dr. {st.session_state.username}</h3>", unsafe_allow_html=True)
    st.sidebar.markdown("---")
    page = st.sidebar.radio("Navigation", ["Dashboard", "New Prediction", "Patient Records", "Data Analytics", "Logout"])
    
    if page == "Logout":
        st.session_state.logged_in = False
        st.session_state.username = ""
        st.rerun()
        
    elif page == "Dashboard":
        st.title("👋 Welcome to MediTrack")
        st.markdown("Your intelligent clinical decision support system.")
        
        # Stats Cards
        records = get_records(st.session_state.username)
        total_patients = len(records)
        high_risk = sum(1 for r in records if r[4] == 'High')
        
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Consultations", total_patients)
        c2.metric("High Risk Patients Detected", high_risk)
        c3.metric("AI Models Active", "4")
        
        st.markdown("---")
        st.subheader("Quick Actions")
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            st.info("📊 **Analyze Data**\nView deep insights into model performance and feature correlations.")
        with col_btn2:
            st.success("🩺 **New Screening**\nRun a new AI prediction for Heart Disease, Diabetes, or Breast Cancer.")

    elif page == "New Prediction":
        st.title("🩺 AI Disease Screening")
        
        disease = st.selectbox("Select Target Screening", ["Heart Disease", "Diabetes", "Breast Cancer"])
        
        # --- EFFICIENT AUTO-FILL ACTION BUTTONS ---
        st.markdown("### ⚡ Quick Fill Demo Data")
        demo_col1, demo_col2 = st.columns(2)
        with demo_col1:
            if st.button("🔴 Load High-Risk Profile", use_container_width=True):
                if disease == "Heart Disease": st.session_state.update({'pat_name': 'Robert Highrisk', 'hd_age': 65, 'hd_trestbps': 160, 'hd_chol': 285, 'hd_thalach': 110, 'hd_oldpeak': 2.5, 'hd_ca': 2})
                elif disease == "Diabetes": st.session_state.update({'pat_name': 'Sarah Highrisk', 'db_preg': 7, 'db_gluc': 185, 'db_bp': 95, 'db_skin': 40, 'db_ins': 250, 'db_bmi': 38.5, 'db_dpf': 1.2, 'db_age': 55})
                elif disease == "Breast Cancer": st.session_state.update({'pat_name': 'Emma Highrisk', 'bc_rad': 22.0, 'bc_tex': 29.0, 'bc_per': 145.0, 'bc_area': 1600.0, 'bc_smo': 0.15})
        with demo_col2:
            if st.button("🟢 Load Healthy Profile", use_container_width=True):
                if disease == "Heart Disease": st.session_state.update({'pat_name': 'John Healthy', 'hd_age': 35, 'hd_trestbps': 110, 'hd_chol': 175, 'hd_thalach': 165, 'hd_oldpeak': 0.0, 'hd_ca': 0})
                elif disease == "Diabetes": st.session_state.update({'pat_name': 'Jane Healthy', 'db_preg': 1, 'db_gluc': 90, 'db_bp': 70, 'db_skin': 15, 'db_ins': 40, 'db_bmi': 21.5, 'db_dpf': 0.3, 'db_age': 28})
                elif disease == "Breast Cancer": st.session_state.update({'pat_name': 'Alice Healthy', 'bc_rad': 11.0, 'bc_tex': 14.0, 'bc_per': 65.0, 'bc_area': 350.0, 'bc_smo': 0.08})
                
        patient_name = st.text_input("Patient Full Name / ID", value=st.session_state.get('pat_name', ''), placeholder="e.g. John Doe")
        
        algo_map = {
            "XGBoost (Recommended)": "XGBoost",
            "Random Forest": "Random_Forest",
            "Support Vector Machine": "SVM",
            "Logistic Regression": "Logistic_Regression"
        }
        algo = st.selectbox("AI Model Selection", list(algo_map.keys()))
        
        dataset_name = {"Heart Disease": "heart_disease", "Diabetes": "diabetes", "Breast Cancer": "breast_cancer"}[disease]
        model_name = algo_map[algo]
        
        st.markdown(f"### Enter Clinical Metrics for {disease}")
        patient_data = {}
        
        # Efficient Forms based on Disease (Using precise Number Inputs instead of slow Sliders)
        with st.expander("📝 Fill Clinical Data", expanded=True):
            if disease == "Heart Disease":
                c1, c2, c3 = st.columns(3)
                with c1:
                    patient_data['age'] = st.number_input("Age", value=st.session_state.get('hd_age', 50))
                    patient_data['trestbps'] = st.number_input("Resting BP (mm Hg)", value=st.session_state.get('hd_trestbps', 120))
                    patient_data['chol'] = st.number_input("Cholesterol (mg/dl)", value=st.session_state.get('hd_chol', 200))
                    patient_data['thalach'] = st.number_input("Max Heart Rate", value=st.session_state.get('hd_thalach', 150))
                with c2:
                    patient_data['sex'] = 1 if st.selectbox("Sex", ["Male", "Female"]) == "Male" else 0
                    patient_data['cp'] = st.selectbox("Chest Pain Type", [0, 1, 2, 3])
                    patient_data['restecg'] = st.selectbox("Resting ECG", [0, 1, 2])
                    patient_data['slope'] = st.selectbox("ST Slope", [0, 1, 2])
                with c3:
                    patient_data['fbs'] = 1 if st.checkbox("Fasting Blood Sugar > 120") else 0
                    patient_data['exang'] = 1 if st.checkbox("Exercise Induced Angina") else 0
                    patient_data['oldpeak'] = st.number_input("ST Depression", value=st.session_state.get('hd_oldpeak', 1.0))
                    patient_data['ca'] = st.number_input("Major Vessels (0-3)", value=st.session_state.get('hd_ca', 0))
                    patient_data['thal'] = st.selectbox("Thal Defect", [0, 1, 2, 3])
                    
                patient_data['age_chol'] = patient_data['age'] * patient_data['chol']
                patient_data['trestbps_age'] = patient_data['trestbps'] * patient_data['age']
                    
            elif disease == "Diabetes":
                c1, c2 = st.columns(2)
                with c1:
                    patient_data['Pregnancies'] = st.number_input("Pregnancies", value=st.session_state.get('db_preg', 1))
                    patient_data['Glucose'] = st.number_input("Glucose Level", value=st.session_state.get('db_gluc', 100))
                    patient_data['BloodPressure'] = st.number_input("Blood Pressure", value=st.session_state.get('db_bp', 70))
                    patient_data['SkinThickness'] = st.number_input("Skin Thickness", value=st.session_state.get('db_skin', 20))
                with c2:
                    patient_data['Insulin'] = st.number_input("Insulin", value=st.session_state.get('db_ins', 80))
                    patient_data['BMI'] = st.number_input("BMI", value=st.session_state.get('db_bmi', 25.0))
                    patient_data['DiabetesPedigreeFunction'] = st.number_input("Diabetes Pedigree", value=st.session_state.get('db_dpf', 0.5))
                    patient_data['Age'] = st.number_input("Age", value=st.session_state.get('db_age', 30))
                    
                patient_data['BMI_Age'] = patient_data['BMI'] * patient_data['Age']
                patient_data['Glucose_Insulin'] = patient_data['Glucose'] * patient_data['Insulin']
                    
            elif disease == "Breast Cancer":
                st.info("💡 Enter top diagnostic features. Others assume healthy means.")
                c1, c2 = st.columns(2)
                with c1:
                    patient_data['mean radius'] = st.number_input("Mean Radius", value=st.session_state.get('bc_rad', 14.0))
                    patient_data['mean texture'] = st.number_input("Mean Texture", value=st.session_state.get('bc_tex', 19.0))
                    patient_data['mean perimeter'] = st.number_input("Mean Perimeter", value=st.session_state.get('bc_per', 90.0))
                with c2:
                    patient_data['mean area'] = st.number_input("Mean Area", value=st.session_state.get('bc_area', 650.0))
                    patient_data['mean smoothness'] = st.number_input("Mean Smoothness", value=st.session_state.get('bc_smo', 0.10))
        
        # PREDICT BUTTON
        if st.button("RUN AI PREDICTION", use_container_width=True):
            if not patient_name:
                st.error("Please enter a Patient Name or ID.")
            else:
                try:
                    result = predictor.predict_single(patient_data, model_name, dataset_name)
                    
                    # Save to database
                    text_result = "Positive" if result['prediction'] == 1 else "Negative"
                    add_record(st.session_state.username, patient_name, disease, text_result, result['risk_level'], result['probability'], patient_data)
                    
                    # Store in session state to prevent Streamlit UI refresh hiding the button
                    st.session_state.last_prediction = {
                        'patient_name': patient_name,
                        'disease': disease,
                        'result': result,
                        'patient_data': patient_data,
                        'text_result': text_result
                    }
                except FileNotFoundError:
                    st.error(f"Model files not found. Ensure models are trained.")
                except Exception as e:
                    st.error(f"Error during prediction: {str(e)}")
                    
        # Show results if available in session state
        if 'last_prediction' in st.session_state:
            pred_data = st.session_state.last_prediction
            res = pred_data['result']
            
            st.markdown("---")
            st.subheader("Results Dashboard")
            res_col1, res_col2 = st.columns(2)
            
            is_positive = res['prediction'] == 1
            color = "red" if is_positive else "green"
            text_res = "DETECTED" if is_positive else "CLEAR"
            
            with res_col1:
                st.markdown(f"<div style='background: white; padding: 20px; border-radius: 10px; border-left: 5px solid {color};'>"
                            f"<h1 style='color: {color}!important; margin:0;'>{text_res}</h1>"
                            f"<h3 style='margin-top: 10px;'>Risk Level: {res['risk_level']}</h3>"
                            f"<p style='color: #64748b;'>{res['advice']}</p></div>", 
                            unsafe_allow_html=True)
                
            with res_col2:
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = res['probability'] * 100,
                    title = {'text': "AI Confidence Risk (%)"},
                    gauge = {'axis': {'range': [None, 100]},
                             'bar': {'color': color},
                             'steps' : [
                                 {'range': [0, 30], 'color': "lightgreen"},
                                 {'range': [30, 70], 'color': "yellow"},
                                 {'range': [70, 100], 'color': "lightcoral"}]}
                ))
                fig.update_layout(height=250, margin=dict(l=10, r=10, t=30, b=10))
                st.plotly_chart(fig, use_container_width=True)
            
            # PDF Generation
            if FPDF is not None:
                pdf_bytes = generate_pdf_report(
                    patient_name=pred_data['patient_name'],
                    doctor_name=st.session_state.username,
                    disease=pred_data['disease'],
                    text_res=text_res,
                    risk_level=res['risk_level'],
                    probability=res['probability'],
                    advice=res['advice'],
                    patient_data=pred_data['patient_data']
                )
                
                st.markdown("<br>", unsafe_allow_html=True)
                st.download_button(
                    label="📄 DOWNLOAD CLINICAL REPORT (PDF)",
                    data=pdf_bytes,
                    file_name=f"{pred_data['patient_name']}_{pred_data['disease']}_Report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    key=f"dl_main_{pred_data['patient_name']}"
                )
            else:
                st.warning("To enable PDF Downloads, please open a terminal and run: pip install fpdf")

    elif page == "Patient Records":
        st.title("📂 Patient History")
        records = get_records(st.session_state.username)
        
        if records:
            # We display records using Streamlit Columns for custom buttons
            st.markdown("### Recent Screenings")
            
            # EXPORT TOTAL HISTORY
            df_export = pd.DataFrame(records, columns=["ID", "Patient Name", "Disease", "Prediction", "Risk Level", "Probability", "Date/Time", "Clinical Data"])
            df_export['Probability (%)'] = (df_export['Probability'] * 100).round(2).astype(str) + '%'
            df_export = df_export.drop(columns=['Probability']) # Clean up
            
            csv_data = df_export.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📊 Export Total History (Excel/CSV)",
                data=csv_data,
                file_name=f"Hospital_Records_{st.session_state.username}.csv",
                mime="text/csv",
                use_container_width=True
            )
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Table Header
            hc1, hc2, hc3, hc4, hc5 = st.columns([2, 2, 1.5, 2, 2])
            hc1.markdown("**Patient Name**")
            hc2.markdown("**Disease**")
            hc3.markdown("**Result**")
            hc4.markdown("**Date/Time**")
            hc5.markdown("**Action**")
            st.markdown("---")
            
            for r in records:
                # id:0, name:1, disease:2, pred:3, risk:4, prob:5, time:6, data:7
                rc1, rc2, rc3, rc4, rc5 = st.columns([2, 2, 1.5, 2, 2])
                rc1.write(r[1])
                rc2.write(r[2])
                
                # Colored Result
                res_color = "red" if r[3] == "Positive" else "green"
                rc3.markdown(f"<span style='color:{res_color};font-weight:bold;'>{r[3]}</span>", unsafe_allow_html=True)
                
                rc4.write(r[6][:16]) # Trim seconds
                
                with rc5:
                    if FPDF is not None:
                        try:
                            # Advice logic placeholder since it's not saved in DB directly
                            advice = "Please consult a doctor immediately." if r[3] == "Positive" else "Maintain a healthy lifestyle."
                            
                            # Handle old records gracefully
                            c_data = r[7] if r[7] is not None else "{}"
                            
                            pdf_bytes = generate_pdf_report(r[1], st.session_state.username, r[2], r[3], r[4], r[5], advice, c_data)
                            
                            st.download_button(
                                label="📥 Download",
                                data=pdf_bytes,
                                file_name=f"{r[1]}_{r[2]}_History.pdf",
                                mime="application/pdf",
                                key=f"dl_{r[0]}" # Unique key using ID
                            )
                        except Exception as e:
                            st.error("Error generating PDF")
            
            # Simple Chart
            st.markdown("---")
            st.subheader("Consultation Overview")
            df = pd.DataFrame(records, columns=["ID", "Patient Name", "Disease", "Prediction", "Risk Level", "Probability", "Date/Time", "Data"])
            fig = px.pie(df, names='Disease', title="Screenings by Category", hole=0.4)
            st.plotly_chart(fig)
        else:
            st.info("No patient records found. Start screening to build history.")

    elif page == "Data Analytics":
        st.title("📈 Advanced Clinical Analytics")
        st.markdown("Interactive AI performance & diagnostic metrics.")
        
        disease = st.selectbox("Select Dataset to Analyze", ["heart_disease", "diabetes", "breast_cancer"])
        
        st.markdown("---")
        csv_path = f"reports/results/{disease}_model_comparison.csv"
        
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path, index_col=0)
            
            # --- TOP METRICS ---
            best_model = df['Accuracy'].idxmax()
            best_acc = df.loc[best_model, 'Accuracy']
            
            c1, c2, c3 = st.columns(3)
            c1.metric("Top Performing AI", best_model.replace('_', ' '))
            c2.metric("Peak Accuracy", f"{best_acc*100:.1f}%")
            c3.metric("Total Models Evaluated", len(df))
            st.markdown("<br>", unsafe_allow_html=True)
            
            # --- INTERACTIVE PLOTLY GRAPHS ---
            tab_3d, tab_gauge, tab_radar, tab_roc = st.tabs(["🌌 3D Model Space", "⏱️ Accuracy Gauges", "🕸️ AI Radar", "📈 ROC Curves"])
            
            with tab_3d:
                st.subheader("Interactive 3D Performance Mapping")
                st.markdown("Drag to rotate the 3D space. Compares **Accuracy (X)**, **Precision (Y)**, and **Recall (Z)**. Bubble size indicates **F1-Score**.")
                df_reset = df.reset_index().rename(columns={'index': 'Model'})
                fig_3d = px.scatter_3d(df_reset, x='Accuracy', y='Precision', z='Recall',
                                       color='Model', size='F1-Score', opacity=0.8,
                                       hover_name='Model',
                                       color_discrete_sequence=['#0ea5e9', '#3b82f6', '#8b5cf6', '#d946ef'])
                fig_3d.update_layout(scene=dict(xaxis_title='Accuracy', yaxis_title='Precision', zaxis_title='Recall'),
                                     margin=dict(l=0, r=0, b=0, t=0), paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig_3d, use_container_width=True)
                
            with tab_gauge:
                st.subheader("Model Confidence Indicators")
                cols = st.columns(len(df))
                for idx, (model_name, row) in enumerate(df.iterrows()):
                    with cols[idx]:
                        fig_gauge = go.Figure(go.Indicator(
                            mode = "gauge+number",
                            value = row['Accuracy'] * 100,
                            title = {'text': model_name.replace('_', ' ').upper(), 'font': {'size': 12}},
                            number = {'suffix': "%", 'font': {'size': 24, 'color': '#0f172a'}},
                            gauge = {
                                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                                'bar': {'color': "#0ea5e9"},
                                'bgcolor': "white",
                                'borderwidth': 2,
                                'bordercolor': "#cbd5e1",
                                'steps': [
                                    {'range': [0, 80], 'color': '#f1f5f9'},
                                    {'range': [80, 100], 'color': '#e0f2fe'}],
                            }
                        ))
                        fig_gauge.update_layout(height=250, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor='rgba(0,0,0,0)')
                        st.plotly_chart(fig_gauge, use_container_width=True)
                        
            with tab_radar:
                st.subheader("Multi-Dimensional AI Analysis")
                fig_radar = go.Figure()
                colors = ['#0ea5e9', '#8b5cf6', '#ec4899', '#f59e0b']
                for i, (index, row) in enumerate(df.iterrows()):
                    fig_radar.add_trace(go.Scatterpolar(
                        r=[row['Accuracy'], row['Precision'], row['Recall'], row['F1-Score'], row['AUC-ROC']],
                        theta=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC'],
                        fill='toself',
                        name=index.replace('_', ' '),
                        line_color=colors[i % len(colors)]
                    ))
                fig_radar.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                    showlegend=True,
                    paper_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig_radar, use_container_width=True)
                
            with tab_roc:
                st.subheader("Receiver Operating Characteristic (ROC)")
                img_path = f"reports/figures/{disease}_roc_curves.png"
                if os.path.exists(img_path):
                    st.image(Image.open(img_path), use_column_width=True)
                    
            # Feature Importance
            st.markdown("---")
            st.subheader("🧬 Feature Importance (Explainable AI)")
            feat_path = f"reports/figures/{disease}_feature_importance.png"
            if os.path.exists(feat_path):
                st.image(Image.open(feat_path), use_column_width=True)
        else:
            st.warning("Performance metrics not found. Please run the training pipeline first.")

# --- APP ROUTING ---
if st.session_state.logged_in:
    main_dashboard()
else:
    auth_page()
