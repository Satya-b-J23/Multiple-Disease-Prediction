import pickle
import streamlit as st
from streamlit_option_menu import option_menu
import os
import pandas as pd
from datetime import datetime
import requests
from streamlit_lottie import st_lottie
import time
import plotly.graph_objects as go

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Health Assistant AI",
    layout="wide",
    page_icon="🧑‍⚕️"
)

# --- LOAD MODELS ---
working_dir = os.path.dirname(os.path.abspath(__file__))

try:
    diabetes_model = pickle.load(open(f'{working_dir}/saved_models/diabetes_model.sav', 'rb'))
    heart_disease_model = pickle.load(open(f'{working_dir}/saved_models/heart_disease_model.sav', 'rb'))
    parkinsons_model = pickle.load(open(f'{working_dir}/saved_models/parkinsons_model.sav', 'rb'))
except FileNotFoundError:
    st.error("⚠️ Model files not found. Run 'train_models.py' first.")
    st.stop()

# --- CUSTOM FUNCTIONS ---

def load_lottieurl(url):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

def save_to_csv(data, filename):
    history_dir = os.path.join(working_dir, 'history')
    os.makedirs(history_dir, exist_ok=True)
    filepath = os.path.join(history_dir, filename)
    new_df = pd.DataFrame([data])
    if not os.path.isfile(filepath):
        new_df.to_csv(filepath, index=False)
    else:
        new_df.to_csv(filepath, mode='a', header=False, index=False)

def generate_report(patient_name, disease, data, result):
    report_text = f"--- MEDICAL PREDICTION REPORT ---\n"
    report_text += f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    report_text += f"Patient Name: {patient_name}\n"
    report_text += f"Disease Model: {disease}\n"
    report_text += f"---------------------------------\n"
    report_text += f"INPUT DATA:\n"
    for key, value in data.items():
        report_text += f"{key}: {value}\n"
    report_text += f"---------------------------------\n"
    report_text += f"PREDICTION RESULT:\n{result}\n"
    report_text += f"---------------------------------\n"
    report_text += f"AI RECOMMENDATION:\n"
    if "HIGH RISK" in result:
        report_text += " - Immediate consultation with a specialist is recommended.\n"
        report_text += " - Adopt a stricter diet and exercise plan.\n"
    else:
        report_text += " - Maintain current healthy lifestyle.\n"
        report_text += " - Regular checkups suggested.\n"
    return report_text

def plot_gauge(value, title="Risk Level"):
    """
    Creates a gauge chart to visualize risk.
    """
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = value,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': title},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': 'lightgreen'},
                {'range': [50, 100], 'color': 'salmon'}],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90}}))
    st.plotly_chart(fig, use_container_width=True)

# --- ASSETS ---
lottie_health = load_lottieurl("https://lottie.host/02c3eb3e-555e-49c0-96ba-4a6c6508922c/y2jX2X4kFq.json")

# --- CUSTOM CSS STYLING ---
st.markdown("""
    <style>
        .stApp { background-color: #f8f9fa; }
        [data-testid="stSidebar"] { background-color: #ffffff; border-right: 1px solid #ddd; }
        div.stButton > button {
            background-color: #0d6efd; color: white; border-radius: 8px; padding: 10px 24px;
            font-size: 16px; font-weight: 600; border: none; width: 100%; transition: 0.3s;
        }
        div.stButton > button:hover { background-color: #0b5ed7; transform: scale(1.02); }
        h1 { color: #212529; font-family: 'Segoe UI', sans-serif; }
        .report-box { border: 1px solid #ddd; padding: 20px; border-radius: 10px; background-color: white; margin-top: 20px; }
    </style>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    if lottie_health:
        st_lottie(lottie_health, height=150, key="sidebar_anim")
    
    selected = option_menu('Medi-AI System',
                          ['Diabetes Prediction', 'Heart Disease Prediction', 'Parkinsons Prediction', 'Patient History'],
                          icons=['activity', 'heart', 'person', 'clock-history'],
                          menu_icon="hospital",
                          default_index=0,
                          styles={"nav-link-selected": {"background-color": "#0d6efd"}})
    
    st.markdown("---")
    st.markdown("### 👨‍💻 Developer Profile")
    st.image("my_profile.jpg", width=150) 
    
    st.markdown("**Created by SATYABAN JENA**")
    st.markdown("🚀 Data Science Enthusiast")
    st.markdown("📧 [jsatya456@gmail.com](mailto:jssatya456@gmail.com)")
    st.markdown("🔗 [LinkedIn Profile](linkedin.com/in/satyaban-jena-ba1653276)") 
    st.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=40)
    st.markdown("Experienced in Data Science & Machine Learning.")
    st.caption("© 2024 Health AI Project")
# --- MAIN LOGIC ---

# 1. DIABETES PAGE
if selected == 'Diabetes Prediction':
    st.title('🩸 Diabetes Risk Assessment')
    st.markdown("AI-powered analysis to detect the probability of diabetes.")
    
    patient_name = st.text_input('Patient Name', placeholder="e.g. John Doe")

    with st.container():
        col1, col2, col3 = st.columns(3)
        with col1:
            Pregnancies = st.text_input('Number of Pregnancies', '0')
            SkinThickness = st.text_input('Skin Thickness', '20')
            DiabetesPedigreeFunction = st.text_input('Diabetes Pedigree Function', '0.5')
        with col2:
            Glucose = st.text_input('Glucose Level', '100')
            Insulin = st.text_input('Insulin Level', '80')
            Age = st.text_input('Age', '30')
        with col3:
            BloodPressure = st.text_input('Blood Pressure', '70')
            BMI = st.text_input('BMI value', '25.0')

    if st.button('Analyze Risk'):
        if not patient_name:
            st.warning("⚠️ Please enter a Patient Name.")
        # INPUT VALIDATION
        elif float(Age) < 0 or float(Age) > 120:
             st.error("⚠️ Age must be between 0 and 120.")
        elif float(Glucose) < 0:
             st.error("⚠️ Glucose cannot be negative.")
        else:
            try:
                progress_text = "Analyzing clinical data..."
                my_bar = st.progress(0, text=progress_text)
                for percent_complete in range(100):
                    time.sleep(0.01)
                    my_bar.progress(percent_complete + 1, text=progress_text)
                time.sleep(0.2)
                my_bar.empty()

                user_input = [float(Pregnancies), float(Glucose), float(BloodPressure), 
                              float(SkinThickness), float(Insulin), float(BMI), 
                              float(DiabetesPedigreeFunction), float(Age)]
                
                prediction = diabetes_model.predict([user_input])
                
                # --- RESULT DISPLAY SECTION ---
                st.markdown("---")
                res_col1, res_col2 = st.columns([2, 1])
                
                with res_col1:
                    if prediction[0] == 1:
                        result = "HIGH RISK: The patient is likely diabetic."
                        st.error(f"### {result}")
                        st.markdown("""
                        **Recommended Actions:**
                        * 🥦 **Diet:** Switch to a low-glycemic index diet.
                        * 🏃 **Exercise:** 30 mins of cardio daily.
                        * 🩺 **Medical:** Schedule an HbA1c test immediately.
                        """)
                        gauge_val = 85 # Simulated high probability
                    else:
                        result = "LOW RISK: The patient is likely not diabetic."
                        st.success(f"### {result}")
                        st.markdown("""
                        **Recommended Actions:**
                        * ✅ Maintain current healthy lifestyle.
                        * 💧 Stay hydrated and monitor sugar intake periodically.
                        """)
                        gauge_val = 15 # Simulated low probability
                
                with res_col2:
                    plot_gauge(gauge_val, "Diabetes Risk Score")

                # SAVE & DOWNLOAD
                input_data = {
                    'Pregnancies': Pregnancies, 'Glucose': Glucose, 'BloodPressure': BloodPressure,
                    'SkinThickness': SkinThickness, 'Insulin': Insulin, 'BMI': BMI,
                    'DPF': DiabetesPedigreeFunction, 'Age': Age
                }
                save_data = input_data.copy()
                save_data['Date'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                save_data['Patient Name'] = patient_name
                save_data['Result'] = result
                save_to_csv(save_data, 'diabetes_history.csv')

                report = generate_report(patient_name, "Diabetes", input_data, result)
                st.download_button(label="📥 Download Medical Report", data=report, file_name=f"diabetes_report_{patient_name}.txt", mime="text/plain")

            except ValueError:
                st.error("Please enter valid numerical values.")

# 2. HEART DISEASE PAGE
if selected == 'Heart Disease Prediction':
    st.title('❤️ Heart Disease Risk Assessment')
    
    patient_name = st.text_input('Patient Name', placeholder="e.g. Jane Smith")

    with st.container():
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.text_input('Age', '50')
            trestbps = st.text_input('Resting Blood Pressure', '120')
            restecg = st.text_input('Resting ECG results', '0')
            oldpeak = st.text_input('ST depression', '1.0')
            thal = st.text_input('Thal (0-3)', '2')
        with col2:
            sex = st.text_input('Sex (1=Male, 0=Female)', '1')
            chol = st.text_input('Serum Cholestoral', '200')
            thalach = st.text_input('Max Heart Rate', '150')
            slope = st.text_input('Slope', '1')
        with col3:
            cp = st.text_input('Chest Pain types (0-3)', '1')
            fbs = st.text_input('Fasting Blood Sugar > 120', '0')
            exang = st.text_input('Exercise Induced Angina', '0')
            ca = st.text_input('Major vessels (0-3)', '0')

    if st.button('Analyze Heart Health'):
        if not patient_name:
            st.warning("⚠️ Please enter a Patient Name.")
        elif float(age) < 0 or float(age) > 120:
             st.error("⚠️ Age must be between 0 and 120.")
        else:
            try:
                with st.spinner('Analyzing cardiac parameters...'):
                    time.sleep(1)
                    user_input = [float(age), float(sex), float(cp), float(trestbps), float(chol), 
                                  float(fbs), float(restecg), float(thalach), float(exang), 
                                  float(oldpeak), float(slope), float(ca), float(thal)]
                    prediction = heart_disease_model.predict([user_input])

                st.markdown("---")
                res_col1, res_col2 = st.columns([2, 1])

                with res_col1:
                    if prediction[0] == 1:
                        result = "HIGH RISK: The patient shows signs of heart disease."
                        st.error(f"### {result}")
                        st.markdown("""
                        **Recommendations:**
                        * 🚑 **Urgent:** Consult a cardiologist.
                        * 🧂 **Diet:** Reduce salt and saturated fats.
                        * 🚬 **Lifestyle:** Stop smoking if applicable.
                        """)
                        gauge_val = 90
                    else:
                        result = "LOW RISK: The patient has a healthy heart profile."
                        st.success(f"### {result}")
                        st.markdown("**Recommendation:** Continue regular exercise and balanced diet.")
                        gauge_val = 10
                
                with res_col2:
                    plot_gauge(gauge_val, "Cardiac Risk Score")

                # Save & Download
                input_data = {
                    'Age': age, 'Sex': sex, 'CP': cp, 'Trestbps': trestbps, 'Chol': chol,
                    'Fbs': fbs, 'Restecg': restecg, 'Thalach': thalach, 'Exang': exang,
                    'Oldpeak': oldpeak, 'Slope': slope, 'Ca': ca, 'Thal': thal
                }
                save_data = input_data.copy()
                save_data['Date'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                save_data['Patient Name'] = patient_name
                save_data['Result'] = result
                save_to_csv(save_data, 'heart_history.csv')

                report = generate_report(patient_name, "Heart Disease", input_data, result)
                st.download_button(label="📥 Download Medical Report", data=report, file_name=f"heart_report_{patient_name}.txt", mime="text/plain")

            except ValueError:
                st.error("Please enter valid numerical values.")

# 3. PARKINSONS PAGE
if selected == "Parkinsons Prediction":
    st.title("🧠 Parkinson's Disease Assessment")
    
    patient_name = st.text_input('Patient Name')
    st.info("Input vocal parameters (MDVP, Shimmer, Jitter, etc.) below.")

    with st.expander("Show Vocal Parameters Input Form", expanded=True):
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            fo = st.text_input('MDVP:Fo(Hz)', '119.99')
            RAP = st.text_input('MDVP:RAP', '0.003')
            APQ3 = st.text_input('Shimmer:APQ3', '0.01')
            HNR = st.text_input('HNR', '20')
            D2 = st.text_input('D2', '2.0')
        with col2:
            fhi = st.text_input('MDVP:Fhi(Hz)', '157.3')
            PPQ = st.text_input('MDVP:PPQ', '0.002')
            APQ5 = st.text_input('Shimmer:APQ5', '0.02')
            RPDE = st.text_input('RPDE', '0.4')
            PPE = st.text_input('PPE', '0.2')
        with col3:
            flo = st.text_input('MDVP:Flo(Hz)', '75.0')
            DDP = st.text_input('Jitter:DDP', '0.01')
            APQ = st.text_input('MDVP:APQ', '0.02')
            DFA = st.text_input('DFA', '0.7')
        with col4:
            Jitter_percent = st.text_input('MDVP:Jitter(%)', '0.007')
            Shimmer = st.text_input('MDVP:Shimmer', '0.04')
            DDA = st.text_input('Shimmer:DDA', '0.05')
            spread1 = st.text_input('spread1', '-4.0')
        with col5:
            Jitter_Abs = st.text_input('MDVP:Jitter(Abs)', '0.00007')
            Shimmer_dB = st.text_input('MDVP:Shimmer(dB)', '0.4')
            NHR = st.text_input('NHR', '0.01')
            spread2 = st.text_input('spread2', '0.2')

    if st.button("Analyze Neurological Status"):
        if not patient_name:
            st.warning("⚠️ Please enter a Patient Name.")
        else:
            try:
                with st.spinner('Processing vocal patterns...'):
                    time.sleep(1)
                    user_input = [float(fo), float(fhi), float(flo), float(Jitter_percent), 
                                  float(Jitter_Abs), float(RAP), float(PPQ), float(DDP), 
                                  float(Shimmer), float(Shimmer_dB), float(APQ3), float(APQ5), 
                                  float(APQ), float(DDA), float(NHR), float(HNR), float(RPDE), 
                                  float(DFA), float(spread1), float(spread2), float(D2), float(PPE)]
                    
                    prediction = parkinsons_model.predict([user_input])

                st.markdown("---")
                res_col1, res_col2 = st.columns([2, 1])

                with res_col1:
                    if prediction[0] == 1:
                        result = "HIGH RISK: The patient shows signs of Parkinson's."
                        st.error(f"### {result}")
                        st.markdown("**Recommendation:** Neurological evaluation required.")
                        gauge_val = 80
                    else:
                        result = "LOW RISK: The patient is likely healthy."
                        st.success(f"### {result}")
                        gauge_val = 20
                
                with res_col2:
                    plot_gauge(gauge_val, "Neuro Risk Score")

                # Save & Download
                input_data = {'MDVP:Fo(Hz)': fo, 'MDVP:Fhi(Hz)': fhi, 'MDVP:Flo(Hz)': flo, 'Result': result}
                save_data = input_data.copy()
                save_data['Date'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                save_data['Patient Name'] = patient_name
                save_data['Result'] = result
                save_to_csv(save_data, 'parkinsons_history.csv')

                report = generate_report(patient_name, "Parkinsons", input_data, result)
                st.download_button(label="📥 Download Medical Report", data=report, file_name=f"parkinsons_report_{patient_name}.txt", mime="text/plain")

            except ValueError:
                st.error("Please enter valid numerical values.")

# 4. HISTORY PAGE
if selected == 'Patient History':
    st.title("📂 Patient History Records")
    
    col1, col2 = st.columns([1, 3])
    with col1:
        history_type = st.radio("Select Database", ["Diabetes Records", "Heart Disease Records", "Parkinsons Records"])
    
    with col2:
        history_folder = os.path.join(working_dir, 'history')
        if history_type == "Diabetes Records":
            file_path = os.path.join(history_folder, 'diabetes_history.csv')
        elif history_type == "Heart Disease Records":
            file_path = os.path.join(history_folder, 'heart_history.csv')
        else:
            file_path = os.path.join(history_folder, 'parkinsons_history.csv')
            
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            st.dataframe(df, use_container_width=True)
            
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Full Database as CSV",
                data=csv,
                file_name=f"{history_type.replace(' ', '_')}.csv",
                mime='text/csv',
            )
        else:
            st.info(f"No records found for {history_type} yet.")