import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import google.generativeai as genai

# 🌐 Streamlit UI Config
st.set_page_config(page_title="OncoVision", page_icon="🧬", layout="centered")

# ✅ Gemini API (Replace with your actual key)
genai.configure(api_key="AIzaSyDk1iOlQ5tNa9t-hex_BmCJ7xlIxpoTAqE")
gemini_model = genai.GenerativeModel("gemini-2.0-flash")

# ✅ Label order used during training (alphabetical)
labels = [
    "all_all_benign", "all_all_early", "all_all_pre", "all_all_pro",
    "brain_cancer_brain_glioma", "brain_cancer_brain_menin", "brain_cancer_brain_tumor",
    "breast_cancer_breast_benign", "breast_cancer_breast_malignant",
    "cervical_cancer_cervix_dyk", "cervical_cancer_cervix_koc", "cervical_cancer_cervix_mep",
    "cervical_cancer_cervix_pab", "cervical_cancer_cervix_sfi",
    "kidney_cancer_kidney_normal", "kidney_cancer_kidney_tumor",
    "lung_and_colon_cancer_colon_aca", "lung_and_colon_cancer_colon_bnt",
    "lung_and_colon_cancer_lung_aca", "lung_and_colon_cancer_lung_bnt",
    "lung_and_colon_cancer_lung_scc",
    "lymphoma_lymph_cll", "lymphoma_lymph_fl", "lymphoma_lymph_mcl",
    "oral_cancer_oral_normal", "oral_cancer_oral_scc"
]

descriptive_map = {
    "all_all_benign": "Acute Lymphoblastic Leukemia (ALL) - Benign",
    "all_all_early": "Acute Lymphoblastic Leukemia (ALL) - Early",
    "all_all_pre": "Acute Lymphoblastic Leukemia (ALL) - Pre",
    "all_all_pro": "Acute Lymphoblastic Leukemia (ALL) - Pro",
    "brain_cancer_brain_glioma": "Brain Cancer - Glioma",
    "brain_cancer_brain_menin": "Brain Cancer - Meningioma",
    "brain_cancer_brain_tumor": "Brain Cancer - Pituitary Tumor",
    "breast_cancer_breast_benign": "Breast Cancer - Benign",
    "breast_cancer_breast_malignant": "Breast Cancer - Malignant",
    "cervical_cancer_cervix_dyk": "Cervical Cancer - Dyskeratotic",
    "cervical_cancer_cervix_koc": "Cervical Cancer - Koilocytotic",
    "cervical_cancer_cervix_mep": "Cervical Cancer - Metaplastic",
    "cervical_cancer_cervix_pab": "Cervical Cancer - Parabasal",
    "cervical_cancer_cervix_sfi": "Cervical Cancer - Superficial-Intermediate",
    "kidney_cancer_kidney_normal": "Kidney Cancer - Normal",
    "kidney_cancer_kidney_tumor": "Kidney Cancer - Tumor",
    "lung_and_colon_cancer_colon_aca": "Colon Cancer - Adenocarcinoma",
    "lung_and_colon_cancer_colon_bnt": "Colon Cancer - Benign Tissue",
    "lung_and_colon_cancer_lung_aca": "Lung Cancer - Adenocarcinoma",
    "lung_and_colon_cancer_lung_bnt": "Lung Cancer - Benign Tissue",
    "lung_and_colon_cancer_lung_scc": "Lung Cancer - SCC (Squamous Cell Carcinoma)",
    "lymphoma_lymph_cll": "Lymphoma - Chronic Lymphocytic Leukemia",
    "lymphoma_lymph_fl": "Lymphoma - Follicular Lymphoma",
    "lymphoma_lymph_mcl": "Lymphoma - Mantle Cell Lymphoma",
    "oral_cancer_oral_normal": "Oral Cancer - Normal",
    "oral_cancer_oral_scc": "Oral Cancer - SCC (Squamous Cell Carcinoma)"
}

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(r"D:/Multi class cancer/best_model.h5")

model = load_model()

# 🌿 Title
st.markdown("""
    <h1 style='text-align: center; color: teal;'>
        🧬 OncoVision
    </h1>
""", unsafe_allow_html=True)

st.subheader("Multi-Cancer Image Classifier using CNN")
st.divider()

# 📄 Upload
uploaded_file = st.file_uploader("📄 Upload a tissue image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="🖼 Uploaded Image", use_container_width=True)

    if st.button("🧠 Predict"):
        with st.spinner("🔍 Analyzing..."):
            img_resized = img.resize((224, 224))
            img_array = image.img_to_array(img_resized) / 255.0
            input_array = np.expand_dims(img_array, axis=0)

            pred = model.predict(input_array)[0]
            pred_index = np.argmax(pred)
            predicted_label = labels[pred_index]
            confidence_score = pred[pred_index] * 100
            description_text = descriptive_map.get(predicted_label, "Unknown class")

            st.markdown(f"""
                <div style='background-color:#f0f8ff; border-left: 5px solid #4b9cd3; padding: 20px; border-radius: 10px;'>
                    <h4 style='color:#1a3c6c;'>🧠 Prediction: <span style='color:#333;'>{description_text}</span></h4>
                    <h5 style='color:#1a3c6c;'>🎯 Confidence: <span style='color:#0b9444;'>{confidence_score:.2f}%</span></h5>
                </div>
                <br>
            """, unsafe_allow_html=True)

            # 📖 Gemini info
            prompt = f"Give a short 5-line description about {description_text} in simple terms."
            try:
                gemini_response = gemini_model.generate_content(prompt)
                description = gemini_response.text.strip()
                st.markdown(f"""
                    <br>
                    <div style='background-color:#e6f7ff; border: 1px solid #b3daff; padding: 15px; border-radius: 8px;'>
                        <h5 style='color:#005580;'>📖 About the Predicted Cancer</h5>
                        <p style='color:#333;'>{description}</p>
                    </div>
                """, unsafe_allow_html=True)
            except Exception as e:
                st.error(f"❌ Gemini API Error: {e}")

            # 📊 Bar chart
            st.subheader("🔬 Model Confidence for Each Class")
            fig, ax = plt.subplots(figsize=(8, 5))
            bars = ax.barh([descriptive_map.get(label, label) for label in labels], pred, color='lightseagreen')
            ax.set_xlim(0, 1)
            ax.set_xlabel("Confidence")
            ax.set_title("Model Confidence", fontsize=14)
            ax.invert_yaxis()

            for i, bar in enumerate(bars):
                ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                        f"{pred[i]*100:.2f}%", va='center')

            st.pyplot(fig)
