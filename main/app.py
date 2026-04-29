"""
Eye Disease Classification - Premium Streamlit Demo App (PyTorch)
Upload a retinal image to predict the disease category with a high-end UI.
"""

import streamlit as st
import numpy as np
from PIL import Image
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import transforms, models
import base64

# ============================================================
# CONFIG
# ============================================================
IMG_SIZE = 224
NUM_CLASSES = 4
CLASS_NAMES = ['cataract', 'diabetic_retinopathy', 'glaucoma', 'normal']
CLASS_DESCRIPTIONS = {
    'cataract': 'Clouding of the lens in the eye, leading to a decrease in vision.',
    'diabetic_retinopathy': 'Complication of diabetes affecting blood vessels in the retina.',
    'glaucoma': 'Condition that damages the optic nerve, often linked to high pressure.',
    'normal': 'Healthy retinal image with no detectable signs of the listed diseases.',
}
CLASS_COLORS = {
    'cataract': '#FF416C, #FF4B2B',           # Vibrant Red/Orange gradient
    'diabetic_retinopathy': '#FDFC47, #24FE41', # Neon Green/Yellow gradient
    'glaucoma': '#8E2DE2, #4A00E0',           # Deep Purple gradient
    'normal': '#00c6ff, #0072ff',             # Clean Blue gradient
}
BASE_COLORS = {
    'cataract': '#FF4B2B',
    'diabetic_retinopathy': '#24FE41',
    'glaucoma': '#8E2DE2',
    'normal': '#00c6ff',
}

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best_model.pth"

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def build_model():
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, NUM_CLASSES),
    )
    return model

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    model = build_model()
    model.load_state_dict(torch.load(str(MODEL_PATH), map_location='cpu', weights_only=True))
    model.eval()
    return model

def predict(model, image: Image.Image):
    img = image.convert('RGB')
    tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)[0].numpy()
    return probs

# ============================================================
# PREMIUM UI STYLING (Glassmorphism & Dark Mode)
# ============================================================
st.set_page_config(page_title="Retina.AI | Diagnosis", page_icon="👁️", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
        
        /* Global App Styling */
        .stApp {
            background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
            color: #ffffff;
            font-family: 'Outfit', sans-serif !important;
        }
        
        /* Hide default Streamlit elements */
        header {visibility: hidden;}
        footer {visibility: hidden;}
        
        /* Typography */
        h1, h2, h3, h4, h5, h6, p, span {
            font-family: 'Outfit', sans-serif !important;
        }

        .premium-title {
            font-size: 4rem;
            font-weight: 800;
            background: linear-gradient(to right, #00c6ff, #0072ff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-align: center;
            margin-bottom: 0px;
            padding-bottom: 0px;
            letter-spacing: -1px;
        }

        .premium-subtitle {
            font-size: 1.2rem;
            font-weight: 300;
            color: #b2bec3;
            text-align: center;
            margin-top: -10px;
            margin-bottom: 3rem;
            letter-spacing: 1px;
        }

        /* Glassmorphism Panel */
        .glass-panel {
            background: rgba(255, 255, 255, 0.03);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border-radius: 20px;
            border: 1px solid rgba(255, 255, 255, 0.05);
            padding: 30px;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }
        
        .glass-panel:hover {
            transform: translateY(-5px);
            box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.4);
            border: 1px solid rgba(255, 255, 255, 0.1);
        }

        /* Custom Progress Bar container */
        .prog-container {
            width: 100%;
            background-color: rgba(255, 255, 255, 0.05);
            border-radius: 10px;
            margin-top: 8px;
            margin-bottom: 20px;
            overflow: hidden;
            border: 1px solid rgba(255,255,255,0.05);
            box-shadow: inset 0 2px 4px rgba(0,0,0,0.3);
        }

        .prog-bar {
            height: 14px;
            border-radius: 10px;
            transition: width 1.5s cubic-bezier(0.1, 0.9, 0.2, 1);
        }
        
        /* Prediction Card */
        .pred-card {
            border-radius: 20px;
            padding: 2rem;
            text-align: center;
            margin-bottom: 2rem;
            box-shadow: 0 10px 30px rgba(0,0,0,0.5);
            animation: fadeIn 1s ease-out;
        }
        
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .pred-title {
            font-size: 2.5rem;
            font-weight: 800;
            margin: 0;
            color: #fff;
            text-shadow: 0 2px 10px rgba(0,0,0,0.3);
        }
        
        .pred-conf {
            font-size: 1.5rem;
            font-weight: 600;
            margin-top: 10px;
            color: rgba(255,255,255,0.9);
        }
        
        /* Custom File Uploader adjustments */
        [data-testid="stFileUploader"] {
            background: rgba(255, 255, 255, 0.02);
            border: 1px dashed rgba(255, 255, 255, 0.2);
            border-radius: 15px;
            padding: 20px;
            transition: all 0.3s ease;
        }
        [data-testid="stFileUploader"]:hover {
            border-color: #00c6ff;
            background: rgba(255, 255, 255, 0.05);
        }

    </style>
""", unsafe_allow_html=True)

# ============================================================
# APP LAYOUT
# ============================================================
st.markdown('<h1 class="premium-title">Retina.AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="premium-subtitle">Advanced Deep Learning for Ocular Disease Classification</p>', unsafe_allow_html=True)

# Load Model
model = load_model()

# Sidebar for Info
with st.sidebar:
    st.markdown("""
        <div style="text-align: center; margin-bottom: 2rem;">
            <h2 style="background: linear-gradient(to right, #00c6ff, #0072ff); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 800;">
            KaggleHacX'26
            </h2>
            <p style="color: #a0aec0; font-size: 0.9rem;">Diagnostic Vision System</p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="glass-panel" style="padding: 15px; margin-bottom: 20px;">', unsafe_allow_html=True)
    st.markdown("### 🔬 Model Specs")
    st.markdown("**Architecture:** EfficientNetB0")
    st.markdown("**Weights:** Fine-tuned on ~4.2k images")
    st.markdown("**Input Size:** 224x224 RGB")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="glass-panel" style="padding: 15px;">', unsafe_allow_html=True)
    st.markdown("### 🏷️ Categories")
    for cls in CLASS_NAMES:
        col_hex = BASE_COLORS[cls]
        st.markdown(f"""
        <div style="display: flex; align-items: center; margin-bottom: 8px;">
            <div style="width: 12px; height: 12px; border-radius: 50%; background-color: {col_hex}; margin-right: 10px; box-shadow: 0 0 8px {col_hex};"></div>
            <span style="font-weight: 600; color: #dfe6e9;">{cls.replace('_', ' ').title()}</span>
        </div>
        """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# Main Content Area
col1, col2 = st.columns([1, 1.2], gap="large")

with col1:
    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
    st.markdown("### 📤 Upload Scan")
    uploaded_file = st.file_uploader("", type=['png', 'jpg', 'jpeg'], help="Upload a high-resolution retinal fundus image.")
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<p style='color:#a0aec0; font-size: 0.9rem; margin-bottom: 5px;'>Image Preview</p>", unsafe_allow_html=True)
        st.image(image, use_container_width=True, output_format="PNG")
    else:
        st.markdown("""
            <div style="text-align: center; padding: 40px 20px; color: #636e72;">
                <h1 style="font-size: 4rem; margin: 0; opacity: 0.5;">👁️</h1>
                <p style="margin-top: 10px; font-weight: 600;">Awaiting Input</p>
                <p style="font-size: 0.8rem; font-weight: 300;">Please upload a .jpg or .png file</p>
            </div>
        """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    if uploaded_file is not None:
        if model is not None:
            with st.spinner("Executing neural inference..."):
                predictions = predict(model, image)
                pred_idx = np.argmax(predictions)
                pred_class = CLASS_NAMES[pred_idx]
                confidence = predictions[pred_idx] * 100

            gradient = CLASS_COLORS[pred_class]
            base_col = BASE_COLORS[pred_class]
            
            # Primary Prediction Card
            st.markdown(f"""
            <div class="pred-card" style="background: linear-gradient(135deg, {gradient});">
                <p style="color: rgba(255,255,255,0.8); font-weight: 600; margin-bottom: 0; letter-spacing: 2px; text-transform: uppercase;">Primary Diagnosis</p>
                <h2 class="pred-title">{pred_class.replace('_', ' ').title()}</h2>
                <div class="pred-conf">Confidence: {confidence:.2f}%</div>
                <hr style="border-top: 1px solid rgba(255,255,255,0.2); margin: 15px 0;">
                <p style="margin: 0; font-size: 1rem; color: rgba(255,255,255,0.9); font-weight: 300;">{CLASS_DESCRIPTIONS[pred_class]}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Detailed Probability Breakdown in a Glass Panel
            st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
            st.markdown("<h3 style='margin-bottom: 20px;'>📊 Diagnostic Probabilities</h3>", unsafe_allow_html=True)
            
            for i, cls in enumerate(CLASS_NAMES):
                prob = float(predictions[i]) * 100
                cls_gradient = CLASS_COLORS[cls]
                
                st.markdown(f"""
                <div style="display: flex; justify-content: space-between; align-items: flex-end; margin-bottom: 2px;">
                    <span style="font-weight: 600; font-size: 1.1rem; color: #fff;">{cls.replace('_', ' ').title()}</span>
                    <span style="font-weight: 300; font-size: 1rem; color: #b2bec3;">{prob:.1f}%</span>
                </div>
                <div class="prog-container">
                    <div class="prog-bar" style="width: {prob}%; background: linear-gradient(90deg, {cls_gradient}); box-shadow: 0 0 10px {BASE_COLORS[cls]};"></div>
                </div>
                """, unsafe_allow_html=True)
                
            st.markdown('</div>', unsafe_allow_html=True)

        else:
            st.error("⚠️ AI Model Weights Missing. Please ensure `best_model.pth` is located in the `models/` directory.")
    else:
        # Empty state for col2
        st.markdown('<div class="glass-panel" style="height: 100%; display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center; min-height: 400px;">', unsafe_allow_html=True)
        st.markdown("""
            <h2 style="color: #a0aec0; font-weight: 300;">Ready for Analysis</h2>
            <p style="color: #636e72; font-size: 1rem; max-width: 300px;">Upload a scan on the left to initiate the diagnostic pipeline.</p>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
