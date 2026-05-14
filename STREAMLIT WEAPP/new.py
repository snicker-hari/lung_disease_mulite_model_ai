import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms
from transformers import BartModel, BartTokenizer
from torchvision import models
import pandas as pd

# ✅ NEW GEMINI SDK
from google import genai

# PDF
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

# ================= GEMINI =================
# 🔑 Inline API Key
client = genai.Client(api_key="AIzaSyBJMTSMaMRkY___fDzfNRO40JelcLsm4h8")

def gemini_diagnosis(text, prediction):
    try:
        prompt = f"""
        Symptoms: {text}
        Predicted Disease: {prediction}

        Explain:
        - What disease is
        - Why predicted
        - Precautions
        - When to see doctor
        """

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        return response.text if response.text else "No response from Gemini."

    except Exception as e:
        return f"Gemini Error: {e}"

# ================= MODEL =================
class MultiModalClassifier(nn.Module):
    def __init__(self, text_model, image_model, text_feat_dim, image_feat_dim, hidden_dim, num_classes):
        super().__init__()
        self.text_model = text_model
        self.image_model = image_model
        self.text_fc = nn.Linear(text_feat_dim, hidden_dim)
        self.image_fc = nn.Linear(image_feat_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, text_input=None, image_input=None):
        features = None

        if text_input is not None:
            text_outputs = self.text_model(**text_input)
            pooled_text = text_outputs.last_hidden_state.mean(dim=1)
            text_features = self.text_fc(pooled_text)
            features = text_features if features is None else features + text_features

        if image_input is not None:
            image_features = self.image_model(image_input)
            image_features = self.image_fc(image_features)
            features = image_features if features is None else features + image_features

        if text_input is not None and image_input is not None:
            features = features / 2

        return self.classifier(features)

# ================= LOAD =================
@st.cache_resource
def load_model():
    model_name = "facebook/bart-base"
    tokenizer = BartTokenizer.from_pretrained(model_name)

    image_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    image_model.fc = nn.Identity()

    # Freeze CNN
    for param in image_model.parameters():
        param.requires_grad = False

    df = pd.read_csv("dataset.csv")
    labels = sorted(df["labels"].unique().tolist())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MultiModalClassifier(
        BartModel.from_pretrained(model_name),
        image_model,
        768,
        512,
        512,
        len(labels)
    )

    model.load_state_dict(
        torch.load("multimodal_model.pth", map_location=device),
        strict=False
    )

    model.to(device)
    model.eval()

    return model, tokenizer, labels, device

model, tokenizer, label_list, device = load_model()
id2label = {i: l for i, l in enumerate(label_list)}

# ================= TRANSFORM =================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ================= PREDICTION =================
def predict_text(text):
    enc = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(text_input=enc)
    return id2label[torch.argmax(logits).item()]

def predict_image(img):
    img = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(image_input=img)
    return id2label[torch.argmax(logits).item()]

def predict_both(text, img):
    enc = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    enc = {k: v.to(device) for k, v in enc.items()}
    img = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(text_input=enc, image_input=img)
    return id2label[torch.argmax(logits).item()]

# ================= PDF =================
@st.cache_data
def generate_pdf(symptoms, prediction, diagnosis):
    file_path = "report.pdf"

    doc = SimpleDocTemplate(file_path)
    styles = getSampleStyleSheet()

    content = []
    content.append(Paragraph("AI Diagnosis Report", styles['Title']))
    content.append(Spacer(1, 20))
    content.append(Paragraph(f"<b>Symptoms:</b> {symptoms}", styles['Normal']))
    content.append(Spacer(1, 10))
    content.append(Paragraph(f"<b>Prediction:</b> {prediction}", styles['Normal']))
    content.append(Spacer(1, 10))
    content.append(Paragraph("<b>Diagnosis:</b>", styles['Heading2']))
    content.append(Spacer(1, 10))
    content.append(Paragraph(diagnosis, styles['Normal']))
    content.append(Spacer(1, 20))
    content.append(Paragraph("⚠️ This is AI-generated. Consult a doctor.", styles['Italic']))

    doc.build(content)
    return file_path

# ================= UI =================
st.set_page_config(page_title="AI Diagnosis", layout="wide")

st.title("🩺 AI Disease Diagnosis System")

option = st.selectbox("Choose Input Type", ["Text", "Image", "Both"])

text = None
img = None

if option in ["Text", "Both"]:
    text = st.text_area("Enter Symptoms")

if option in ["Image", "Both"]:
    file = st.file_uploader("Upload Image")
    if file:
        img = Image.open(file).convert("RGB")
        st.image(img, width=200)

# ================= SESSION =================
if "prediction_done" not in st.session_state:
    st.session_state.prediction_done = False
if "prediction" not in st.session_state:
    st.session_state.prediction = None
if "diagnosis" not in st.session_state:
    st.session_state.diagnosis = None

# ================= STEP 1 =================
if st.button("🔍 Predict"):

    if option == "Text" and text:
        pred = predict_text(text)

    elif option == "Image" and img:
        pred = predict_image(img)

    elif option == "Both" and text and img:
        pred = predict_both(text, img)

    else:
        st.error("⚠️ Provide input")
        st.stop()

    st.session_state.prediction = pred
    st.session_state.prediction_done = True
    st.session_state.diagnosis = None

# ================= SHOW RESULT =================
if st.session_state.prediction_done:
    st.success(f"Predicted Disease: {st.session_state.prediction}")

    if st.button("🧠 Get AI Diagnosis"):
        input_text = text if text else "Image input"
        diag = gemini_diagnosis(input_text, st.session_state.prediction)
        st.session_state.diagnosis = diag

# ================= SHOW AI =================
if st.session_state.diagnosis:
    st.write(st.session_state.diagnosis)

    pdf = generate_pdf(
        text if text else "Image Input",
        st.session_state.prediction,
        st.session_state.diagnosis
    )

    with open(pdf, "rb") as f:
        st.download_button("📄 Download Report", f, "AI_Report.pdf")

st.warning("⚠️ This is AI-based. Consult a doctor.")