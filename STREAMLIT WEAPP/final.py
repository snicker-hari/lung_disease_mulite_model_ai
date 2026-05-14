# ==============================
# IMPORTS
# ==============================
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms
from transformers import BartModel, BartTokenizer
from torchvision import models
import pandas as pd
import google.generativeai as genai

# ==============================
# GEMINI SETUP
# ==============================
genai.configure(api_key="AIzaSyCsIAG9L0XuVL9xrsgX5EwHuiD80a0z0r4")  # 🔑 replace with your key
gemini_model = genai.GenerativeModel("gemini-2.5-flash")

# ==============================
# MODEL CLASS (UNCHANGED)
# ==============================
class MultiModalClassifier(nn.Module):
    def __init__(self, text_model, image_model, text_feat_dim, image_feat_dim, hidden_dim, num_classes):
        super(MultiModalClassifier, self).__init__()
        self.text_model = text_model
        self.image_model = image_model
        self.text_fc = nn.Linear(text_feat_dim, hidden_dim)
        self.image_fc = nn.Linear(image_feat_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, text_input=None, image_input=None):
        features = None
        if text_input is not None:
            text_input_filtered = {k: v for k, v in text_input.items() if k != "labels"}
            text_outputs = self.text_model(**text_input_filtered)
            pooled_text = text_outputs.last_hidden_state.mean(dim=1)
            text_features = self.text_fc(pooled_text)
            features = text_features if features is None else features + text_features
        if image_input is not None:
            image_features = self.image_model(image_input)
            image_features = self.image_fc(image_features)
            features = image_features if features is None else features + image_features
        if (text_input is not None) and (image_input is not None):
            features = features / 2
        logits = self.classifier(features)
        return logits

# ==============================
# LOAD MODEL
# ==============================
@st.cache_resource
def load_model():
    model_name = "facebook/bart-base"
    tokenizer = BartTokenizer.from_pretrained(model_name)

    image_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    image_model.fc = nn.Identity()

    text_df = pd.read_csv("dataset.csv")
    label_list = text_df['labels'].unique().tolist()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MultiModalClassifier(
        text_model=BartModel.from_pretrained(model_name),
        image_model=image_model,
        text_feat_dim=768,
        image_feat_dim=512,
        hidden_dim=512,
        num_classes=len(label_list)
    )

    model.load_state_dict(torch.load("multimodal_model.pth", map_location=device))
    model.to(device)
    model.eval()

    return model, tokenizer, label_list, device

model, tokenizer, label_list, device = load_model()

# ==============================
# TRANSFORMS
# ==============================
image_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

label2id = {label: idx for idx, label in enumerate(label_list)}
id2label = {idx: label for label, idx in label2id.items()}

# ==============================
# INFERENCE FUNCTIONS (UNCHANGED)
# ==============================
def inference_text(model, tokenizer, text, device, max_length=128):
    encoding = tokenizer(text, padding="max_length", truncation=True, max_length=max_length, return_tensors="pt")
    for key in encoding:
        encoding[key] = encoding[key].to(device)
    with torch.no_grad():
        logits = model(text_input=encoding, image_input=None)
    pred_id = torch.argmax(logits, dim=1).item()
    return id2label[pred_id]

def inference_image(model, image, transform, device):
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(text_input=None, image_input=image)
    pred_id = torch.argmax(logits, dim=1).item()
    return id2label[pred_id]

def inference_both(model, tokenizer, text, image, transform, device, max_length=128):
    encoding = tokenizer(text, padding="max_length", truncation=True, max_length=max_length, return_tensors="pt")
    for key in encoding:
        encoding[key] = encoding[key].to(device)
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(text_input=encoding, image_input=image)
    pred_id = torch.argmax(logits, dim=1).item()
    return id2label[pred_id]

# ==============================
# GEMINI DIAGNOSIS FUNCTION
# ==============================
def get_diagnosis(prediction, symptoms=None):
    try:
        prompt = f"""
        You are a medical assistant.

        Predicted disease: {prediction}
        Symptoms: {symptoms if symptoms else "Not provided"}

        Provide:
        1. Simple explanation
        2. Causes
        3. Precautions
        4. When to see a doctor

        Keep it simple.
        """

        response = gemini_model.generate_content(prompt)
        return response.text

    except Exception as e:
        return f"Gemini Error: {str(e)}"

# ==============================
# UI
# ==============================
st.title("🩺 MultiModal Disease Classifier")
st.subheader("AI + Gemini Diagnosis System")

st.warning("⚠️ This is not a real medical diagnosis. Consult a doctor.")

option = st.selectbox(
    "Choose Input Method",
    ("Text Only", "Image Only", "Text and Image")
)

text_input = None
image_input = None

if option in ["Text Only", "Text and Image"]:
    text_input = st.text_area("Enter Symptoms")

if option in ["Image Only", "Text and Image"]:
    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])
    if uploaded_file:
        image_input = Image.open(uploaded_file).convert("RGB")
        st.image(image_input, caption="Preview", width=200)

# ==============================
# PREDICTION + GEMINI
# ==============================
if st.button("🔍 Predict"):

    if option == "Text Only" and text_input:
        prediction = inference_text(model, tokenizer, text_input, device)
        st.success(f"Prediction: {prediction}")

        diagnosis = get_diagnosis(prediction, text_input)
        st.markdown("### 🧠 AI Diagnosis")
        st.write(diagnosis)

    elif option == "Image Only" and image_input:
        prediction = inference_image(model, image_input, image_transforms, device)
        st.success(f"Prediction: {prediction}")

        diagnosis = get_diagnosis(prediction)
        st.markdown("### 🧠 AI Diagnosis")
        st.write(diagnosis)

    elif option == "Text and Image" and text_input and image_input:
        prediction = inference_both(model, tokenizer, text_input, image_input, image_transforms, device)
        st.success(f"Prediction: {prediction}")

        diagnosis = get_diagnosis(prediction, text_input)
        st.markdown("### 🧠 AI Diagnosis")
        st.write(diagnosis)

    else:
        st.error("Please provide required inputs")