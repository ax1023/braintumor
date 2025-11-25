import streamlit as st
import torch
from unet import UNet
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

st.title("Brain Tumor Prediction")
@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet().to(device)
    model.load_state_dict(torch.load("best_model.pth", map_location=device))
    model.eval()
    return model, device

model, device = load_model()
uploaded_file = st.file_uploader("Upload a brain MRI image", type=["png", "jpg", "jpeg"])
if uploaded_file is not None:
    image = np.array(Image.open(uploaded_file).convert("RGB"))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    transformation = A.Compose([
        A.Resize(128, 128),
        ToTensorV2()
    ])
    augmented = transformation(image=image)
    image = augmented['image']
    image_uint8 = (image.cpu().numpy().clip(0, 255)).astype(np.uint8)
    image = image.float().to(device)
    with torch.no_grad():
        pred = torch.sigmoid(model(image.unsqueeze(0).to(device)))
        pred = (pred > 0.5).float().squeeze().cpu().numpy()

    # Overlay pred on original image for better visualitazion and turn pred to green color
    pred_colored = np.zeros((pred.shape[0], pred.shape[1], 3), dtype=np.uint8)
    pred_colored[..., 1] = (pred * 255).astype(np.uint8)  # Green channel
    overlay = cv2.addWeighted(image_uint8.transpose(1, 2, 0), 0.7, pred_colored, 0.3, 0)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Original Image")
        st.image(image_uint8.transpose(1, 2, 0), width='stretch')
    with col2:
        st.subheader("Detected Tumor")
        st.image(pred, clamp=True, channels="GRAY", width='stretch')
    with col3:
        st.subheader("Overlay")
        st.image(overlay, width='stretch')
