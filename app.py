"""Simple Streamlit demo for a trained SMART_RETAIL_AI checkpoint."""
from pathlib import Path
import tempfile

import streamlit as st
from ultralytics import YOLO


st.set_page_config(page_title="SMART RETAIL AI", layout="wide")
st.title("SMART RETAIL AI - Nhận diện sản phẩm")
weights = st.sidebar.text_input("Đường dẫn best.pt", "runs/smart_retail/E1_yolo11s/weights/best.pt")
confidence = st.sidebar.slider("Confidence", 0.0, 1.0, 0.25, 0.05)
uploaded = st.file_uploader("Chọn ảnh sản phẩm", type=["jpg", "jpeg", "png"])
camera = st.camera_input("Hoặc chụp ảnh bằng webcam")
input_image = uploaded or camera

if input_image:
    if not Path(weights).is_file():
        st.error("Không tìm thấy best.pt. Hãy nhập đúng đường dẫn checkpoint.")
    else:
        suffix = Path(getattr(input_image, "name", "camera.jpg")).suffix or ".jpg"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(input_image.getvalue())
            image_path = tmp.name
        result = YOLO(weights).predict(image_path, conf=confidence, verbose=False)[0]
        st.image(result.plot()[:, :, ::-1], caption="BBox, nhãn và confidence")
        st.write(f"Số sản phẩm phát hiện: {len(result.boxes)}")
