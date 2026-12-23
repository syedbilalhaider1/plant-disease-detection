import json, time
import streamlit as st, torch, timm
from PIL import Image, UnidentifiedImageError
from torchvision import transforms as T

classes = json.load(open("classes.json"))

@st.cache_resource
def load_model():
    m = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=len(classes))
    m.load_state_dict(torch.load("vit_small.pt", map_location="cpu"))
    return m.eval()

tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

def pretty(c):
    crop, _, dis = c.partition("___")
    return f"{crop.replace('_', ' ').strip()} - {dis.replace('_', ' ').strip()}"

st.title("Plant Disease Detector (research prototype)")
st.caption("ViT-small fine-tuned on PlantVillage lab images. Research/decision-support prototype, "
           "not a substitute for an agronomist.")
f = st.file_uploader("Upload a leaf photo (JPG/PNG, max 5 MB)", type=["jpg", "jpeg", "png"])
if f:
    if f.size > 5_000_000:
        st.error("File too large (max 5 MB)."); st.stop()
    try:
        img = Image.open(f).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("This file is not a valid image."); st.stop()
    if min(img.size) < 64:
        st.error("Image too small (minimum 64x64 pixels)."); st.stop()
    st.image(img, width=300)
    t0 = time.time()
    with torch.no_grad():
        p = torch.softmax(load_model()(tf(img).unsqueeze(0)), 1)[0]
    ms = (time.time() - t0) * 1000
    top = p.topk(3)
    if top.values[0] < 0.6:
        st.warning("Low confidence: this may not be a supported plant or disease.")
    for v, i in zip(top.values, top.indices):
        st.write(f"**{pretty(classes[int(i)])}**: {float(v):.1%}")
    st.caption(f"Inference time: {ms:.0f} ms (CPU)")
    st.info("Limitations: trained on lab-style PlantVillage images; accuracy on real field photos "
            "may be lower. Only the 38 PlantVillage classes are supported.")