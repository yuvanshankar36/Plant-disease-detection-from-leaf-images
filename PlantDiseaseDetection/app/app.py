"""Green-themed Streamlit website for plant disease prediction."""
from __future__ import annotations
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import pandas as pd
import streamlit as st
from database.database import get_disease_information, get_history, initialize_database, save_prediction
from prediction.predict import predict_uploaded_file
from utils.helper import display_name

st.set_page_config(page_title="LeafGuard | Plant Health", page_icon="🌿", layout="wide")
initialize_database()
st.markdown('''<style>
.stApp{background:linear-gradient(135deg,#f6fcf7,#e2f3e6);color:#17362a}.stSidebar{background:#104a36}h1,h2,h3{color:#104a36}.hero{padding:2.5rem;border-radius:24px;background:linear-gradient(115deg,#0b3e2b,#237a57);color:white;margin-bottom:2rem}.hero h1{color:white}.card{background:#ffffffd9;border:1px solid #d5e9d8;border-radius:16px;padding:1.3rem;min-height:130px}.stButton>button{background:#237a57;color:white;border:0;border-radius:10px;font-weight:700}.stButton>button:hover{background:#104a36;color:white}[data-testid="stMetric"]{background:#fff;border-left:5px solid #b9e769;border-radius:10px;padding:1rem}</style>''',unsafe_allow_html=True)

def home():
    st.markdown('''<div class="hero"><div>SMART CROP CARE</div><h1>Healthy leaves, stronger harvests.</h1><p>LeafGuard uses image recognition to identify plant-leaf conditions and provide practical next steps.</p></div>''',unsafe_allow_html=True)
    st.markdown("### How it works")
    for col,(title,text) in zip(st.columns(3),[("01 · Upload","Add a clear JPG or PNG photo of one leaf."),("02 · Analyze","Our MobileNetV2 model checks known leaf patterns."),("03 · Take action","Review likely condition and crop-care guidance.")]):
        col.markdown(f'<div class="card"><h3>{title}</h3><p>{text}</p></div>',unsafe_allow_html=True)
    st.info("Use **Analyze Leaf** to start. Results are educational guidance—confirm treatments with a local agricultural professional.")

def analyze():
    st.title("Analyze a leaf")
    st.caption("Use a sharp image of one leaf in bright, natural light.")
    left,right=st.columns([1.5,1])
    with left:
        upload=st.file_uploader("Choose a plant-leaf image",type=["jpg","jpeg","png"])
        if upload:
            data=upload.getvalue(); st.image(data,caption=upload.name,use_container_width=True)
            if st.button("Analyze leaf",type="primary",use_container_width=True):
                try:
                    with st.spinner("Checking leaf patterns..."):
                        result=predict_uploaded_file(upload.name,data); label=str(result["label"])
                        advice=get_disease_information(label); save_prediction(upload.name,label,float(result["confidence"]))
                    st.session_state.result=(result,advice)
                except Exception as error: st.error(str(error))
    with right: st.markdown('<div class="card"><h3>Photo checklist</h3><p>• One leaf in focus<br>• Bright natural light<br>• Symptoms visible<br>• JPG or PNG file</p></div>',unsafe_allow_html=True)
    if "result" in st.session_state:
        result,advice=st.session_state.result; label=str(result["label"]); confidence=float(result["confidence"])
        st.subheader("Your result"); a,b=st.columns(2); a.metric("Detected condition",display_name(label)); b.metric("Confidence",f"{confidence:.1%}")
        for col,(title,text) in zip(st.columns(3),[("Symptoms",advice["symptoms"]),("Care suggestion",advice["treatment"]),("Prevention",advice["prevention"])]):
            col.markdown(f'<div class="card"><h3>{title}</h3><p>{text}</p></div>',unsafe_allow_html=True)
        top=pd.DataFrame(result["top_predictions"]); top["label"]=top["label"].map(display_name); top["confidence"]=top["confidence"].map(lambda x:f"{x:.1%}")
        st.subheader("Other likely matches")
        st.dataframe(top.rename(columns={"label":"Condition","confidence":"Confidence"}),hide_index=True,use_container_width=True)

def history():
    st.title("Analysis history"); rows=get_history()
    if not rows: st.info("No saved analyses yet."); return
    table=pd.DataFrame(rows); table["disease"]=table["disease"].map(display_name); table["confidence"]=table["confidence"].map(lambda x:f"{x:.1%}")
    table=table.rename(columns={"image_name":"Image","disease":"Condition","confidence":"Confidence","prediction_date":"Date"})
    st.dataframe(table[["Image","Condition","Confidence","Date"]],hide_index=True,use_container_width=True)
    st.download_button("Download CSV",table.to_csv(index=False).encode(),"leafguard_history.csv")

def about():
    st.title("About LeafGuard")
    st.markdown('<div class="card"><h3>Plant health assistant</h3><p>LeafGuard uses MobileNetV2 transfer learning to classify leaf images and show general treatment and prevention guidance.</p></div>',unsafe_allow_html=True)
    st.subheader("Dataset format")
    st.code("dataset/\n├── train/\n│   ├── Tomato___Early_blight/\n│   └── Tomato___healthy/\n├── valid/  # optional validation\n└── test/   # optional final evaluation")
    st.caption("See dataset/README.md for the complete structure and rules.")

with st.sidebar:
    st.title("🌿 LeafGuard"); st.caption("Plant health assistant")
    page=st.radio("Navigation",["Home","Analyze Leaf","History","About"],label_visibility="collapsed")
{"Home":home,"Analyze Leaf":analyze,"History":history,"About":about}[page]()
