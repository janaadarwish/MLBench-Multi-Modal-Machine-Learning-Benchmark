from pathlib import Path
import json, joblib, numpy as np, pandas as pd, streamlit as st
import plotly.express as px
from PIL import Image
from skimage.feature import hog

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "part_b_images" / "models" / "part_b"
FILES = {"preprocessor":"preprocessor.joblib","knn":"knn_classifier.joblib","logreg":"logistic_regression.joblib","kmeans":"kmeans_clustering.joblib","classes":"class_names.json","results":"tuning_results.json"}

@st.cache_resource
def load_models():
    missing = [n for n,f in FILES.items() if not (MODEL_DIR/f).is_file()]
    if missing: raise FileNotFoundError(f"Missing files: {missing}\nExpected folder: {MODEL_DIR}")
    models = {n:joblib.load(MODEL_DIR/f) for n,f in FILES.items() if n not in ["classes","results"]}
    models["classes"] = json.load(open(MODEL_DIR/FILES["classes"],encoding="utf-8"))
    models["results"] = json.load(open(MODEL_DIR/FILES["results"],encoding="utf-8"))
    return models

def extract_features(image, preprocessor):
    arr = np.asarray(image.convert("RGB").resize(tuple(preprocessor["img_size"])),dtype=np.float32)/255.0
    hog_features = hog(arr.mean(axis=2),orientations=9,pixels_per_cell=(16,16),cells_per_block=(2,2),block_norm="L2-Hys")
    hist = np.concatenate([np.histogram(arr[:,:,c],bins=16,range=(0,1))[0] for c in range(3)]).astype(np.float32)
    features = np.concatenate([hog_features,hist/(hist.sum()+1e-8)]).reshape(1,-1)
    return preprocessor["pca"].transform(preprocessor["scaler"].transform(features))

def predict_image(image, models):
    X = extract_features(image,models["preprocessor"])
    output = {}
    for name in ["knn","logreg"]:
        model = models[name]
        pred = model.predict(X)[0]
        probs = model.predict_proba(X)[0] if hasattr(model,"predict_proba") else None
        output[name] = {"label":models["classes"][int(pred)],"confidence":float(max(probs)) if probs is not None else None,
                        "probabilities":{models["classes"][int(c)]:float(p) for c,p in zip(model.classes_,probs)} if probs is not None else None}
    return output

def show_predictions(result):
    st.subheader("Prediction Results")
    c1,c2 = st.columns(2)
    for col,name,title in [(c1,"logreg","Logistic Regression"),(c2,"knn","KNN")]:
        with col:
            st.markdown(f"**{title}**")
            st.metric("Predicted Class",result[name]["label"])
            if result[name]["confidence"] is not None: st.metric("Confidence",f'{result[name]["confidence"]:.2%}')
    for name,title in [("logreg","Logistic Regression"),("knn","KNN")]:
        probs = result[name]["probabilities"]
        if probs:
            st.subheader(f"{title} Class Probabilities")
            st.plotly_chart(px.bar(pd.DataFrame({"Class":list(probs),"Probability":list(probs.values())}),x="Class",y="Probability",range_y=[0,1]),use_container_width=True)

def show_model_performance(results):
    st.subheader("Model Performance")
    scores = results.get("held_out_test_accuracy",{})
    c1,c2 = st.columns(2)
    knn = scores.get("KNN",scores.get("knn"))
    logreg = scores.get("Logistic Regression",scores.get("logistic_regression"))
    c1.metric("KNN Accuracy",f"{knn:.2%}" if isinstance(knn,(int,float)) else "N/A")
    c2.metric("Logistic Regression Accuracy",f"{logreg:.2%}" if isinstance(logreg,(int,float)) else "N/A")

def show_clustering(files, models):
    images = [Image.open(f).convert("RGB") for f in files]
    X = np.vstack([extract_features(img,models["preprocessor"])[0] for img in images])
    labels = models["kmeans"].predict(X)
    st.subheader("KMeans Clustering Results")
    for cluster in sorted(set(labels)):
        st.markdown(f"**Cluster {cluster}**")
        cols = st.columns(3)
        for i in np.where(labels == cluster)[0]:
            with cols[i%3]: st.image(images[i],caption=files[i].name,use_container_width=True)
    counts = pd.Series(labels).value_counts().sort_index()
    df = pd.DataFrame({"Cluster":counts.index.astype(str),"Images":counts.values})
    st.plotly_chart(px.bar(df,x="Cluster",y="Images",title="Images per Cluster",text="Images"),use_container_width=True)

def render():
    st.title("Image Analysis")
    try: models = load_models()
    except Exception as e:
        st.error(f"Could not load image models: {e}")
        return
    tab1,tab2 = st.tabs(["Image Classification","Image Clustering"])
    with tab1:
        uploaded = st.file_uploader("Upload an image",type=["jpg","jpeg","png","bmp"],key="classify")
        if uploaded:
            image = Image.open(uploaded).convert("RGB")
            st.image(image,width=300)
            if st.button("Classify Image"): show_predictions(predict_image(image,models))
        st.divider()
        show_model_performance(models["results"])
    with tab2:
        files = st.file_uploader("Upload multiple images",type=["jpg","jpeg","png","bmp"],accept_multiple_files=True)
        if files and st.button("Run KMeans"): 
            try: show_clustering(files,models)
            except Exception as e: st.error(f"Clustering failed: {e}")

if __name__ == "__main__": render()
