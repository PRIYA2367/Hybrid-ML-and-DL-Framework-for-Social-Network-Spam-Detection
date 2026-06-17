import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Social Network Spam Detection",
    page_icon="🛡️",
    layout="wide"
)

# ===============================
# CUSTOM CSS
# ===============================
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    color: white;
}
.card {
    background: rgba(255,255,255,0.08);
    padding: 25px;
    border-radius: 18px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.3);
    margin-bottom: 20px;
}
.title {
    font-size: 36px;
    font-weight: bold;
    text-align: center;
    color: #00e5ff;
}
.subtitle {
    text-align: center;
    color: #b0bec5;
    font-size: 16px;
}
.result-real {
    background: linear-gradient(90deg, #00c853, #64dd17);
    padding: 20px;
    border-radius: 15px;
    font-size: 24px;
    text-align: center;
    font-weight: bold;
}
.result-fake {
    background: linear-gradient(90deg, #d50000, #ff1744);
    padding: 20px;
    border-radius: 15px;
    font-size: 24px;
    text-align: center;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ===============================
# LOAD MODEL
# ===============================
@st.cache_resource
def load_resources():
    model = load_model("hybrid_cnn_bilstm_spam_model.h5")
    scaler = joblib.load("scaler.pkl")
    le = joblib.load("platform_encoder.pkl")
    return model, scaler, le

model, scaler, le = load_resources()

# ===============================
# HEADER
# ===============================
st.markdown("<div class='title'>🛡️ Social Network Spam Detection</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Hybrid CNN–BiLSTM Deep Learning Dashboard</div><br>", unsafe_allow_html=True)

# ===============================
# INPUT SECTION
# ===============================
st.markdown("<div class='card'>", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    platform = st.selectbox("Platform", ["Twitter", "Instagram", "Facebook"])
    has_profile_pic = st.selectbox("Has Profile Picture", [0, 1])
    bio_length = st.slider("Bio Length", 0, 260, 120)
    username_randomness = st.selectbox("Username Randomness", [0, 1])
    verified = st.selectbox("Verified", [0, 1])

with col2:
    followers = st.number_input("Followers", 0, 50000, 500)
    following = st.number_input("Following", 0, 50000, 1000)
    account_age_days = st.number_input("Account Age (Days)", 1, 6000, 365)
    posts = st.number_input("Total Posts", 0, 10000, 200)

with col3:
    caption_similarity_score = st.slider("Caption Similarity", 0.0, 1.0, 0.5)
    content_similarity_score = st.slider("Content Similarity", 0.0, 1.0, 0.5)
    follow_unfollow_rate = st.slider("Follow/Unfollow Rate", 0, 500, 100)
    spam_comments_rate = st.slider("Spam Comments Rate", 0, 300, 50)
    generic_comment_rate = st.slider("Generic Comment Rate", 0, 300, 50)
    suspicious_links_in_bio = st.selectbox("Suspicious Links in Bio", [0, 1])

st.markdown("</div>", unsafe_allow_html=True)

# ===============================
# DERIVED FEATURES
# ===============================
follower_following_ratio = followers / (following + 1)
posts_per_day = posts / (account_age_days + 1)

# ===============================
# PREDICTION
# ===============================
if st.button("🔍 Predict Account Status"):
    input_data = {
        "platform": platform,
        "has_profile_pic": has_profile_pic,
        "bio_length": bio_length,
        "username_randomness": username_randomness,
        "followers": followers,
        "following": following,
        "account_age_days": account_age_days,
        "posts": posts,
        "caption_similarity_score": caption_similarity_score,
        "content_similarity_score": content_similarity_score,
        "follow_unfollow_rate": follow_unfollow_rate,
        "spam_comments_rate": spam_comments_rate,
        "generic_comment_rate": generic_comment_rate,
        "suspicious_links_in_bio": suspicious_links_in_bio,
        "verified": verified,
        "follower_following_ratio": follower_following_ratio,
        "posts_per_day": posts_per_day
    }

    input_df = pd.DataFrame([input_data])
    input_df["platform"] = le.transform(input_df["platform"])
    input_scaled = scaler.transform(input_df)
    input_dl = input_scaled.reshape(1, input_scaled.shape[1], 1)

    prob = model.predict(input_dl)[0][0]

    st.markdown("<br>", unsafe_allow_html=True)

    if prob > 0.5:
        st.markdown(
            f"<div class='result-fake'>🚨 FAKE ACCOUNT<br>Confidence: {prob*100:.2f}%</div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"<div class='result-real'>✅ REAL ACCOUNT<br>Confidence: {(1-prob)*100:.2f}%</div>",
            unsafe_allow_html=True
        )

# ===============================
# FOOTER
# ===============================
st.markdown("<br><center>© 2026 | Hybrid Deep Learning Spam Detection Dashboard</center>", unsafe_allow_html=True)
