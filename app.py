# app.py
import streamlit as st
import pandas as pd
import numpy as np
import re, string, io
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Optional wordcloud (if installed)
try:
    from wordcloud import WordCloud
    HAS_WORDCLOUD = True
except Exception:
    HAS_WORDCLOUD = False

# NLTK stopwords handling (try import, else download)
try:
    import nltk
    from nltk.corpus import stopwords
    STOPWORDS = set(stopwords.words('indonesian'))
except Exception:
    import nltk
    nltk.download('stopwords')
    from nltk.corpus import stopwords
    STOPWORDS = set(stopwords.words('indonesian'))

# ---------------------------
# CSS / PREMIUM UI STYLING
# ---------------------------
st.set_page_config(page_title="Sentiment Premium — Lokal", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
/* Background gradient header */
.header {
  background: linear-gradient(90deg, #0f172a 0%, #0b84ff 50%, #06b6d4 100%);
  padding: 18px;
  border-radius: 12px;
  color: white;
  font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
  box-shadow: 0 6px 18px rgba(11, 83, 155, 0.18);
}
/* Card */
.card {
  background: white;
  border-radius: 12px;
  padding: 18px;
  box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
  margin-bottom: 12px;
}
/* Small text-muted */
.small-muted { color: #6b7280; font-size: 12px; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="header"><h2 style="margin:0">📊 Sentiment Premium — Deployment Lokal</h2><div class="small-muted">Analisis Sentimen • Topic Modeling • Clustering — Tanpa GitHub / Tanpa Hosting</div></div>', unsafe_allow_html=True)
st.write("")

# ---------------------------
# Sidebar: Upload + Options
# ---------------------------
with st.sidebar:
    st.header("📁 Dataset")
    uploaded = st.file_uploader("Upload CSV (kolom minimal: content, score)", type=['csv'])
    use_sample = st.checkbox("Gunakan contoh dataset (jika tidak ada file)", value=False)
    st.markdown("---")
    st.header("⚙️ Opsi")
    n_topics = st.slider("Jumlah topik (LDA)", 2, 10, 5)
    n_clusters = st.slider("Jumlah cluster (K-Means)", 2, 6, 3)
    max_features_tfidf = st.slider("Max fitur TF-IDF", 500, 5000, 2000, step=100)
    random_state = st.number_input("Random state", min_value=0, max_value=9999, value=42)
    st.markdown("---")
    st.write("📌 Catatan: Pastikan CSV memiliki kolom `content` (text) dan `score` (1-5).")

# ---------------------------
# Load dataset
# ---------------------------
@st.cache_data
def load_sample_df():
    # Create a small sample dataset similar to yours
    data = {
        "userName": ["A", "B", "C", "D", "E"],
        "score": [5,1,4,3,2],
        "at": [str(datetime.now())]*5,
        "content": [
            "Aplikasi sangat membantu, barang sampai cepat dan sesuai",
            "Saya kecewa, barang rusak dan pelayanan buruk",
            "Lumayan bagus, diskon banyak",
            "Biasa saja, pengiriman agak lambat",
            "Produk tidak sesuai gambar, minta refund"
        ]
    }
    return pd.DataFrame(data)

def load_df(uploaded_file, use_sample=False):
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            return df
        except Exception as e:
            st.error(f"Gagal membaca file CSV: {e}")
            st.stop()
    else:
        if use_sample:
            return load_sample_df()
        else:
            st.warning("Silakan upload CSV atau centang 'Gunakan contoh dataset' untuk mencoba.")
            st.stop()

df = load_df(uploaded, use_sample)

# Basic checks
if 'content' not in df.columns:
    st.error("Kolom 'content' tidak ditemukan di CSV. Pastikan ada kolom 'content'.")
    st.stop()

if 'score' not in df.columns:
    st.warning("Kolom 'score' tidak ditemukan. Sistem akan tetap melanjutkan, tapi label sentiment dari score tidak tersedia.")

# ---------------------------
# Preprocessing
# ---------------------------
@st.cache_data
def clean_text_series(series):
    def clean_text(t):
        if pd.isna(t): return ""
        text = str(t).lower()
        text = re.sub(r'http\S+',' ', text)
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        text = text.translate(str.maketrans('', '', string.punctuation))
        tokens = [w for w in text.split() if w not in STOPWORDS and len(w)>1]
        return " ".join(tokens)
    return series.apply(clean_text)

with st.spinner("Membersihkan teks..."):
    df['clean_content'] = clean_text_series(df['content'])

# If 'score' available, create sentiment label
if 'score' in df.columns:
    def label_sentiment(score):
        try:
            s = float(score)
        except:
            return "unknown"
        if s >= 3: return "Positive"
        if s <= 2: return "Negative"
        return "unknown"
    df['sentiment'] = df['score'].apply(label_sentiment)
else:
    df['sentiment'] = "unknown"

# ---------------------------
# Show dataset quick info
# ---------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns([1,1,1,1])
with c1:
    st.metric("Data Rows", value=df.shape[0])
with c2:
    st.metric("Unique Users", value=df['userName'].nunique() if 'userName' in df.columns else "—")
with c3:
    st.metric("Has score?", value=("Yes" if 'score' in df.columns else "No"))
with c4:
    st.metric("Wordcloud Capable", value=("Yes" if HAS_WORDCLOUD else "No"))
st.markdown('</div>', unsafe_allow_html=True)
st.write("")

# ---------------------------
# MAIN TABS
# ---------------------------
tab1, tab2, tab3, tab4 = st.tabs(["📈 Sentiment", "🧠 Topic Modeling", "🔮 Clustering", "📥 Export & Settings"])

# ---------------------------
# Sentiment Tab
# ---------------------------
with tab1:
    st.subheader("Sentiment Analysis (TF-IDF + Naive Bayes)")
    # Prepare TF-IDF
    tfidf = TfidfVectorizer(max_features=max_features_tfidf, ngram_range=(1,2))
    X_tfidf = tfidf.fit_transform(df['clean_content'])

    # Only train if sentiment labels available (not 'unknown')
    if df['sentiment'].nunique() > 1 and 'unknown' not in df['sentiment'].unique():
        X_train, X_test, y_train, y_test = train_test_split(
            X_tfidf, df['sentiment'], test_size=0.2, random_state=random_state, stratify=df['sentiment']
        )
        model = MultinomialNB()
        with st.spinner("Melatih model Naive Bayes..."):
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        st.metric("Accuracy (test)", f"{acc:.3f}")
        st.write("Classification report:")
        st.text(classification_report(y_test, y_pred))

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred, labels=["Positive","Negative"])
        fig, ax = plt.subplots(figsize=(5,4))
        sns.heatmap(cm, annot=True, fmt='d', cmap="Blues",
                    xticklabels=["Positive","Negative"],
                    yticklabels=["Positive","Negative"], ax=ax)
        ax.set_xlabel("Predicted"), ax.set_ylabel("Actual")
        st.pyplot(fig)

        # Manual test input
        st.markdown("**Uji Prediksi Manual**")
        txt = st.text_area("Masukkan teks ulasan untuk diuji:", value="Contoh: (Aplikasi cepat dan sangat membantu)")
if st.button("Prediksi Sentimen"):
    clean = clean_text_series(pd.Series([txt]))[0]
    vec = tfidf.transform([clean])
    pred = model.predict(vec)[0]

    if pred == "Positive":
        st.markdown(
            f"""
            <div style="padding:12px; background:#16a34a; color:white; border-radius:8px; font-size:18px;">
                ✔️ Prediksi Sentimen: <b>{pred}</b>
            </div>
            """,
            unsafe_allow_html=True
        )
    elif pred == "Negative":
        st.markdown(
            f"""
            <div style="padding:12px; background:#dc2626; color:white; border-radius:8px; font-size:18px;">
                ❌ Prediksi Sentimen: <b>{pred}</b>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"""
            <div style="padding:12px; background:#d1d5db; color:#111; border-radius:8px; font-size:18px;">
                ⚠️ Prediksi Sentimen: <b>{pred}</b>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Distribution of sentiment if available
    st.markdown("---")
    st.write("Distribusi Sentimen (dari kolom score jika ada):")
    fig2, ax2 = plt.subplots(figsize=(6,3))
    df['sentiment'].value_counts().plot(kind='bar', ax=ax2)
    ax2.set_ylabel("Jumlah")
    st.pyplot(fig2)

    # Wordclouds for Positive / Negative if available
    if HAS_WORDCLOUD and df['sentiment'].nunique() > 1:
        st.write("Wordcloud per kelas (opsional)")
        pos_text = " ".join(df[df['sentiment']=='Positive']['clean_content'].tolist())
        neg_text = " ".join(df[df['sentiment']=='Negative']['clean_content'].tolist())
        col1, col2 = st.columns(2)
        with col1:
            st.write("Positive wordcloud")
            wc = WordCloud(width=400, height=250).generate(pos_text if pos_text else " ")
            fig, ax = plt.subplots(figsize=(6,3))
            ax.imshow(wc, interpolation='bilinear'); ax.axis('off')
            st.pyplot(fig)
        with col2:
            st.write("Negative wordcloud")
            wc2 = WordCloud(width=400, height=250).generate(neg_text if neg_text else " ")
            fig, ax = plt.subplots(figsize=(6,3))
            ax.imshow(wc2, interpolation='bilinear'); ax.axis('off')
            st.pyplot(fig)
    elif not HAS_WORDCLOUD:
        st.info("Install package `wordcloud` untuk melihat wordcloud: pip install wordcloud")

# ---------------------------
# Topic Modeling Tab (LDA)
# ---------------------------
with tab2:
    st.subheader("Topic Modeling — LDA (Latent Dirichlet Allocation)")
    with st.spinner("Menyiapkan LDA..."):
        vectorizer_bow = CountVectorizer(max_df=0.95, min_df=2, max_features=3000)
        X_bow = vectorizer_bow.fit_transform(df['clean_content'].values.astype('U'))
        lda = LatentDirichletAllocation(n_components=n_topics, random_state=random_state)
        lda.fit(X_bow)

    def get_topic_words(model, vectorizer, n_top=10):
        words = vectorizer.get_feature_names_out()
        topics = []
        for idx, comp in enumerate(model.components_):
            terms = [words[i] for i in comp.argsort()[-n_top:]][::-1]
            topics.append((idx+1, terms))
        return topics

    topics = get_topic_words(lda, vectorizer_bow, n_top=10)
    for tnum, terms in topics:
        st.markdown(f"**Topik {tnum}**: `{' · '.join(terms)}`")

    # Show top topic distribution for documents (optionally)
    doc_topic = lda.transform(X_bow)
    top_topic_per_doc = doc_topic.argmax(axis=1)
    df['lda_topic'] = top_topic_per_doc
    st.markdown("Distribusi topik (per dokumen):")
    fig3, ax3 = plt.subplots(figsize=(6,3))
    pd.Series(top_topic_per_doc).value_counts().sort_index().plot(kind='bar', ax=ax3)
    ax3.set_xlabel("Topik")
    ax3.set_ylabel("Jumlah dokumen")
    st.pyplot(fig3)

# ---------------------------
# Clustering Tab
# ---------------------------
with tab3:
    st.subheader("Clustering (K-Means) berdasarkan TF-IDF")
    with st.spinner("Menjalankan K-Means..."):
        tfidf_cluster = TfidfVectorizer(max_features=2000, ngram_range=(1,2))
        Xc = tfidf_cluster.fit_transform(df['clean_content'])
        kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        clusters = kmeans.fit_predict(Xc)
        df['cluster'] = clusters

    st.write("Contoh data (kolom: content | cluster):")
    st.dataframe(df[['content','cluster']].head(200))

    st.write("Kata-kata dominan per cluster:")
    terms = tfidf_cluster.get_feature_names_out()
    order_centroids = kmeans.cluster_centers_.argsort()[:, ::-1]
    for i in range(n_clusters):
        top_terms = [terms[ind] for ind in order_centroids[i, :10]]
        st.write(f"Cluster {i}: {', '.join(top_terms)}")

    st.markdown("Distribusi cluster:")
    fig4, ax4 = plt.subplots(figsize=(6,3))
    df['cluster'].value_counts().sort_index().plot(kind='bar', ax=ax4)
    st.pyplot(fig4)

# ---------------------------
# Export & Settings Tab
# ---------------------------
with tab4:
    st.subheader("Export Hasil & Pengaturan")
    st.write("Kamu dapat mengekspor dataframe berisi hasil analisis (sentiment, cluster, topik).")
    if st.button("Download hasil CSV"):
        to_download = df.copy()
        buf = io.StringIO()
        to_download.to_csv(buf, index=False)
        st.download_button("Klik untuk unduh CSV", buf.getvalue(), file_name="hasil_analisis.csv", mime="text/csv")

    st.markdown("---")
    st.write("Instruksi singkat:")
    st.markdown("""
    1. Pastikan Python 3.8+ terpasang.  
    2. Di terminal: `pip install -r requirements.txt` atau minimal:  
       `pip install streamlit scikit-learn pandas matplotlib seaborn nltk`  
       Jika ingin wordcloud: `pip install wordcloud`.  
    3. Jalankan: `streamlit run app.py`  
    """)

st.caption("Dibuat oleh: Sentiment Premium · Local Deployment — Jika butuh custom UI/fitur tambahan, bilang saja :)")
