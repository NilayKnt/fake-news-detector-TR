"""Arayüz. Çalıştır: streamlit run app.py"""
import pandas as pd
import streamlit as st

from data import clean, load_all, load_binary
from model import build, evaluate
from search import Search

st.set_page_config(
    page_title="Yalan Haber Kontrolü",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 1.6rem; padding-bottom: 2.5rem; }
    .hero-box {
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        border: 1px solid rgba(128, 128, 128, 0.22);
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.08), rgba(15, 23, 42, 0.03));
        margin-bottom: 1rem;
    }
    .hero-title { font-size: 1.65rem; font-weight: 700; margin: 0 0 0.25rem 0; }
    .hero-sub { opacity: 0.82; font-size: 0.95rem; margin: 0; }
    .verdict-card {
        padding: 1.1rem 1.25rem;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.22);
        background: rgba(128, 128, 128, 0.04);
    }
    .badge {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .badge-false { background: rgba(220, 38, 38, 0.14); color: #dc2626; border: 1px solid rgba(220, 38, 38, 0.35); }
    .badge-true  { background: rgba(22, 163, 74, 0.14); color: #16a34a; border: 1px solid rgba(22, 163, 74, 0.35); }
    .badge-mid   { background: rgba(217, 119, 6, 0.14); color: #d97706; border: 1px solid rgba(217, 119, 6, 0.35); }
    .match-meta { font-size: 0.88rem; opacity: 0.85; margin: 0.35rem 0 0.75rem 0; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Model ve arama indeksi hazırlanıyor...")
def prepare():
    df = load_all()
    data = load_binary(df)
    scores = evaluate(data)
    model = build().fit(data["text"], data["target"])  # demo: tüm veri
    return model, Search(df), scores, len(df)


def get_api_key():
    try:
        key = st.secrets["GROQ_API_KEY"]
        return key if key else None
    except Exception:
        return None


def verdict_meta(prob: float, threshold: float):
    margin = abs(prob - threshold)
    if margin < 0.08:
        return "Belirsiz / Sınırda", "badge-mid", "Eşiğe çok yakın; kaynakları mutlaka manuel incele."
    if prob >= threshold:
        return "Yanlışa yakın", "badge-false", "Yazım örüntüsü yanlış/asılsız iddialarla daha çok örtüşüyor."
    return "Doğruya yakın", "badge-true", "Yazım örüntüsü doğrulanmış iddialarla daha çok örtüşüyor."


def render_confusion_matrix(matrix):
    names = ["doğru", "yanlış"]
    cm_df = pd.DataFrame(matrix, index=names, columns=names)
    cm_df.index.name = "Gerçek"
    cm_df.columns.name = "Tahmin"
    try:
        styled = cm_df.style.background_gradient(cmap="Blues", axis=None).format("{:d}")
        st.dataframe(styled, use_container_width=True)
    except Exception:
        st.dataframe(cm_df, use_container_width=True)


model, search, scores, total_rows = prepare()
api_key = get_api_key()
threshold = float(scores["threshold"])

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Kontrol Paneli")
    st.caption(f"İndekslenen kayıt: **{total_rows:,}**")
    st.caption(f"Karar eşiği: **{threshold:.2f}**")
    st.caption(f"LLM Açıklama (Groq): **{'Aktif' if api_key else 'Kapalı'}**")

    st.divider()
    min_sim = st.slider("Minimum benzerlik filtresi", 0.0, 0.9, 0.0, 0.05)
    max_results = st.slider("Gösterilecek kayıt sayısı", 3, 15, 6)
    use_llm = st.toggle("LLM açıklaması üret", value=bool(api_key), disabled=not bool(api_key))

    st.divider()
    st.markdown("**Hızlı örnekler**")
    samples = [
        "Merkez bankası faiz kararını sabit tuttu iddiası",
        "İstanbul metrosunda tüm hatlar gece boyu ücretsiz oldu",
    ]
    for i, sample in enumerate(samples):
        if st.button(sample, key=f"sample_{i}", use_container_width=True):
            st.session_state["claim_input"] = sample

# Hero header
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">🔎 Yalan Haber Kontrolü</div>
        <p class="hero-sub">İddiaları mevcut doğrulama arşiviyle eşleştirir, metin örüntüsü olasılığı üretir ve eşleşen kaynaklara göre özet sunar.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top KPI bar
k1, k2, k3, k4 = st.columns(4)
k1.metric("Zaman Testi Macro-F1", f"{scores['f1']:.2f}")
k2.metric("Sabit 'Yanlış' Baseline", f"{scores['baseline']:.2f}")
k3.metric("5 Katlı CV", f"{scores['cv']:.2f}")
k4.metric("Aktif Eşik", f"{threshold:.2f}")

tab_check, tab_scores = st.tabs(["🧪 İddia Kontrolü", "📊 Model Başarısı"])

with tab_check:
    if "claim_input" not in st.session_state:
        st.session_state["claim_input"] = ""

    with st.form("check_form"):
        claim = st.text_area(
            "Kontrol edilecek iddia",
            key="claim_input",
            height=110,
            placeholder="Örn. Sosyal medyada paylaşılan başlık veya iddia metnini buraya yapıştır...",
        )
        col_btn, col_hint = st.columns([1, 4])
        with col_btn:
            submitted = st.form_submit_button("İddiayı Kontrol Et", type="primary", use_container_width=True)
        with col_hint:
            st.caption("İpucu: En güvenilir sonuç için iddiayı bağlamı ve varsa tarih/kurum adıyla birlikte gir.")

    if submitted:
        cleaned = clean(claim)
        if not cleaned:
            st.warning("Lütfen kontrol edilecek bir iddia metni gir.")
        else:
            with st.spinner("Benzer doğrulamalar taranıyor ve model skoru hesaplanıyor..."):
                raw_matches = search.find(claim)
                if raw_matches is not None and not raw_matches.empty and "similarity" in raw_matches.columns:
                    matches = raw_matches[raw_matches["similarity"] >= min_sim].sort_values(
                        "similarity", ascending=False
                    ).head(max_results)
                else:
                    matches = raw_matches

                prob = float(model.predict_proba([cleaned])[0, 1])

            verdict_label, badge_cls, verdict_desc = verdict_meta(prob, threshold)

            left_col, right_col = st.columns([1.05, 1.25], gap="large")

            with left_col:
                st.markdown("#### Model Tahmini")
                st.markdown(
                    f"""
                    <div class="verdict-card">
                        <span class="badge {badge_cls}">{verdict_label}</span>
                        <div style="font-size: 1.5rem; font-weight: 700;">{prob:.0%} yanlış olasılığı</div>
                        <div style="opacity: 0.82; margin-top: 0.35rem;">{verdict_desc}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.progress(min(max(prob, 0.0), 1.0), text=f"Skor: {prob:.2f}  |  Eşik: {threshold:.2f}")
                st.caption("Bu model yalnızca yazım örüntülerine bakar; tek başına olgusal doğruluk kanıtı değildir.")

            with right_col:
                st.markdown("#### LLM Değerlendirmesi")
                if not api_key:
                    st.info("Açıklama üretmek için `st.secrets[\"GROQ_API_KEY\"]` tanımlayın.")
                elif not use_llm:
                    st.info("Kenar çubuğundan **LLM açıklaması üret** seçeneğini açabilirsiniz.")
                elif matches is None or matches.empty:
                    st.info("Filtrelenen benzer kayıt bulunamadığı için bağlama dayalı açıklama üretilmedi.")
                else:
                    try:
                        from llm import explain

                        with st.spinner("Kaynaklara dayalı açıklama hazırlanıyor..."):
                            answer = explain(claim, matches, api_key)
                        with st.container(border=True):
                            st.write(answer)
                    except Exception:
                        st.warning("Açıklama şu an alınamadı; aşağıdaki kaynak kartlarını inceleyebilirsiniz.")

            st.divider()
            st.markdown(f"#### Benzer Doğrulamalar ({0 if matches is None else len(matches)})")

            if matches is None or matches.empty:
                st.info("Seçilen benzerlik eşiğinde kayıt bulunamadı. Sol menüden eşiği düşürmeyi deneyin.")
            else:
                cols = st.columns(2)
                for idx, row in enumerate(matches.itertuples()):
                    sim_val = float(getattr(row, "similarity", 0.0))
                    label_val = getattr(row, "label", "Bilinmiyor")
                    claim_val = getattr(row, "claim", "")
                    url_val = getattr(row, "url", None)

                    with cols[idx % 2]:
                        with st.container(border=True):
                            st.markdown(f"**{claim_val}**")
                            st.markdown(
                                f'<div class="match-meta">Karar: <b>{label_val}</b> · Benzerlik: <b>{sim_val:.0%}</b></div>',
                                unsafe_allow_html=True,
                            )
                            st.progress(min(max(sim_val, 0.0), 1.0))
                            if url_val:
                                st.link_button("Kaynağı aç", url_val, use_container_width=True)

with tab_scores:
    st.markdown("#### Değerlendirme Özeti")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Zaman Testi Macro-F1", f"{scores['f1']:.2f}", delta=f"{scores['f1'] - scores['baseline']:+.2f} vs baseline")
    s2.metric("Hep 'Yanlış' Baseline", f"{scores['baseline']:.2f}")
    s3.metric("5 Katlı CV", f"{scores['cv']:.2f}")
    s4.metric("Seçilen Eşik", f"{threshold:.2f}")

    st.divider()
    m_col, r_col = st.columns([1, 1.2], gap="large")

    with m_col:
        st.markdown("#### Karışıklık Matrisi")
        st.caption("Satır: Gerçek sınıf · Sütun: Model tahmini")
        render_confusion_matrix(scores["matrix"])

    with r_col:
        st.markdown("#### Sınıflandırma Raporu")
        with st.expander("Detaylı metrikleri göster", expanded=True):
            st.code(scores["report"], language="text")