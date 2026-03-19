import streamlit as st
import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="Iris Classifier", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=Space+Mono:wght@400;700&display=swap');

.stApp { background: #0f0f13 !important; }

section.main > div { max-width: 700px; padding: 0 1.5rem 6rem; margin: 0 auto; }

#MainMenu, footer, header,
[data-testid="stToolbar"],
[data-testid="stDecoration"] { display: none !important; }

/* ── Global font ── */
html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #f0eee8 !important;
}

/* ── Slider label ── */
[data-testid="stSlider"] label p {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.65rem !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    color: #888 !important;
    font-weight: 400 !important;
}

/* ── Slider track ── */
[data-testid="stSlider"] [data-baseweb="slider"] > div {
    background: #2a2a35 !important;
    height: 3px !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] > div > div:first-child {
    background: #a78bfa !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
    background: #ffffff !important;
    border: 3px solid #a78bfa !important;
    width: 18px !important;
    height: 18px !important;
    box-shadow: 0 0 0 4px #a78bfa22 !important;
}
[data-testid="stThumbValue"] {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.75rem !important;
    color: #f0eee8 !important;
    background: transparent !important;
    font-weight: 700 !important;
}
[data-testid="stTickBarMin"],
[data-testid="stTickBarMax"] {
    color: #444 !important;
    font-size: 0.55rem !important;
}

/* ── Columns ── */
[data-testid="column"] { padding: 0 0.5rem !important; }
[data-testid="column"]:first-child { padding-left: 0 !important; }
[data-testid="column"]:last-child  { padding-right: 0 !important; }

/* ── Caption ── */
[data-testid="stCaptionContainer"] p {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.58rem !important;
    color: #444 !important;
    letter-spacing: 0.1em !important;
    text-align: center !important;
}
</style>
""", unsafe_allow_html=True)

# ── Model ─────────────────────────────────────────────────────────────────────
iris   = load_iris()
scaler = StandardScaler()
model  = LogisticRegression(max_iter=200)
model.fit(scaler.fit_transform(iris.data), iris.target)
names  = iris.target_names

# Setosa → warm amber/gold
# Versicolor → electric teal
# Virginica → soft violet
SPECIES = {
    "setosa": {
        "color":    "#fbbf24",
        "bg":       "#1a1508",
        "border":   "#3d2e0a",
        "pill_bg":  "#3d2e0a",
        "pill_fg":  "#fde68a",
        "bar":      "#fbbf24",
        "glow":     "#fbbf2430",
        "desc":     "Small petals · Arctic origin",
        "num":      "01",
    },
    "versicolor": {
        "color":    "#34d399",
        "bg":       "#081510",
        "border":   "#0a3322",
        "pill_bg":  "#0a3322",
        "pill_fg":  "#6ee7b7",
        "bar":      "#34d399",
        "glow":     "#34d39930",
        "desc":     "Medium blooms · North America",
        "num":      "02",
    },
    "virginica": {
        "color":    "#a78bfa",
        "bg":       "#0e0a1a",
        "border":   "#281a4a",
        "pill_bg":  "#281a4a",
        "pill_fg":  "#c4b5fd",
        "bar":      "#a78bfa",
        "glow":     "#a78bfa30",
        "desc":     "Large petals · Eastern USA",
        "num":      "03",
    },
}

# ── HEADER ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding: 3.5rem 0 2.5rem;">

  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:2rem;">
    <div style="display:flex; align-items:center; gap:10px;">
      <div style="width:8px; height:8px; border-radius:50%; background:#34d399;
                  box-shadow:0 0 8px #34d39988;"></div>
      <span style="font-family:'Space Mono',monospace; font-size:0.62rem;
                   letter-spacing:0.15em; color:#34d399; text-transform:uppercase;">
        System Online
      </span>
    </div>
    <span style="font-family:'Space Mono',monospace; font-size:0.62rem;
                 letter-spacing:0.1em; color:#444;">
      v2.4.1
    </span>
  </div>

  <div style="font-family:'Space Grotesk',sans-serif; font-size:4.5rem; font-weight:700;
              color:#ffffff; line-height:0.9; letter-spacing:-0.03em; margin-bottom:0.6rem;">
    IRIS
  </div>
  <div style="font-family:'Space Grotesk',sans-serif; font-size:4.5rem; font-weight:700;
              color:#2a2a35; line-height:0.9; letter-spacing:-0.03em; margin-bottom:1.5rem;">
    CLASSIFIER
  </div>

  <p style="font-family:'Space Grotesk',sans-serif; font-size:1rem; color:#888;
            font-weight:400; line-height:1.6; max-width:460px;">
    Adjust the flower measurements below to identify the iris species using
    logistic regression trained on Fisher's 1936 dataset.
  </p>

</div>
""", unsafe_allow_html=True)

# ── DIVIDER ───────────────────────────────────────────────────────────────────
st.markdown("""
<div style="height:1px; background:#1e1e28; margin-bottom:2rem;"></div>
""", unsafe_allow_html=True)

# ── SLIDERS ───────────────────────────────────────────────────────────────────
st.markdown("""
<p style="font-family:'Space Mono',monospace; font-size:0.65rem; letter-spacing:0.15em;
          color:#666; text-transform:uppercase; margin-bottom:1.2rem;">
  — Measurements (cm)
</p>
""", unsafe_allow_html=True)

c1, c2 = st.columns(2)
with c1:
    sepal_length = st.slider("Sepal  Length", 4.0, 8.0, 5.8, 0.1)
    petal_length = st.slider("Petal  Length", 1.0, 7.0, 3.8, 0.1)
with c2:
    sepal_width  = st.slider("Sepal  Width",  2.0, 4.5, 3.0, 0.1)
    petal_width  = st.slider("Petal  Width",  0.1, 2.5, 1.2, 0.1)

# ── PREDICT ───────────────────────────────────────────────────────────────────
inp     = scaler.transform([[sepal_length, sepal_width, petal_length, petal_width]])
pred    = model.predict(inp)[0]
probs   = model.predict_proba(inp)[0]
species = names[pred]
cfg     = SPECIES[species]
conf    = probs[pred] * 100

# ── RESULT CARD ───────────────────────────────────────────────────────────────
st.markdown(f"""
<div style="height:1px; background:#1e1e28; margin:2rem 0;"></div>

<div style="background:{cfg['bg']}; border:1px solid {cfg['border']};
            border-radius:20px; padding:2.5rem; margin-bottom:1.5rem;
            position:relative; overflow:hidden;">

  <!-- large background number -->
  <div style="position:absolute; right:1.5rem; top:50%; transform:translateY(-50%);
              font-family:'Space Grotesk',sans-serif; font-size:9rem; font-weight:700;
              color:{cfg['color']}08; line-height:1; pointer-events:none;
              user-select:none; letter-spacing:-0.05em;">
    {cfg['num']}
  </div>

  <!-- top row: label + pill -->
  <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:1.5rem;">
    <span style="font-family:'Space Mono',monospace; font-size:0.62rem;
                 letter-spacing:0.15em; color:#555; text-transform:uppercase;">
      Predicted Species
    </span>
    <span style="background:{cfg['pill_bg']}; color:{cfg['pill_fg']};
                 font-family:'Space Mono',monospace; font-size:0.62rem;
                 letter-spacing:0.1em; padding:5px 14px; border-radius:99px;
                 border:1px solid {cfg['border']}; text-transform:uppercase;">
      {conf:.0f}% match
    </span>
  </div>

  <!-- species name -->
  <div style="font-family:'Space Grotesk',sans-serif; font-size:3.2rem; font-weight:700;
              color:{cfg['color']}; line-height:1; letter-spacing:-0.02em; margin-bottom:0.5rem;">
    Iris {species.capitalize()}
  </div>
  <div style="font-family:'Space Grotesk',sans-serif; font-size:0.95rem;
              color:#666; font-weight:400; margin-bottom:2rem;">
    {cfg['desc']}
  </div>

  <!-- confidence bar -->
  <div>
    <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
      <span style="font-family:'Space Mono',monospace; font-size:0.6rem;
                   color:#555; letter-spacing:0.1em; text-transform:uppercase;">
        Confidence
      </span>
      <span style="font-family:'Space Mono',monospace; font-size:0.6rem;
                   color:{cfg['color']}; letter-spacing:0.05em; font-weight:700;">
        {conf:.1f}%
      </span>
    </div>
    <div style="background:#0f0f13; border-radius:4px; height:6px; overflow:hidden;">
      <div style="width:{conf:.1f}%; height:100%; background:{cfg['bar']};
                  border-radius:4px;"></div>
    </div>
  </div>

</div>
""", unsafe_allow_html=True)

# ── ALL PROBABILITIES ─────────────────────────────────────────────────────────
st.markdown("""
<p style="font-family:'Space Mono',monospace; font-size:0.65rem; letter-spacing:0.15em;
          color:#666; text-transform:uppercase; margin-bottom:1.2rem;">
  — All Probabilities
</p>
""", unsafe_allow_html=True)

for i, name in enumerate(names):
    p      = probs[i] * 100
    c      = SPECIES[name]
    active = (i == pred)

    name_col = c["color"] if active else "#444"
    pct_col  = c["color"] if active else "#333"
    bar_col  = c["bar"]   if active else "#2a2a35"
    bg_row   = c["bg"]    if active else "transparent"
    border   = c["border"] if active else "#1e1e28"
    weight   = "700" if active else "400"

    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:16px; padding:0.9rem 1.1rem;
                background:{bg_row}; border:1px solid {border};
                border-radius:12px; margin-bottom:10px;">

      <div style="width:10px; height:10px; border-radius:50%;
                  background:{c['color'] if active else '#2a2a35'};
                  flex-shrink:0;"></div>

      <span style="font-family:'Space Grotesk',sans-serif; font-size:1rem;
                   color:{name_col}; font-weight:{weight}; width:100px; flex-shrink:0;">
        {name.capitalize()}
      </span>

      <div style="flex:1; background:#0f0f13; border-radius:3px;
                  height:4px; overflow:hidden;">
        <div style="width:{p:.1f}%; height:100%; background:{bar_col};
                    border-radius:3px;"></div>
      </div>

      <span style="font-family:'Space Mono',monospace; font-size:0.78rem;
                   color:{pct_col}; font-weight:{weight}; width:46px;
                   text-align:right; flex-shrink:0;">
        {p:.1f}%
      </span>

    </div>
    """, unsafe_allow_html=True)

# ── FOOTER ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="height:1px; background:#1e1e28; margin:2.5rem 0 1.5rem;"></div>
""", unsafe_allow_html=True)
st.caption("IRIS DATASET  ·  R.A. FISHER  ·  1936  ·  LOGISTIC REGRESSION  ·  N=150  ·  3 CLASSES")