import streamlit as st
import torch
import torch.nn as nn

from PIL import Image
from torchvision import transforms
from streamlit_drawable_canvas import st_canvas


# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Digit Vision · AI Digit Recognizer",
    page_icon="🔢",
    layout="centered"
)

# =====================================================
# CUSTOM CSS — Dark & Light theme adaptive
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=Space+Mono:wght@400;700&display=swap');

/* ── Root tokens ── */
:root {
    --font-display: 'Space Grotesk', sans-serif;
    --font-mono: 'Space Mono', monospace;
    --radius: 12px;
    --radius-lg: 20px;
    --transition: 0.2s ease;
}

/* ── Light theme ── */
[data-testid="stAppViewContainer"],
.stApp {
    --bg:          #F7F8FC;
    --bg-card:     #FFFFFF;
    --bg-accent:   #EEF0FB;
    --text-primary:#12131A;
    --text-muted:  #6B7280;
    --border:      #E2E5EF;
    --accent:      #4F46E5;
    --accent-soft: #EEF0FB;
    --accent-glow: rgba(79,70,229,0.15);
    --success:     #059669;
    --warn:        #D97706;
    --error:       #DC2626;
    --info:        #2563EB;
}

/* ── Dark theme ── */
[data-testid="stAppViewContainer"][class*="dark"],
.stApp[class*="dark"],
@media (prefers-color-scheme: dark) {
    [data-testid="stAppViewContainer"],
    .stApp {
        --bg:          #0E0F1A;
        --bg-card:     #16182B;
        --bg-accent:   #1E2040;
        --text-primary:#F0F1FF;
        --text-muted:  #8B92B8;
        --border:      #2A2D4A;
        --accent:      #7C6FFF;
        --accent-soft: #1E2040;
        --accent-glow: rgba(124,111,255,0.2);
        --success:     #34D399;
        --warn:        #FBBF24;
        --error:       #F87171;
        --info:        #60A5FA;
    }
}

/* ── Base ── */
html, body, .stApp {
    background: var(--bg) !important;
    font-family: var(--font-display) !important;
    color: var(--text-primary) !important;
}

.block-container {
    max-width: 860px !important;
    padding: 2rem 1.25rem 4rem !important;
    margin: auto !important;
}

/* ── Hero header ── */
.dv-hero {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
}

.dv-hero-badge {
    display: inline-block;
    background: var(--accent-soft);
    color: var(--accent);
    font-family: var(--font-mono);
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 0.3rem 0.9rem;
    border-radius: 99px;
    border: 1px solid var(--accent-glow);
    margin-bottom: 1rem;
}

.dv-hero h1 {
    font-size: clamp(1.8rem, 5vw, 3rem);
    font-weight: 700;
    letter-spacing: -0.03em;
    color: var(--text-primary);
    margin: 0 0 0.5rem;
    line-height: 1.15;
}

.dv-hero h1 span {
    color: var(--accent);
}

.dv-hero p {
    color: var(--text-muted);
    font-size: 1rem;
    margin: 0;
}

/* ── How it works banner ── */
.dv-how {
    display: flex;
    gap: 1rem;
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 1.25rem 1.5rem;
    margin: 1.5rem 0 2rem;
    flex-wrap: wrap;
}

.dv-step {
    flex: 1;
    min-width: 140px;
    display: flex;
    align-items: flex-start;
    gap: 0.75rem;
}

.dv-step-num {
    font-family: var(--font-mono);
    font-size: 0.7rem;
    font-weight: 700;
    color: var(--accent);
    background: var(--accent-soft);
    border-radius: 6px;
    padding: 0.2rem 0.45rem;
    flex-shrink: 0;
    margin-top: 2px;
}

.dv-step-text strong {
    display: block;
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 0.1rem;
}

.dv-step-text span {
    font-size: 0.78rem;
    color: var(--text-muted);
    line-height: 1.4;
}

/* ── Tips card ── */
.dv-tips {
    background: var(--accent-soft);
    border: 1px solid var(--accent-glow);
    border-radius: var(--radius);
    padding: 1rem 1.25rem;
    margin: 1.25rem 0;
}

.dv-tips-title {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 0.6rem;
    font-family: var(--font-mono);
}

.dv-tips ul {
    margin: 0;
    padding-left: 1.2rem;
    color: var(--text-muted);
    font-size: 0.85rem;
    line-height: 1.7;
}

/* ── Result card ── */
.dv-result {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 1.5rem;
    margin-top: 1.5rem;
}

.dv-result-header {
    font-size: 0.72rem;
    font-family: var(--font-mono);
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 1rem;
}

.dv-big-digit {
    font-family: var(--font-mono);
    font-size: clamp(3.5rem, 12vw, 6rem);
    font-weight: 700;
    color: var(--accent);
    line-height: 1;
    display: block;
    text-align: center;
    letter-spacing: -0.04em;
}

.dv-conf-badge {
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 0.88rem;
    font-weight: 700;
    padding: 0.3rem 0.8rem;
    border-radius: 99px;
    margin-top: 0.5rem;
}

.dv-conf-high   { background: #D1FAE5; color: #065F46; }
.dv-conf-mid    { background: #FEF3C7; color: #92400E; }
.dv-conf-low    { background: #FEE2E2; color: #991B1B; }

@media (prefers-color-scheme: dark) {
    .dv-conf-high   { background: #064E3B; color: #6EE7B7; }
    .dv-conf-mid    { background: #451A03; color: #FCD34D; }
    .dv-conf-low    { background: #450A0A; color: #FCA5A5; }
}

/* ── Probability bar ── */
.dv-bar-row {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin: 0.45rem 0;
}

.dv-bar-label {
    font-family: var(--font-mono);
    font-size: 0.85rem;
    font-weight: 700;
    color: var(--text-muted);
    width: 1.5rem;
    text-align: right;
    flex-shrink: 0;
}

.dv-bar-track {
    flex: 1;
    height: 8px;
    background: var(--bg-accent);
    border-radius: 99px;
    overflow: hidden;
}

.dv-bar-fill {
    height: 100%;
    background: var(--accent);
    border-radius: 99px;
    transition: width 0.4s ease;
}

.dv-bar-pct {
    font-family: var(--font-mono);
    font-size: 0.78rem;
    color: var(--text-muted);
    width: 3.5rem;
    text-align: right;
    flex-shrink: 0;
}

/* ── Model info card ── */
.dv-model-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 1.5rem;
    margin-top: 2rem;
}

.dv-model-card h3 {
    font-size: 1rem;
    font-weight: 700;
    margin: 0 0 1rem;
    color: var(--text-primary);
}

.dv-stat-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
    gap: 0.75rem;
}

.dv-stat {
    background: var(--bg-accent);
    border-radius: var(--radius);
    padding: 0.85rem 1rem;
    text-align: center;
}

.dv-stat-val {
    font-family: var(--font-mono);
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--accent);
    display: block;
}

.dv-stat-label {
    font-size: 0.72rem;
    color: var(--text-muted);
    margin-top: 0.2rem;
}

.dv-arch {
    background: var(--bg-accent);
    border-radius: var(--radius);
    padding: 1rem;
    margin-top: 1rem;
    font-family: var(--font-mono);
    font-size: 0.78rem;
    color: var(--text-muted);
    line-height: 1.8;
}

/* ── Streamlit component overrides ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-card) !important;
    border-radius: var(--radius) !important;
    border: 1px solid var(--border) !important;
    padding: 4px !important;
    gap: 4px !important;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 8px !important;
    font-family: var(--font-display) !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
    color: var(--text-muted) !important;
}

.stTabs [aria-selected="true"] {
    background: var(--accent) !important;
    color: #ffffff !important;
}

.stButton > button {
    background: var(--accent) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: var(--radius) !important;
    font-family: var(--font-display) !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 0.65rem 1.5rem !important;
    width: 100% !important;
    transition: opacity var(--transition) !important;
}

.stButton > button:hover {
    opacity: 0.88 !important;
}

div[data-testid="stFileUploader"] {
    background: var(--bg-card) !important;
    border: 2px dashed var(--border) !important;
    border-radius: var(--radius-lg) !important;
}

.stSpinner > div {
    border-top-color: var(--accent) !important;
}

/* ── st_canvas ghost white box fix ── */
/* st_canvas renders a hidden white div above the actual black iframe.
   We hide it and ensure the component wrapper has no extra height. */
[data-testid="stCustomComponentV1"] > iframe[title="streamlit_drawable_canvas.st_canvas"] {
    display: block !important;
}
/* The wrapper div st_canvas injects before the iframe */
.element-container:has(iframe[title="streamlit_drawable_canvas.st_canvas"]) {
    line-height: 0 !important;
    padding: 0 !important;
    margin: 0 !important;
}
/* Rounded border directly on the iframe */
iframe[title="streamlit_drawable_canvas.st_canvas"] {
    border-radius: 14px !important;
    border: 3px solid var(--border) !important;
    box-shadow: 0 4px 24px var(--accent-glow) !important;
    display: block !important;
    overflow: hidden !important;
}

footer { display: none !important; }

/* ── Mobile tweaks ── */
@media (max-width: 600px) {
    .dv-how { flex-direction: column; gap: 0.75rem; }
    .dv-stat-grid { grid-template-columns: repeat(2, 1fr); }
    .block-container { padding: 1rem 0.75rem 3rem !important; }
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# MODEL DEFINITION
# =====================================================

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_layers = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        return self.fc_layers(self.conv_layers(x))


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource
def load_model():
    model = CNN().to(device)
    model.load_state_dict(torch.load("mnist_cnn.pth", map_location=device))
    model.eval()
    return model


model = load_model()

transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])


# =====================================================
# INFERENCE
# =====================================================

def predict_digit(image, source="upload"):
    """
    source = "canvas"  → image is white digit on black bg (matches MNIST) — no inversion
    source = "upload"  → image may be dark digit on light bg — auto-detect & invert if needed
    """
    img = image.convert("L")          # grayscale

    if source == "upload":
        import numpy as np
        arr = np.array(img)
        # If mean brightness > 127, background is light → invert so digit is white on black
        if arr.mean() > 127:
            from PIL import ImageOps
            img = ImageOps.invert(img)

    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)
        confidence, predicted = torch.max(probs, 1)

    return predicted.item(), confidence.item() * 100, probs.squeeze()


def confidence_class(conf):
    if conf >= 90:
        return "dv-conf-high", "High confidence"
    elif conf >= 70:
        return "dv-conf-mid", "Moderate confidence"
    else:
        return "dv-conf-low", "Low confidence"


def render_result(digit, confidence, probs):
    """Shared result renderer for both tabs."""
    css_cls, conf_label = confidence_class(confidence)

    st.markdown(f"""
    <div class="dv-result">
        <div class="dv-result-header">Prediction result</div>
        <div style="text-align:center; margin-bottom:1.25rem;">
            <span class="dv-big-digit">{digit}</span>
            <span class="dv-conf-badge {css_cls}">{conf_label} · {confidence:.1f}%</span>
        </div>
        <div class="dv-result-header" style="margin-bottom:0.6rem;">All digit probabilities</div>
    """, unsafe_allow_html=True)

    for i in range(10):
        p = probs[i].item() * 100
        highlight = " style='opacity:1'" if i == digit else " style='opacity:0.55'"
        st.markdown(f"""
        <div class="dv-bar-row"{highlight}>
            <div class="dv-bar-label">{i}</div>
            <div class="dv-bar-track">
                <div class="dv-bar-fill" style="width:{p:.1f}%"></div>
            </div>
            <div class="dv-bar-pct">{p:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


# =====================================================
# HERO
# =====================================================

st.markdown("""
<div class="dv-hero">
    <div class="dv-hero-badge">Powered by CNN · MNIST · PyTorch</div>
    <h1>Digit<span>Vision</span></h1>
    <p>Draw or upload a handwritten digit — AI identifies it in milliseconds.</p>
</div>
""", unsafe_allow_html=True)

# How it works strip
st.markdown("""
<div class="dv-how">
    <div class="dv-step">
        <span class="dv-step-num">01</span>
        <div class="dv-step-text">
            <strong>Draw or Upload</strong>
            <span>Sketch a digit on the canvas, or drop in a grayscale image.</span>
        </div>
    </div>
    <div class="dv-step">
        <span class="dv-step-num">02</span>
        <div class="dv-step-text">
            <strong>CNN Processes</strong>
            <span>The image is resized to 28×28 px and passed through two conv layers.</span>
        </div>
    </div>
    <div class="dv-step">
        <span class="dv-step-num">03</span>
        <div class="dv-step-text">
            <strong>Get Prediction</strong>
            <span>A probability score for every digit (0–9) is returned instantly.</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

st.divider()

# =====================================================
# TABS
# =====================================================

tab1, tab2 = st.tabs(["✏️  Draw a Digit", "📤  Upload Image"])

# ─── AUTO-SCROLL JS ────────────────────────────────
st.markdown("""
<script>
function scrollToId(id) {
    const el = document.getElementById(id);
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
}
</script>
""", unsafe_allow_html=True)


# ─── TAB 1 : DRAW ───────────────────────────────────
with tab1:

    st.markdown("""
    <div class="dv-tips">
        <div class="dv-tips-title">✦ Tips for best results</div>
        <ul>
            <li>Draw the digit <strong>large and centered</strong> on the black canvas.</li>
            <li>Use a single, thick, continuous stroke — no sketchy thin lines.</li>
            <li>White pen on black background mimics MNIST training data exactly.</li>
            <li>Clear and redraw if the shape looks too small or off-center.</li>
        </ul>
    </div>
    <div id="canvas-section"></div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <style>
    /* Hide the white ghost div that st_canvas renders above the actual canvas */
    [data-testid="stCanvas"] > div:first-child {
        display: none !important;
    }
    .dv-canvas-outer {
        width: 300px;
        height: 300px;
        margin: 0 auto 0.5rem;
        border: 3px solid var(--border);
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 0 4px 24px var(--accent-glow);
        line-height: 0;
        background: black;
    }
    /* The iframe st_canvas injects — force it to fill exactly */
    .dv-canvas-outer iframe,
    .dv-canvas-outer > div,
    .dv-canvas-outer > div > div,
    .dv-canvas-outer > div > div > iframe {
        width: 300px !important;
        height: 300px !important;
        min-height: 300px !important;
        border: none !important;
        display: block !important;
        margin: 0 !important;
        padding: 0 !important;
        background: black !important;
    }
    /* Kill any extra whitespace Streamlit adds around the component */
    .dv-canvas-outer .element-container,
    .dv-canvas-outer .stComponent {
        margin: 0 !important;
        padding: 0 !important;
        line-height: 0 !important;
    }
    .dv-canvas-hint {
        font-size: 0.72rem;
        color: var(--text-muted);
        text-align: center;
        font-family: var(--font-mono);
        margin-bottom: 0.5rem;
    }
    </style>
    """, unsafe_allow_html=True)

    col_l, col_c, col_r = st.columns([1, 2, 1])
    with col_c:
        canvas_key = f"canvas_{st.session_state.get('canvas_key', 0)}"
        canvas_result = st_canvas(
            fill_color="black",
            stroke_width=16,
            stroke_color="white",
            background_color="black",
            width=300,
            height=300,
            drawing_mode="freedraw",
            key=canvas_key
        )
        st.markdown('<div class="dv-canvas-hint">↩ Undo &nbsp;·&nbsp; ↪ Redo &nbsp;·&nbsp; 🗑 Delete — toolbar inside canvas</div>', unsafe_allow_html=True)

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            predict_btn = st.button("🔍  Predict", key="predict_draw", use_container_width=True)
        with col_btn2:
            reset_btn = st.button("🔄  Reset", key="reset_draw", use_container_width=True)

    if reset_btn:
        st.session_state["draw_result"] = None
        st.session_state["canvas_key"] = st.session_state.get("canvas_key", 0) + 1
        st.rerun()

    if predict_btn:
        if canvas_result.image_data is not None and canvas_result.image_data.max() > 0:
            image = Image.fromarray(canvas_result.image_data.astype("uint8"))
            with st.spinner("Running inference…"):
                digit, confidence, probs = predict_digit(image, source="canvas")
            st.session_state["draw_result"] = (digit, confidence, probs)
        else:
            st.warning("Draw a digit on the canvas first.")

    if st.session_state.get("draw_result"):
        st.markdown('<div id="draw-result-anchor"></div>', unsafe_allow_html=True)
        digit, confidence, probs = st.session_state["draw_result"]
        render_result(digit, confidence, probs)
        # Auto-scroll to result
        st.markdown("""
        <script>
            window.addEventListener('load', function() {
                const el = document.getElementById('draw-result-anchor');
                if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
            });
            setTimeout(function() {
                const el = document.getElementById('draw-result-anchor');
                if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }, 400);
        </script>
        """, unsafe_allow_html=True)


# ─── TAB 2 : UPLOAD ─────────────────────────────────
with tab2:

    st.markdown("""
    <div class="dv-tips">
        <div class="dv-tips-title">✦ What images work best</div>
        <ul>
            <li><strong>High contrast</strong> — dark digit on a light background (or inverted).</li>
            <li><strong>Single digit per image</strong> — the model predicts one digit at a time.</li>
            <li><strong>Centered digit</strong> with minimal surrounding whitespace.</li>
            <li><strong>Handwritten style</strong> — printed/typed fonts may still work, but MNIST training data is handwritten.</li>
            <li>PNG or JPG, any resolution — it's automatically resized to 28×28.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <style>
    .dv-upload-box {
        background: var(--bg-card);
        border: 2px dashed var(--border);
        border-radius: var(--radius-lg);
        padding: 1.5rem;
        text-align: center;
        transition: border-color 0.2s;
    }
    .dv-upload-box:hover { border-color: var(--accent); }
    .dv-preview-img img {
        border-radius: 12px !important;
        border: 2px solid var(--border) !important;
        max-height: 280px;
        object-fit: contain;
        width: 100%;
    }
    </style>
    """, unsafe_allow_html=True)

    upload_key = f"uploader_tab2_{st.session_state.get('upload_key', 0)}"

    col_l, col_c, col_r = st.columns([1, 2, 1])
    with col_c:
        uploaded_file = st.file_uploader(
            "Drop image here or click to browse",
            type=["png", "jpg", "jpeg"],
            key=upload_key,
            label_visibility="collapsed"
        )

    if uploaded_file:
        image = Image.open(uploaded_file)

        col_l2, col_c2, col_r2 = st.columns([1, 2, 1])
        with col_c2:
            st.markdown('<div class="dv-preview-img">', unsafe_allow_html=True)
            st.image(image, caption="Uploaded image", use_column_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

            col_p, col_rst = st.columns(2)
            with col_p:
                predict_btn2 = st.button("🔍  Predict", key="predict_upload", use_container_width=True)
            with col_rst:
                reset_btn2 = st.button("🔄  Reset", key="reset_upload", use_container_width=True)

        if reset_btn2:
            st.session_state["upload_result"] = None
            st.session_state["upload_key"] = st.session_state.get("upload_key", 0) + 1
            st.rerun()

        if predict_btn2:
            with st.spinner("Running inference…"):
                digit, confidence, probs = predict_digit(image, source="upload")
            st.session_state["upload_result"] = (digit, confidence, probs)

        if st.session_state.get("upload_result"):
            st.markdown('<div id="upload-result-anchor"></div>', unsafe_allow_html=True)
            digit, confidence, probs = st.session_state["upload_result"]
            render_result(digit, confidence, probs)
            st.markdown("""
            <script>
                setTimeout(function() {
                    const el = document.getElementById('upload-result-anchor');
                    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
                }, 400);
            </script>
            """, unsafe_allow_html=True)

    elif st.session_state.get("upload_result"):
        # Reset was clicked — clear result too
        st.session_state["upload_result"] = None


# =====================================================
# MODEL INFO (always visible at bottom)
# =====================================================

st.markdown("""
<div class="dv-model-card">
    <h3>🧠 About this Model</h3>
    <div class="dv-stat-grid">
        <div class="dv-stat">
            <span class="dv-stat-val">99.47%</span>
            <div class="dv-stat-label">Test Accuracy</div>
        </div>
        <div class="dv-stat">
            <span class="dv-stat-val">48K</span>
            <div class="dv-stat-label">Training Images</div>
        </div>
        <div class="dv-stat">
            <span class="dv-stat-val">12K</span>
            <div class="dv-stat-label">Validation Images</div>
        </div>
        <div class="dv-stat">
            <span class="dv-stat-val">10K</span>
            <div class="dv-stat-label">Test Images</div>
        </div>
        <div class="dv-stat">
            <span class="dv-stat-val">20</span>
            <div class="dv-stat-label">Epochs Trained</div>
        </div>
        <div class="dv-stat">
            <span class="dv-stat-val">CNN</span>
            <div class="dv-stat-label">Architecture</div>
        </div>
    </div>
    <div class="dv-arch">
Input (1×28×28)
  → Conv2D(1→32) + BN + ReLU → Conv2D(32→32) + BN + ReLU → MaxPool → Dropout(0.25)
  → Conv2D(32→64) + BN + ReLU → Conv2D(64→64) + BN + ReLU → MaxPool → Dropout(0.25)
  → Flatten → Linear(3136→256) + BN + ReLU + Dropout(0.5)
  → Linear(256→10) → Softmax
    </div>
</div>

<div style="text-align:center; margin-top:2rem; font-size:0.78rem; color:var(--text-muted); font-family:var(--font-mono);">
    Built with Streamlit · PyTorch · MNIST
</div>
""", unsafe_allow_html=True)