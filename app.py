import streamlit as st
import streamlit.components.v1 as components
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
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap');

:root {
    --font-ui: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --font-mono: 'JetBrains Mono', monospace;
    --radius: 8px;
    --bg: #F6F7F9;
    --surface: #FFFFFF;
    --surface-muted: #EEF1F5;
    --text: #111827;
    --muted: #667085;
    --border: #D8DEE8;
    --accent: #2563EB;
    --accent-soft: #EFF6FF;
    --success-bg: #ECFDF3;
    --success-text: #027A48;
    --warn-bg: #FFFAEB;
    --warn-text: #B54708;
    --error-bg: #FEF3F2;
    --error-text: #B42318;
}

html, body, .stApp {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: var(--font-ui) !important;
}

.block-container {
    max-width: 920px !important;
    padding: 3.75rem 1rem 3rem !important;
}

.dv-hero {
    padding: 1rem 0 0.75rem;
}

.dv-hero-badge {
    color: var(--accent);
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 0.45rem;
}

.dv-hero h1 {
    color: var(--text);
    font-size: clamp(2rem, 7vw, 3.2rem);
    font-weight: 700;
    line-height: 1.05;
    margin: 0 0 0.55rem;
}

.dv-hero h1 span {
    color: var(--accent);
}

.dv-hero p {
    color: var(--muted);
    font-size: 1rem;
    margin: 0;
    max-width: 620px;
}

.dv-how {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.75rem;
    margin: 1rem 0 1.25rem;
}

.dv-step {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1rem;
}

.dv-step-num {
    display: inline-block;
    color: var(--accent);
    background: var(--accent-soft);
    border-radius: 6px;
    font-family: var(--font-mono);
    font-size: 0.72rem;
    font-weight: 700;
    padding: 0.18rem 0.45rem;
    margin-bottom: 0.55rem;
}

.dv-step-text strong {
    display: block;
    color: var(--text);
    font-size: 0.9rem;
    font-weight: 700;
    margin-bottom: 0.2rem;
}

.dv-step-text span {
    color: var(--muted);
    font-size: 0.82rem;
    line-height: 1.45;
}

.dv-tips {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1rem;
    margin: 1rem 0;
}

.dv-tips-title {
    color: var(--text);
    font-size: 0.9rem;
    font-weight: 700;
    margin-bottom: 0.55rem;
}

.dv-tips ul {
    color: var(--muted);
    font-size: 0.88rem;
    line-height: 1.65;
    margin: 0;
    padding-left: 1.15rem;
}

.dv-canvas-wrap {
    display: flex;
    justify-content: center;
    margin: 0.25rem 0 0.65rem;
    width: 100%;
}

.dv-canvas-hint {
    color: var(--muted);
    font-size: 0.78rem;
    margin: 0 0 0.75rem;
    text-align: center;
}

.dv-scroll-anchor {
    display: block;
    height: 1px;
    scroll-margin-top: 110px;
}

.dv-result {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.25rem;
    margin-top: 1.25rem;
}

.dv-result-header {
    color: var(--muted);
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-bottom: 0.8rem;
}

.dv-big-digit {
    color: var(--accent);
    display: block;
    font-family: var(--font-mono);
    font-size: clamp(3.5rem, 15vw, 5.5rem);
    font-weight: 700;
    line-height: 1;
    text-align: center;
}

.dv-conf-badge {
    display: inline-block;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 700;
    margin-top: 0.55rem;
    padding: 0.32rem 0.75rem;
}

.dv-conf-high { background: var(--success-bg); color: var(--success-text); }
.dv-conf-mid { background: var(--warn-bg); color: var(--warn-text); }
.dv-conf-low { background: var(--error-bg); color: var(--error-text); }

.dv-bar-row {
    align-items: center;
    display: flex;
    gap: 0.7rem;
    margin: 0.45rem 0;
}

.dv-bar-label {
    color: var(--muted);
    flex-shrink: 0;
    font-family: var(--font-mono);
    font-size: 0.85rem;
    font-weight: 700;
    text-align: right;
    width: 1.5rem;
}

.dv-bar-track {
    background: var(--surface-muted);
    border-radius: 999px;
    flex: 1;
    height: 8px;
    overflow: hidden;
}

.dv-bar-fill {
    background: var(--accent);
    border-radius: 999px;
    height: 100%;
    transition: width 0.4s ease;
}

.dv-bar-pct {
    color: var(--muted);
    flex-shrink: 0;
    font-family: var(--font-mono);
    font-size: 0.78rem;
    text-align: right;
    width: 3.5rem;
}

.dv-model-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.25rem;
    margin-top: 1.5rem;
}

.dv-model-card h3 {
    color: var(--text);
    font-size: 1rem;
    font-weight: 700;
    margin: 0 0 1rem;
}

.dv-stat-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
    gap: 0.75rem;
}

.dv-stat {
    background: var(--surface-muted);
    border-radius: var(--radius);
    padding: 0.85rem;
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
    color: var(--muted);
    font-size: 0.72rem;
    margin-top: 0.2rem;
}

.dv-arch {
    background: var(--surface-muted);
    border-radius: var(--radius);
    color: var(--muted);
    font-family: var(--font-mono);
    font-size: 0.78rem;
    line-height: 1.75;
    overflow-x: auto;
    padding: 1rem;
    margin-top: 1rem;
}

.stTabs [data-baseweb="tab-list"] {
    background: var(--surface) !important;
    border-radius: var(--radius) !important;
    border: 1px solid var(--border) !important;
    display: flex !important;
    justify-content: space-between !important;
    padding: 4px !important;
    gap: 0 !important;
    width: 100% !important;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 6px !important;
    color: var(--muted) !important;
    font-family: var(--font-ui) !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
}

.stTabs [data-baseweb="tab"]:last-child {
    margin-left: auto !important;
}

.stTabs [data-baseweb="tab-list"] [role="tab"]:last-of-type {
    margin-left: auto !important;
}

.stTabs [aria-selected="true"] {
    background: var(--accent) !important;
    color: #ffffff !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    display: none !important;
}

.stButton > button {
    background: var(--accent) !important;
    border: none !important;
    border-radius: var(--radius) !important;
    color: #ffffff !important;
    font-family: var(--font-ui) !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 0.65rem 1.5rem !important;
    width: 100% !important;
}

.stButton > button:hover {
    background: #1D4ED8 !important;
    border: none !important;
    color: #ffffff !important;
}

div[data-testid="stFileUploader"] {
    background: var(--surface) !important;
    border: 2px dashed var(--border) !important;
    border-radius: var(--radius) !important;
}

.stSpinner > div {
    border-top-color: var(--accent) !important;
}

[data-testid="stCustomComponentV1"] > iframe[title="streamlit_drawable_canvas.st_canvas"] {
    display: block !important;
}

[data-testid="stCustomComponentV1"] {
    display: flex !important;
    justify-content: center !important;
    width: 100% !important;
}

.element-container:has(iframe[title="streamlit_drawable_canvas.st_canvas"]) {
    display: flex !important;
    justify-content: center !important;
    line-height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}

iframe[title="streamlit_drawable_canvas.st_canvas"] {
    background: #000000 !important;
    border: 2px solid #111827 !important;
    border-radius: var(--radius) !important;
    display: block !important;
    margin-left: auto !important;
    margin-right: auto !important;
    max-width: min(100%, 320px) !important;
    overflow: hidden !important;
}

footer { display: none !important; }

@media (max-width: 700px) {
    .block-container { padding: 3.5rem 0.75rem 2.5rem !important; }
    .dv-how { grid-template-columns: 1fr; }
    .dv-stat-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .stTabs [data-baseweb="tab"] { font-size: 0.84rem !important; padding-left: 0.55rem !important; padding-right: 0.55rem !important; }
}

@media (max-width: 380px) {
    .dv-stat-grid { grid-template-columns: 1fr; }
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
    source = "canvas"  -> image is white digit on black bg (matches MNIST), no inversion
    source = "upload"  -> image may be dark digit on light bg, auto-detect and invert if needed
    """
    img = image.convert("L")          # grayscale

    if source == "upload":
        import numpy as np
        arr = np.array(img)
        # If mean brightness > 127, background is light, so invert to white digit on black.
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


def make_square_preview(image, size=320):
    """Create a fixed-size preview matching the drawing canvas."""
    preview_image = image.convert("RGB").copy()
    preview_image.thumbnail((size, size), Image.Resampling.LANCZOS)

    preview = Image.new("RGB", (size, size), "#000000")
    x = (size - preview_image.width) // 2
    y = (size - preview_image.height) // 2
    preview.paste(preview_image, (x, y))
    return preview


def scroll_script(target_id=None):
    target_js = f"scrollToAnchor('{target_id}', 450);" if target_id else ""
    components.html(f"""
    <script>
    (function() {{
        const doc = window.parent.document;

        function scrollToAnchor(id, delay) {{
            setTimeout(function() {{
                const el = doc.getElementById(id);
                if (!el) return;
                el.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
            }}, delay || 0);
        }}

        function bindTabs() {{
            const tabs = Array.from(doc.querySelectorAll('[role="tab"]'));
            tabs.forEach(function(tab) {{
                if (tab.dataset.dvScrollBound === '1') return;
                const label = (tab.innerText || tab.textContent || '').trim();
                if (!label.includes('Draw') && !label.includes('Upload')) return;

                tab.dataset.dvScrollBound = '1';
                tab.addEventListener('click', function() {{
                    const target = label.includes('Upload') ? 'upload-section' : 'canvas-section';
                    scrollToAnchor(target, 500);
                }}, true);
            }});
        }}

        bindTabs();
        setTimeout(bindTabs, 300);
        setTimeout(bindTabs, 900);
        setTimeout(bindTabs, 1600);
        {target_js}
    }})();
    </script>
    """, height=0)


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

tab1, tab2 = st.tabs(["Draw a Digit", "Upload Image"])

scroll_script()


# ─── TAB 1 : DRAW ───────────────────────────────────
with tab1:

    st.markdown("""
    <div class="dv-tips">
        <div class="dv-tips-title">Tips for best results</div>
        <ul>
            <li>Draw the digit <strong>large and centered</strong> on the black canvas.</li>
            <li>Use a single, thick, continuous stroke — no sketchy thin lines.</li>
            <li>White pen on black background mimics MNIST training data exactly.</li>
            <li>Clear and redraw if the shape looks too small or off-center.</li>
        </ul>
    </div>
    <div id="canvas-section" class="dv-scroll-anchor"></div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="dv-canvas-wrap">', unsafe_allow_html=True)
    canvas_key = f"canvas_{st.session_state.get('canvas_key', 0)}"
    canvas_result = st_canvas(
        fill_color="black",
        stroke_width=18,
        stroke_color="white",
        background_color="black",
        width=320,
        height=320,
        drawing_mode="freedraw",
        key=canvas_key
    )
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('<div class="dv-canvas-hint">Use the canvas toolbar to undo, redo, or delete strokes.</div>', unsafe_allow_html=True)

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        predict_btn = st.button("Predict", key="predict_draw", use_container_width=True)
    with col_btn2:
        reset_btn = st.button("Reset", key="reset_draw", use_container_width=True)

    if reset_btn:
        st.session_state["draw_result"] = None
        st.session_state["canvas_key"] = st.session_state.get("canvas_key", 0) + 1
        st.rerun()

    if predict_btn:
        if canvas_result.image_data is not None and canvas_result.image_data.max() > 0:
            image = Image.fromarray(canvas_result.image_data.astype("uint8"))
            with st.spinner("Running inference..."):
                digit, confidence, probs = predict_digit(image, source="canvas")
            st.session_state["draw_result"] = (digit, confidence, probs)
        else:
            st.warning("Draw a digit on the canvas first.")

    if st.session_state.get("draw_result"):
        st.markdown('<div id="draw-result-anchor" class="dv-scroll-anchor"></div>', unsafe_allow_html=True)
        digit, confidence, probs = st.session_state["draw_result"]
        render_result(digit, confidence, probs)
        scroll_script("draw-result-anchor")


# ─── TAB 2 : UPLOAD ─────────────────────────────────
with tab2:

    st.markdown("""
    <div id="upload-section" class="dv-scroll-anchor"></div>
    <div class="dv-tips">
        <div class="dv-tips-title">What images work best</div>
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
        background: var(--surface);
        border: 2px dashed var(--border);
        border-radius: var(--radius);
        padding: 1.5rem;
        text-align: center;
        transition: border-color 0.2s;
    }
    .dv-upload-box:hover { border-color: var(--accent); }
    [data-testid="stImage"] {
        align-items: center;
        display: flex;
        flex-direction: column;
    }
    .dv-preview-img img {
        background: #000000 !important;
        border: 2px solid var(--border) !important;
        border-radius: var(--radius) !important;
        height: 320px !important;
        object-fit: contain;
        width: 320px !important;
    }
    </style>
    """, unsafe_allow_html=True)

    upload_key = f"uploader_tab2_{st.session_state.get('upload_key', 0)}"

    uploaded_file = st.file_uploader(
        "Drop image here or click to browse",
        type=["png", "jpg", "jpeg"],
        key=upload_key,
        label_visibility="collapsed"
    )

    if uploaded_file:
        image = Image.open(uploaded_file)
        preview_image = make_square_preview(image)

        st.markdown('<div class="dv-preview-img">', unsafe_allow_html=True)
        st.image(preview_image, caption="Uploaded image", width=320)
        st.markdown('</div>', unsafe_allow_html=True)

        col_p, col_rst = st.columns(2)
        with col_p:
            predict_btn2 = st.button("Predict", key="predict_upload", use_container_width=True)
        with col_rst:
            reset_btn2 = st.button("Reset", key="reset_upload", use_container_width=True)

        if reset_btn2:
            st.session_state["upload_result"] = None
            st.session_state["upload_key"] = st.session_state.get("upload_key", 0) + 1
            st.rerun()

        if predict_btn2:
            with st.spinner("Running inference..."):
                digit, confidence, probs = predict_digit(image, source="upload")
            st.session_state["upload_result"] = (digit, confidence, probs)

        if st.session_state.get("upload_result"):
            st.markdown('<div id="upload-result-anchor" class="dv-scroll-anchor"></div>', unsafe_allow_html=True)
            digit, confidence, probs = st.session_state["upload_result"]
            render_result(digit, confidence, probs)
            scroll_script("upload-result-anchor")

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

<div style="text-align:center; margin-top:2rem; font-size:0.78rem; color:var(--muted); font-family:var(--font-mono);">
    Built with Streamlit · PyTorch · MNIST
</div>
""", unsafe_allow_html=True)
