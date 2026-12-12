import base64
import json
import math
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "plant_disease_model.pth"
CLASSES_PATH = BASE_DIR / "class_names.json"
ALLOWED_TYPES = ["jpg", "jpeg", "png", "webp", "bmp", "tiff", "tif"]

st.set_page_config(
    page_title="Plant Disease Prediction",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ----------------------------------------------------------------------------
# Model (same architecture as the FastAPI app so the .pth weights load as-is)
# ----------------------------------------------------------------------------
class alex_net_model(nn.Module):
    def __init__(self, num_of_feature, num_of_classes):
        super().__init__()
        self.model = models.alexnet(weights=None)
        self.model.features = nn.Sequential(*list(self.model.features.children())[:8])

        self.model.features[0] = nn.Conv2d(num_of_feature, 64, kernel_size=5, stride=3, padding=2)
        self.model.features[1] = nn.ReLU()
        self.model.features[2] = nn.MaxPool2d(kernel_size=3, stride=2, dilation=1)

        self.model.features[3] = nn.Conv2d(64, 192, kernel_size=4, stride=3, padding=2)
        self.model.features[4] = nn.ReLU()
        self.model.features[5] = nn.MaxPool2d(kernel_size=3, stride=2, dilation=1)

        self.model.features[6] = nn.Conv2d(192, 284, kernel_size=4, stride=3, padding=2)
        self.model.features[7] = nn.ReLU()

        self.model.avgpool = nn.AdaptiveAvgPool2d(output_size=(2, 2))
        self.model.classifier[0] = nn.Dropout(0.5)
        self.model.classifier[1] = nn.Linear(284 * 2 * 2, 128, bias=True)
        self.model.classifier[2] = nn.ReLU()
        self.model.classifier[3] = nn.Dropout(0.5)
        self.model.classifier[4] = nn.Linear(128, 128, bias=True)
        self.model.classifier[5] = nn.ReLU()
        self.model.classifier[6] = nn.Linear(128, num_of_classes)

    def forward(self, x):
        return self.model(x)


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    with open(CLASSES_PATH, "r") as f:
        class_names = json.load(f)
    model = alex_net_model(3, len(class_names))
    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, class_names


TRANSFORM = transforms.Compose(
    [
        transforms.Resize((150, 150)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def split_label(raw: str):
    """'Tomato___Late_blight' -> ('Tomato', 'Late blight', is_healthy)"""
    plant, _, condition = raw.partition("___")
    clean = lambda s: s.replace("_", " ").replace("  ", " ").strip()
    return clean(plant), clean(condition), condition.strip().lower() == "healthy"


def to_b64(img: Image.Image, size=700) -> str:
    thumb = img.copy()
    thumb.thumbnail((size, size))
    buf = BytesIO()
    thumb.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def predict(model, class_names, file):
    """Run one uploaded file through the model. Returns a result dict."""
    try:
        image = Image.open(BytesIO(file.getvalue())).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return {"name": file.name, "ok": False, "error": "Could not read this image file."}

    tensor = TRANSFORM(image).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
    top_p, top_i = torch.topk(probs, k=3)
    plant, condition, healthy = split_label(class_names[top_i[0].item()])
    return {
        "name": file.name,
        "ok": True,
        "img": to_b64(image),
        "plant": plant,
        "condition": condition,
        "healthy": healthy,
        "conf": top_p[0].item() * 100,
        "others": [
            (" – ".join(x for x in split_label(class_names[i.item()])[:2]), p.item() * 100)
            for i, p in zip(top_i[1:], top_p[1:])
        ],
    }


# ----------------------------------------------------------------------------
# HTML pieces
# ----------------------------------------------------------------------------
def html(s: str) -> str:
    # Markdown treats 4+ leading spaces as code, so strip every line.
    return "\n".join(line.strip() for line in s.strip().splitlines() if line.strip())


LOGO = """<svg width="58" height="58" viewBox="0 0 64 64" fill="none">
<path d="M31 56C31 56 6 46 6 20c0-4 2-9 4-11 12 2 21 12 21 26v21z" fill="#1fa84f"/>
<path d="M33 56C33 56 58 44 58 16c0-3-1-7-3-9-13 3-22 14-22 29v20z" fill="#35d06a"/>
<path d="M31 56V30M33 56V28" stroke="#0b2a1a" stroke-width="2" stroke-linecap="round"/>
</svg>"""


def gauge_svg(pct: float) -> str:
    cx, cy, r = 150, 150, 115

    def pt(rad, p):
        th = math.radians(180 - p * 1.8)
        return cx + rad * math.cos(th), cy - rad * math.sin(th)

    ticks = ""
    for p in (0, 20, 40, 60, 80, 100):
        x1, y1 = pt(r - 12, p)
        x2, y2 = pt(r - 19, p)
        lx, ly = pt(r - 34, p)
        ticks += f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#cfe3dc" stroke-width="2"/>'
        ticks += (
            f'<text x="{lx:.1f}" y="{ly:.1f}" fill="#e8f3ef" font-size="15" font-weight="500" '
            f'text-anchor="middle" dominant-baseline="middle">{p}</text>'
        )
    nx, ny = pt(r - 24, pct)
    return html(
        f"""
        <svg viewBox="0 0 300 178" width="100%" style="max-width:340px">
        <defs><linearGradient id="g" gradientUnits="userSpaceOnUse" x1="{cx - r}" y1="0" x2="{cx + r}" y2="0">
        <stop offset="0" stop-color="#19e6c1"/><stop offset=".28" stop-color="#6fe03a"/>
        <stop offset=".55" stop-color="#f3e11a"/><stop offset=".8" stop-color="#f59a1f"/>
        <stop offset="1" stop-color="#ef4b2b"/></linearGradient></defs>
        <path d="M {cx - r} {cy} A {r} {r} 0 0 1 {cx + r} {cy}" fill="none" stroke="url(#g)" stroke-width="15" stroke-linecap="round"/>
        {ticks}
        <line x1="{cx}" y1="{cy}" x2="{nx:.1f}" y2="{ny:.1f}" stroke="#fff" stroke-width="5" stroke-linecap="round"/>
        <circle cx="{cx}" cy="{cy}" r="11" fill="#e9f1ee" stroke="#143a33" stroke-width="3"/>
        </svg>
        """
    )


def conf_color(pct: float) -> str:
    return "#2be06b" if pct >= 80 else "#f3d11a" if pct >= 55 else "#f59a1f"


def result_panel(r: dict) -> str:
    if r["healthy"]:
        tone, icon, title = "ok", "✔", "Healthy Plant"
        sub = f'{r["plant"]} · No disease detected.'
    else:
        tone, icon, title = "bad", "!", r["condition"]
        sub = f'{r["plant"]} leaf · Disease detected.'

    others = ""
    if r["others"]:
        items = ", ".join(f"{n} ({p:.1f}%)" for n, p in r["others"])
        others = f'<div class="pd-others">Next most likely: {items}</div>'

    note = ""
    if r["conf"] < 60:
        note = '<div class="pd-note">Low confidence. Try a sharper, close-up photo of a single leaf.</div>'

    return html(
        f"""
        <div class="pd-grid">
          <div class="pd-card pd-imgcard">
            <img src="data:image/jpeg;base64,{r['img']}"/>
            <div class="pd-cap">🖼&nbsp; Uploaded Image</div>
          </div>
          <div class="pd-card pd-status pd-{tone}">
            <div class="pd-badge">{icon}</div>
            <div class="pd-title">{title}</div>
            <div class="pd-sub">{sub}</div>
          </div>
          <div class="pd-card pd-gauge">
            {gauge_svg(r['conf'])}
            <div class="pd-gl">Confidence Meter</div>
            <div class="pd-gv" style="color:{conf_color(r['conf'])}">{r['conf']:.1f}%</div>
          </div>
        </div>
        {note}{others}
        """
    )


def batch_row(r: dict) -> str:
    if not r["ok"]:
        return html(
            f"""<div class="pd-row"><div class="pd-thumb pd-thumb-x">?</div>
            <div class="pd-rmain"><b>{r['name']}</b><span class="pd-err">{r['error']}</span></div></div>"""
        )
    tone = "ok" if r["healthy"] else "bad"
    label = "Healthy" if r["healthy"] else r["condition"]
    return html(
        f"""
        <div class="pd-row">
          <img class="pd-thumb" src="data:image/jpeg;base64,{r['img']}"/>
          <div class="pd-rmain"><b>{r['name']}</b><span>{r['plant']}</span></div>
          <div class="pd-chip pd-{tone}">{label}</div>
          <div class="pd-rconf">
            <div class="pd-bar"><i style="width:{r['conf']:.1f}%;background:{conf_color(r['conf'])}"></i></div>
            <span style="color:{conf_color(r['conf'])}">{r['conf']:.1f}%</span>
          </div>
        </div>
        """
    )


# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
:root{--g:#22d36b;--g2:#18b957;--panel:rgba(16,38,40,.62);--line:rgba(130,185,180,.28);--txt:#eef6f3;--mut:#a6c0b9;--bad:#ff7a45}
html,body,.stApp,[class*="css"]{font-family:'Poppins',sans-serif;color:var(--txt)}
.stApp{background:radial-gradient(1200px 600px at 15% 0%,#0f2f26 0%,transparent 60%),
 radial-gradient(900px 600px at 100% 40%,#0c2b24 0%,transparent 60%),linear-gradient(180deg,#061510,#0a1d19 60%,#07140f)}
.stApp::before,.stApp::after{content:"";position:fixed;pointer-events:none;z-index:0;opacity:.55;background-repeat:no-repeat;background-size:contain}
.stApp::before{left:-30px;top:36%;width:230px;height:260px;
 background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><path d='M5 95C5 40 40 8 95 5 98 60 62 95 5 95z' fill='%231f8a45'/><path d='M8 92C35 60 60 35 92 8' stroke='%23125a2c' stroke-width='2' fill='none'/></svg>")}
.stApp::after{right:-20px;bottom:6%;width:260px;height:300px;transform:scaleX(-1);
 background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><path d='M5 95C5 40 40 8 95 5 98 60 62 95 5 95z' fill='%231f8a45'/><path d='M8 92C35 60 60 35 92 8' stroke='%23125a2c' stroke-width='2' fill='none'/></svg>")}
#MainMenu,footer,header[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"]{display:none!important}
.block-container{max-width:1180px;padding:1.2rem 1rem 3rem}
.main .block-container,[data-testid="stMainBlockContainer"]{position:relative;z-index:1}

/* header */
.pd-head{display:flex;align-items:center;gap:22px;padding:4px 0 14px}
.pd-head h1{font-size:2.5rem;font-weight:700;margin:0;letter-spacing:-.5px;color:#fff;line-height:1.1}
.pd-head h1 span{color:var(--g)}
.st-key-about,[data-testid="stPopover"]{display:flex;justify-content:flex-end}
.st-key-about button,[data-testid="stPopover"] button{border-radius:999px!important;border:1px solid var(--line)!important;background:rgba(10,30,32,.85)!important;color:var(--txt)!important;padding:.55rem 1.6rem;font-weight:500;width:auto}
.st-key-about button *,[data-testid="stPopover"] button *{color:var(--txt)!important}
.st-key-about button:hover,[data-testid="stPopover"] button:hover{border-color:var(--g)!important}

/* panels */
.st-key-panel_in,.st-key-panel_out{background:var(--panel);border:1px solid var(--line);border-radius:22px;padding:1.4rem 1.6rem;backdrop-filter:blur(6px)}
.st-key-panel_in{border-style:dashed;margin-bottom:1.4rem}
.pd-ph{display:flex;align-items:center;gap:14px;font-size:1.25rem;font-weight:600;padding-bottom:.7rem;border-bottom:1px solid rgba(34,211,107,.55);margin-bottom:1.1rem}
.pd-ph i{font-style:normal;color:var(--g);font-size:1.5rem}

/* mode toggle */
.st-key-mode,.st-key-mode>div{width:100%}
.st-key-mode div[role="radiogroup"]{width:100%;justify-content:center;gap:18px;margin-bottom:.6rem}
.st-key-mode label{background:rgba(10,28,32,.8);border:1px solid var(--line);border-radius:14px;padding:.75rem 2rem!important;margin:0!important;cursor:pointer;transition:all .15s}
.st-key-mode label>div:first-child{display:none}
.st-key-mode label p{font-size:1.05rem;font-weight:500;color:var(--txt)}
.st-key-mode label:has(input:checked){border:2px solid var(--g);background:rgba(20,70,50,.75);box-shadow:0 0 22px rgba(34,211,107,.45)}

/* uploader */
.st-key-uploader [data-testid="stFileUploaderDropzone"]{background:rgba(8,24,28,.55);border:1.5px dashed var(--line);border-radius:16px;
 display:flex!important;flex-direction:column!important;justify-content:center;align-items:center;gap:14px;
 height:auto!important;min-height:210px;padding:1.6rem 1rem;overflow:visible;position:relative}
.st-key-uploader [data-testid="stFileUploaderDropzoneInstructions"]{display:flex!important;flex-direction:column;align-items:center;gap:12px;margin:0;position:static}
.st-key-uploader [data-testid="stFileUploaderDropzoneInstructions"]>*{display:none}
.st-key-uploader [data-testid="stFileUploaderDropzoneInstructions"]::before{content:"";width:54px;height:40px;background-repeat:no-repeat;background-position:center;background-size:contain;
 background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 48' fill='none' stroke='%23e8f3ef' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'><path d='M16 38h30a12 12 0 0 0 2-23.8A16 16 0 0 0 17 17 10.5 10.5 0 0 0 16 38z'/><path d='M32 40V22M25 28l7-7 7 7'/></svg>")}
.st-key-uploader [data-testid="stFileUploaderDropzoneInstructions"]::after{content:var(--drop-text);font-size:1.05rem;color:var(--txt)}
.st-key-uploader [data-testid="stFileUploaderDropzone"] button{position:static!important;margin:0!important;float:none;border-radius:999px;border:1px solid var(--txt);background:transparent;color:var(--txt);padding:.25rem 1.4rem}
.st-key-uploader [data-testid="stFileUploaderDropzone"] button:hover{border-color:var(--g);color:var(--g)}
.st-key-uploader [data-testid="stFileUploaderFile"]{color:var(--txt)}
.pd-hint{text-align:center;color:var(--mut);font-size:.82rem;margin:.8rem 0 1rem}

/* submit */
.st-key-submit{display:flex;flex-direction:column;align-items:center;width:100%}
.st-key-submit>div,.st-key-submit [data-testid="stButton"]{display:flex;justify-content:center;width:100%}
.st-key-submit button{color:#fff!important;background:linear-gradient(180deg,#1fd466,#10a84c);border:none;color:#fff;font-weight:600;font-size:1.15rem;
 padding:.7rem 3.6rem;border-radius:16px;box-shadow:0 6px 22px rgba(34,211,107,.35)}
.st-key-submit button:hover{filter:brightness(1.08);color:#fff}
.st-key-submit button p,.st-key-submit button *{font-size:1.15rem;font-weight:600;color:#fff!important}

/* result grid */
.pd-grid{display:grid;grid-template-columns:1.05fr 1fr .95fr;gap:20px}
@media(max-width:820px){.pd-grid{grid-template-columns:1fr}.pd-head h1{font-size:1.7rem}}
.pd-card{background:rgba(10,26,32,.7);border:1px solid var(--line);border-radius:18px;padding:16px;min-height:270px}
.pd-imgcard{display:flex;flex-direction:column;align-items:center;justify-content:space-between;gap:10px}
.pd-imgcard img{width:100%;height:230px;object-fit:cover;border-radius:10px;border:3px solid #dfe8e5}
.pd-cap{color:var(--mut);font-size:.9rem}
.pd-status{display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;gap:8px}
.pd-status.pd-ok{border:2px solid var(--g);background:linear-gradient(180deg,rgba(20,90,55,.5),rgba(12,50,38,.55));box-shadow:0 0 24px rgba(34,211,107,.2)}
.pd-status.pd-bad{border:2px solid var(--bad);background:linear-gradient(180deg,rgba(110,50,20,.45),rgba(60,30,20,.5));box-shadow:0 0 24px rgba(255,122,69,.18)}
.pd-badge{width:76px;height:76px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:2.4rem;font-weight:700;color:#08210f}
.pd-ok .pd-badge{background:#2fe27a}
.pd-bad .pd-badge{background:var(--bad);color:#2a0f04}
.pd-title{font-size:2rem;font-weight:700;line-height:1.15}
.pd-ok .pd-title{color:#35e47c}
.pd-bad .pd-title{color:#ffa273}
.pd-sub{color:#d8e8e2;font-size:1.02rem}
.pd-gauge{display:flex;flex-direction:column;align-items:center;justify-content:center}
.pd-gl{font-weight:600;margin-top:2px}
.pd-gv{font-size:2.2rem;font-weight:600;line-height:1.1}
.pd-others{margin-top:14px;color:var(--mut);font-size:.88rem;text-align:center}
.pd-note{margin-top:14px;padding:.6rem 1rem;border-radius:12px;background:rgba(245,154,31,.12);border:1px solid rgba(245,154,31,.45);color:#ffd9a3;font-size:.92rem;text-align:center}

/* batch rows */
.pd-row{display:grid;grid-template-columns:64px 1.4fr 1.2fr 1.2fr;align-items:center;gap:16px;padding:10px 14px;margin-bottom:10px;
 background:rgba(10,26,32,.7);border:1px solid var(--line);border-radius:14px}
@media(max-width:820px){.pd-row{grid-template-columns:56px 1fr;}}
.pd-thumb{width:64px;height:64px;object-fit:cover;border-radius:10px;border:2px solid #dfe8e5}
.pd-thumb-x{display:flex;align-items:center;justify-content:center;background:#23363a;color:var(--mut);font-size:1.4rem}
.pd-rmain{display:flex;flex-direction:column;min-width:0}
.pd-rmain b{font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.pd-rmain span{color:var(--mut);font-size:.85rem}
.pd-err{color:#ff9a9a!important}
.pd-chip{justify-self:start;padding:.3rem .9rem;border-radius:999px;font-weight:600;font-size:.9rem}
.pd-chip.pd-ok{background:rgba(34,211,107,.16);border:1px solid var(--g);color:#46e88a}
.pd-chip.pd-bad{background:rgba(255,122,69,.15);border:1px solid var(--bad);color:#ffa273}
.pd-rconf{display:flex;align-items:center;gap:10px;font-weight:600}
.pd-bar{flex:1;height:8px;border-radius:99px;background:rgba(255,255,255,.12);overflow:hidden}
.pd-bar i{display:block;height:100%;border-radius:99px}
.st-key-dl button{border-radius:12px;border:1px solid var(--line);background:rgba(10,30,32,.7);color:var(--txt)}
.st-key-dl button:hover{border-color:var(--g);color:#fff}
.pd-empty{text-align:center;color:var(--mut);padding:2.2rem 0}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
h1, h2 = st.columns([5, 1], vertical_alignment="center")
with h1:
    st.markdown(
        f'<div class="pd-head">{LOGO}<h1>Plant <span>Disease</span> Prediction</h1></div>',
        unsafe_allow_html=True,
    )
with h2:
    with st.popover("ⓘ  About", key="about"):
        st.markdown(
            "**Plant Disease Prediction**\n\n"
            "Upload a close-up photo of a single leaf and the model will tell you whether "
            "the plant looks healthy or which disease it most likely has.\n\n"
            "It recognises **38 classes** across 14 crops (apple, tomato, potato, grape, corn and more), "
            "and works best on a clear, well-lit leaf photo. "
            "Treat results as guidance, not a diagnosis."
        )

model, class_names = load_model()

# ----------------------------------------------------------------------------
# Input panel
# ----------------------------------------------------------------------------
if "results" not in st.session_state:
    st.session_state.results = None

with st.container(key="panel_in"):
    mode = st.radio(
        "Mode",
        ["📄  Single File", "📚  Batch File"],
        horizontal=True,
        label_visibility="collapsed",
        key="mode",
    )
    is_batch = "Batch" in mode

    drop_text = "Drag & Drop images here" if is_batch else "Drag & Drop an image here"
    st.markdown(
        f"<style>.st-key-uploader{{--drop-text:'{drop_text}'}}</style>", unsafe_allow_html=True
    )

    with st.container(key="uploader"):
        files = st.file_uploader(
            "Upload",
            type=ALLOWED_TYPES,
            accept_multiple_files=is_batch,
            label_visibility="collapsed",
            key="up_batch" if is_batch else "up_single",
        )
    st.markdown(
        '<div class="pd-hint">JPG, PNG, WEBP, BMP or TIFF · one leaf per photo works best</div>',
        unsafe_allow_html=True,
    )

    with st.container(key="submit"):
        submitted = st.button("➤  Submit", key="submit_btn")

if submitted:
    uploads = files if is_batch else ([files] if files else [])
    if not uploads:
        st.warning("Choose at least one image first.")
    else:
        with st.spinner("Analysing leaf..."):
            st.session_state.results = {
                "batch": is_batch,
                "items": [predict(model, class_names, f) for f in uploads],
            }

# ----------------------------------------------------------------------------
# Result panel
# ----------------------------------------------------------------------------
res = st.session_state.results
with st.container(key="panel_out"):
    st.markdown('<div class="pd-ph"><i>🍃</i>Prediction Result</div>', unsafe_allow_html=True)

    if not res or res["batch"] != is_batch:
        st.markdown(
            '<div class="pd-empty">Upload a leaf photo and press Submit to see the result here.</div>',
            unsafe_allow_html=True,
        )
    elif not is_batch:
        r = res["items"][0]
        if r["ok"]:
            st.markdown(result_panel(r), unsafe_allow_html=True)
        else:
            st.error(r["error"])
    else:
        items = res["items"]
        okays = [r for r in items if r["ok"]]
        sick = sum(not r["healthy"] for r in okays)
        st.markdown(
            f'<div class="pd-hint" style="text-align:left;font-size:.95rem">'
            f"{len(items)} images analysed · {len(okays) - sick} healthy · {sick} with disease</div>",
            unsafe_allow_html=True,
        )
        st.markdown("".join(batch_row(r) for r in items), unsafe_allow_html=True)

        df = pd.DataFrame(
            [
                {
                    "filename": r["name"],
                    "plant": r.get("plant", ""),
                    "result": ("Healthy" if r["healthy"] else r["condition"]) if r["ok"] else "Failed",
                    "confidence_%": round(r["conf"], 2) if r["ok"] else None,
                }
                for r in items
            ]
        )
        with st.container(key="dl"):
            st.download_button(
                "Download results (CSV)",
                df.to_csv(index=False).encode(),
                file_name="plant_disease_results.csv",
                mime="text/csv",
            )