"""SAM3 클릭/박스 prompt 라벨링 UI (streamlit).

사용법:
  source /home/kyle/venv/store_play/bin/activate
  cd /home/kyle/omx_store_play
  QT_QPA_PLATFORM=offscreen streamlit run scripts/labelpro_sam3.py

기능:
  - 좌측 사이드바에서 이미지 선택 (5 task 필터 가능)
  - 캔버스에서 박스 그리기(권장) 또는 점 클릭
  - "Run SAM3" 버튼 → SAM3가 mask + bbox 자동 추출
  - 클래스 선택 (1-5 단축) 후 "Save Box" → YOLO .txt 추가
  - "Save & Next" → 자동으로 다음 이미지
  - 기존 박스도 캔버스에 미리 그려져 있음

저장: YOLO 포맷, datasets/labeling/yolo_v1/labels/<stem>.txt
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import base64
import io

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

# streamlit 1.30+ 에서 image_to_url 제거됨 — streamlit-drawable-canvas 호환용 monkey patch
import streamlit.elements.image as _st_image
if not hasattr(_st_image, "image_to_url"):
    def _image_to_url(image, width=None, clamp=False, channels="RGB",
                      output_format="auto", image_id="", allow_emoji=False):
        if isinstance(image, str):
            return image
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        return f"data:image/png;base64,{b64}"
    _st_image.image_to_url = _image_to_url

from streamlit_drawable_canvas import st_canvas  # noqa: E402

# ────────────────────────────────────────────────────────────────────
# 설정
# ────────────────────────────────────────────────────────────────────
CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple", "bell_button", "plate"]
CLASS_COLORS = {
    "strawberry": "#e63946",
    "broccoli": "#2a9d8f",
    "grape": "#7209b7",
    "kiwi": "#90be6d",
    "pineapple": "#f9c74f",
    "bell_button": "#1d4ed8",
    "plate": "#9ca3af",
}
TASK_FILTERS = ["all", "strawberry", "broccoli", "grape", "kiwi", "pineapple", "bell_button", "plate"]
# 디렉토리는 UI 사이드바에서 동적으로 변경 가능 (기본값 = plate_v1)
# 사이드바의 "데이터 디렉토리" text_input에 라벨링 디렉토리 경로를 입력하면 IMAGES_DIR / LABELS_DIR 갱신.
DEFAULT_DATA_ROOT = "/home/kyle/omx_store_play/datasets/labeling/plate_v1"
DATA_ROOT_PRESETS = [
    "/home/kyle/omx_store_play/datasets/labeling/plate_v1",
    "/home/kyle/omx_store_play/datasets/labeling/yolo_wrist_r6_v1",
    "/home/kyle/omx_store_play/datasets/labeling/yolo_wrist_r6_v2",
    "/home/kyle/omx_store_play/datasets/labeling/yolo_wrist_r6_bell_v2",
    "/home/kyle/omx_store_play/datasets/labeling/yolo_v1",
]
SAM3_WEIGHTS = "/home/kyle/omx_store_play/SAM3/sam3/sam3.pt"

# ────────────────────────────────────────────────────────────────────
# YOLO I/O
# ────────────────────────────────────────────────────────────────────
def read_yolo(p: Path, W: int, H: int):
    out = []
    if not p.exists():
        return out
    for ln in p.read_text().splitlines():
        parts = ln.strip().split()
        if len(parts) != 5:
            continue
        cls, cx, cy, w, h = parts
        cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
        out.append({"class": int(cls), "x1": cx - w/2, "y1": cy - h/2,
                    "x2": cx + w/2, "y2": cy + h/2})
    return out


def write_yolo(p: Path, boxes, W: int, H: int):
    lines = []
    for b in boxes:
        cx = (b["x1"] + b["x2"]) / 2 / W
        cy = (b["y1"] + b["y2"]) / 2 / H
        w = (b["x2"] - b["x1"]) / W
        h = (b["y2"] - b["y1"]) / H
        lines.append(f"{b['class']} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    p.write_text("\n".join(lines))


# ────────────────────────────────────────────────────────────────────
# SAM3 (캐싱)
# ────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_sam3():
    from ultralytics.models.sam import SAM3SemanticPredictor
    # ACT 학습이 GPU 점유 중일 때 SAM3_DEVICE=cpu 로 우회 가능 (half=False 필수, CPU는 fp16 미지원)
    device = os.environ.get("SAM3_DEVICE", "cuda")
    use_half = device != "cpu"
    overrides = dict(conf=0.25, task="segment", mode="predict",
                     model=SAM3_WEIGHTS, half=use_half, device=device,
                     save=False, verbose=False)
    return SAM3SemanticPredictor(overrides=overrides)


def class_to_sam3_text(cname: str) -> str:
    """클래스 식별자(underscore) → SAM3에 줄 자연어 prompt.
    예: 'bell_button' → 'bell button'.
    """
    return cname.replace("_", " ")


def run_sam3_with_bbox(predictor, img_path: str, bbox_xyxy: list[float]):
    """단일 박스 prompt → SAM3 결과 박스 + score 리스트."""
    predictor.set_image(img_path)
    results = predictor(bboxes=[list(bbox_xyxy)])
    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return []
    boxes = r.boxes.xyxy.cpu().numpy().tolist()
    scores = r.boxes.conf.cpu().numpy().tolist()
    return list(zip(boxes, scores))


def run_sam3_with_bbox_text(predictor, img_path: str, bbox_xyxy: list[float], cls_text: str):
    """박스 + 텍스트 결합 prompt → SAM3가 텍스트 의미와 박스 위치를 함께 사용.
    biology 객체(과일)는 텍스트가 의미 강화, 일반 객체(bell button)는 박스가 위치 강화.
    """
    predictor.set_image(img_path)
    results = predictor(bboxes=[list(bbox_xyxy)], text=[cls_text])
    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return []
    boxes = r.boxes.xyxy.cpu().numpy().tolist()
    scores = r.boxes.conf.cpu().numpy().tolist()
    return list(zip(boxes, scores))


def run_sam3_with_text(predictor, img_path: str, text_classes: list[str]):
    predictor.set_image(img_path)
    # 자연어 변환 후 SAM3에 전달 (underscore → space)
    text_natural = [class_to_sam3_text(c) for c in text_classes]
    results = predictor(text=text_natural)
    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return [], [], []
    boxes = r.boxes.xyxy.cpu().numpy().tolist()
    scores = r.boxes.conf.cpu().numpy().tolist()
    cls_ids = r.boxes.cls.cpu().numpy().astype(int).tolist()
    return boxes, scores, cls_ids


# ────────────────────────────────────────────────────────────────────
# 캔버스 helpers
# ────────────────────────────────────────────────────────────────────
def overlay_boxes(pil: Image.Image, boxes: list[dict]) -> Image.Image:
    img = pil.copy()
    draw = ImageDraw.Draw(img)
    for b in boxes:
        cname = CLASSES[b["class"]] if 0 <= b["class"] < len(CLASSES) else "?"
        color = CLASS_COLORS.get(cname, "yellow")
        draw.rectangle([b["x1"], b["y1"], b["x2"], b["y2"]], outline=color, width=3)
        draw.text((b["x1"] + 2, b["y1"] + 2), cname, fill=color)
    return img


def canvas_to_xyxy(obj: dict, scale: float):
    """fabric.js rect object → xyxy in original image coords."""
    x = obj["left"] * scale
    y = obj["top"] * scale
    w = obj["width"] * obj.get("scaleX", 1) * scale
    h = obj["height"] * obj.get("scaleY", 1) * scale
    return [x, y, x + w, y + h]


# ────────────────────────────────────────────────────────────────────
# Streamlit App
# ────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="SAM3 LabelPro", layout="wide")
st.title("🍓 SAM3 클릭/박스 라벨링")

with st.sidebar:
    st.subheader("📂 데이터 디렉토리")
    preset = st.selectbox("프리셋", ["(직접 입력)"] + DATA_ROOT_PRESETS, index=1)
    if preset == "(직접 입력)":
        data_root_str = st.text_input("디렉토리 경로", value=st.session_state.get("data_root", DEFAULT_DATA_ROOT))
    else:
        data_root_str = preset
    if data_root_str != st.session_state.get("data_root"):
        st.session_state.data_root = data_root_str
        st.session_state.idx = 0  # 디렉토리 바뀌면 idx 초기화
        st.session_state.pop("sam_proposals", None)
    DATA_ROOT = Path(data_root_str)
    IMAGES_DIR = DATA_ROOT / "images"
    LABELS_DIR = DATA_ROOT / "labels"
    if not IMAGES_DIR.is_dir():
        st.error(f"디렉토리 없음: {IMAGES_DIR}")
        st.stop()
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    st.caption(f"images: `{IMAGES_DIR}`")
    st.divider()

# 이미지 리스트
all_imgs = sorted(IMAGES_DIR.glob("*.jpg"))

with st.sidebar:
    st.subheader("Navigation")
    task_filter = st.selectbox("Task filter", TASK_FILTERS, index=0)
    if task_filter == "all":
        imgs = all_imgs
    else:
        imgs = [p for p in all_imgs if p.name.startswith(f"{task_filter}_")]
    st.caption(f"Images: {len(imgs)}")

    if "idx" not in st.session_state:
        st.session_state.idx = 0
    if st.session_state.idx >= len(imgs):
        st.session_state.idx = 0

    cols = st.columns(2)
    if cols[0].button("⬅ Prev"):
        st.session_state.idx = max(0, st.session_state.idx - 1)
        st.session_state.pop("sam_proposals", None)
    if cols[1].button("Next ➡"):
        st.session_state.idx = min(len(imgs) - 1, st.session_state.idx + 1)
        st.session_state.pop("sam_proposals", None)

    jump = st.number_input("Jump to index", 0, max(0, len(imgs) - 1),
                           value=st.session_state.idx, step=1)
    if jump != st.session_state.idx:
        st.session_state.idx = int(jump)
        st.session_state.pop("sam_proposals", None)

    st.divider()
    st.subheader("Class (저장 시 적용)")
    cls_idx = st.radio(
        "select class", list(range(len(CLASSES))),
        format_func=lambda i: f"{i+1}. {CLASSES[i]}",
        index=2 if task_filter == "grape" else 0,
        key="sel_class",
    )

    st.divider()
    st.subheader("SAM3 mode")
    sam3_mode = st.radio(
        "mode",
        [
            "box+text (drag box + 현재 class 텍스트 결합) ⭐",
            "box prompt (drag box only)",
            "text auto (모든 클래스 detect)",
        ],
        index=0,
    )

# 현재 이미지
if not imgs:
    st.error("No images.")
    st.stop()

img_path = imgs[st.session_state.idx]
lbl_path = LABELS_DIR / f"{img_path.stem}.txt"
pil = Image.open(img_path).convert("RGB")
W, H = pil.size

st.markdown(f"### `{img_path.name}` — `{st.session_state.idx + 1} / {len(imgs)}`")

# 기존 박스
existing = read_yolo(lbl_path, W, H)

# 캔버스: 원본 크기로. resize는 streamlit 측에서.
display_W = 800
scale = W / display_W

# 기존 박스를 background로 그린 이미지
bg_with_boxes = overlay_boxes(pil, existing)
bg_resized = bg_with_boxes.resize((display_W, int(H / scale)))

col_canvas, col_info = st.columns([3, 1])

with col_canvas:
    st.caption("🖱 캔버스에 박스를 드래그(또는 단일점 클릭)하여 SAM3에 prompt를 줍니다.")
    drawing_mode = "point" if sam3_mode.startswith("text auto") else "rect"
    canvas_result = st_canvas(
        fill_color="rgba(0, 200, 255, 0.15)",
        stroke_width=2,
        stroke_color="#00c8ff",
        background_image=bg_resized,
        update_streamlit=True,
        height=int(H / scale),
        width=display_W,
        drawing_mode=drawing_mode,
        key=f"canvas_{img_path.name}_{drawing_mode}",
    )

with col_info:
    st.subheader("Existing boxes")
    if not existing:
        st.write("_(none)_")
    for i, b in enumerate(existing):
        cname = CLASSES[b["class"]] if 0 <= b["class"] < len(CLASSES) else "?"
        cols = st.columns([3, 1])
        cols[0].markdown(f"`{i}` **{cname}**")
        if cols[1].button("🗑", key=f"del_{img_path.name}_{i}"):
            existing.pop(i)
            write_yolo(lbl_path, existing, W, H)
            st.rerun()

st.divider()

# Action 버튼
action_cols = st.columns([1, 1, 1, 1, 2])

if action_cols[0].button("▶ Run SAM3"):
    proposals = []
    if sam3_mode.startswith("box+text"):
        if canvas_result.json_data is None or len(canvas_result.json_data.get("objects", [])) == 0:
            st.warning("캔버스에 박스를 먼저 그리세요.")
        else:
            sam = load_sam3()
            cls_text = class_to_sam3_text(CLASSES[cls_idx])
            for obj in canvas_result.json_data["objects"]:
                if obj.get("type") != "rect":
                    continue
                bbox = canvas_to_xyxy(obj, scale)
                proposals += run_sam3_with_bbox_text(sam, str(img_path), bbox, cls_text)
            st.session_state.sam_proposals = proposals
            st.success(f"SAM3 box+text='{cls_text}' returned {len(proposals)} box(es).")
    elif sam3_mode.startswith("box prompt"):
        if canvas_result.json_data is None or len(canvas_result.json_data.get("objects", [])) == 0:
            st.warning("캔버스에 박스를 먼저 그리세요.")
        else:
            sam = load_sam3()
            for obj in canvas_result.json_data["objects"]:
                if obj.get("type") != "rect":
                    continue
                bbox = canvas_to_xyxy(obj, scale)
                proposals += run_sam3_with_bbox(sam, str(img_path), bbox)
            st.session_state.sam_proposals = proposals
            st.success(f"SAM3 returned {len(proposals)} box(es).")
    else:
        sam = load_sam3()
        boxes, scores, cls_ids = run_sam3_with_text(sam, str(img_path), CLASSES)
        st.session_state.sam_proposals = [(b, s, c) for b, s, c in zip(boxes, scores, cls_ids)]
        st.success(f"SAM3 text-mode returned {len(boxes)} box(es).")

if action_cols[1].button("➕ Save all proposals (current class)"):
    if "sam_proposals" not in st.session_state:
        st.warning("Run SAM3 먼저.")
    else:
        added = 0
        for p in st.session_state.sam_proposals:
            if len(p) == 2:
                box, sc = p
                use_cls = cls_idx
            else:
                box, sc, c = p
                use_cls = int(c) if 0 <= int(c) < len(CLASSES) else cls_idx
            existing.append({"class": use_cls, "x1": box[0], "y1": box[1],
                             "x2": box[2], "y2": box[3]})
            added += 1
        write_yolo(lbl_path, existing, W, H)
        st.session_state.pop("sam_proposals", None)
        st.success(f"Added {added} boxes → {lbl_path.name}")
        st.rerun()

if action_cols[2].button("➕ Save user box only (no SAM3)"):
    if canvas_result.json_data is None or len(canvas_result.json_data.get("objects", [])) == 0:
        st.warning("캔버스에 박스를 그리세요.")
    else:
        added = 0
        for obj in canvas_result.json_data["objects"]:
            if obj.get("type") != "rect":
                continue
            box = canvas_to_xyxy(obj, scale)
            existing.append({"class": cls_idx, "x1": box[0], "y1": box[1],
                             "x2": box[2], "y2": box[3]})
            added += 1
        write_yolo(lbl_path, existing, W, H)
        st.success(f"Added {added} user boxes")
        st.rerun()

if action_cols[3].button("🧹 Clear current label file"):
    write_yolo(lbl_path, [], W, H)
    st.success("Cleared.")
    st.rerun()

if action_cols[4].button("✅ Save & Next ➡"):
    st.session_state.idx = min(len(imgs) - 1, st.session_state.idx + 1)
    st.session_state.pop("sam_proposals", None)
    st.rerun()

# SAM3 proposals 미리보기
if "sam_proposals" in st.session_state and st.session_state.sam_proposals:
    st.divider()
    st.subheader(f"SAM3 proposals ({len(st.session_state.sam_proposals)})")
    preview = pil.copy()
    draw = ImageDraw.Draw(preview)
    for p in st.session_state.sam_proposals:
        # tuple 크기로 모드 판별 (mode 변경 후 session_state 잔존 케이스 방어)
        if len(p) == 2:
            box, sc = p
            label = f"{sc:.2f}"
        else:
            box, sc, c = p
            label = f"{CLASSES[c]}:{sc:.2f}" if 0 <= c < len(CLASSES) else f"{c}:{sc:.2f}"
        draw.rectangle(box, outline="#7209b7", width=3)
        draw.text((box[0] + 2, max(box[1] - 12, 0)), label, fill="#7209b7")
    st.image(preview, width=display_W)
