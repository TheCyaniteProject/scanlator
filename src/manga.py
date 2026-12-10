"""Text detection, Japanese OCR, and text removal for manga pages."""

import json
import os
import re
import shutil
import sys
import unicodedata
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

try:
    import cv2
    import numpy as np
    import onnxruntime as ort
    from PIL import Image
except ModuleNotFoundError as error:
    sys.exit(f"Missing Python dependency {error.name}. Install requirements.txt into the project environment.")

MODEL_DIR = Path(os.environ.get("SCANLATOR_MODELS", Path(__file__).resolve().parent.parent / ".models"))
DEVICE = "cuda" if os.environ.get("SCANLATOR_DEVICE") == "gpu" else "cpu"
DETECTOR = "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.2.1/comictextdetector.pt.onnx"
OCR = "https://huggingface.co/onnx-community/manga-ocr-base-ONNX/resolve/f9023406bb2f6b17df67bc4a327c56ecd20611f0/onnx"
FILES = {
    "detector.onnx": DETECTOR,
    "encoder_model.onnx": f"{OCR}/encoder_model.onnx",
    "decoder_model_quantized.onnx": f"{OCR}/decoder_model_quantized.onnx",
    "vocab.txt": "https://huggingface.co/kha-white/manga-ocr-base/resolve/main/vocab.txt",
}
if DEVICE == "cuda":
    FILES["decoder_model.onnx"] = f"{OCR}/decoder_model.onnx"
JAPANESE = re.compile(r"[ぁ-ヿ㐀-鿿]")
SIZE = 1024


def install_models():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        destination = MODEL_DIR / name
        if destination.is_file() and destination.stat().st_size:
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(dir=MODEL_DIR, delete=False) as stream:
                temporary = Path(stream.name)
                with urlopen(url, timeout=60) as response:
                    shutil.copyfileobj(response, stream)
            temporary.replace(destination)
        finally:
            if temporary:
                temporary.unlink(missing_ok=True)


def require_models():
    missing = [name for name in FILES if not (MODEL_DIR / name).is_file()]
    if missing:
        command = "npm run setup:translation"
        if DEVICE == "cuda":
            command += " -- --gpu"
        raise RuntimeError(f"Required model files are missing. Run {command}.")


def session(name):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    if DEVICE == "cuda":
        # The detector is released before OCR. The two OCR sessions share the
        # phase, so give each a smaller CUDA arena.
        providers.insert(0, ("CUDAExecutionProvider", {
            "gpu_mem_limit": (768 if name == "detector.onnx" else 512) * 1024**2,
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "cudnn_conv_use_max_workspace": "0",
        }))
    result = ort.InferenceSession(str(MODEL_DIR / name), options, providers=providers)
    if DEVICE == "cuda" and "CUDAExecutionProvider" not in result.get_providers():
        raise RuntimeError("ONNX Runtime could not initialize CUDA. Check CUDA and cuDNN, or select CPU.")
    return result


def detect_pass(image, detector, threshold):
    height, width = image.shape[:2]
    scale = SIZE / max(height, width)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    x, y = (SIZE - w) // 2, (SIZE - h) // 2
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    canvas[y:y+h, x:x+w] = cv2.resize(image, (w, h))
    data = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    detections, mask = detector.run(["blk", "seg"], {"images": data})
    rows = detections[0]
    scores = rows[:, 4] * np.max(rows[:, 5:], axis=1)
    candidates = rows[scores >= threshold]
    scores = scores[scores >= threshold]
    boxes = candidates[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), threshold, 0.35)
    regions = []
    for index in np.asarray(keep, dtype=int).ravel():
        left, top, bw, bh = boxes[index]
        x1, y1 = max(0, round((left-x)/scale)), max(0, round((top-y)/scale))
        x2, y2 = min(width, round((left+bw-x)/scale)), min(height, round((top+bh-y)/scale))
        if x2-x1 >= 9 and y2-y1 >= 9:
            regions.append((x1, y1, x2, y2))
    mask = cv2.resize(mask[0, 0, y:y+h, x:x+w], (width, height))
    return regions, mask


def overlaps(box, other, fraction=0.2):
    x1, y1, x2, y2 = box
    a1, b1, a2, b2 = other
    intersection = max(0, min(x2, a2)-max(x1, a1)) * max(0, min(y2, b2)-max(y1, b1))
    return intersection > fraction * min((x2-x1)*(y2-y1), (a2-a1)*(b2-b1))


def detect(image):
    detector = session("detector.onnx")
    boxes, mask = detect_pass(image, detector, 0.27)
    regions = []
    for box in sorted(boxes, key=lambda b: (b[2]-b[0])*(b[3]-b[1]), reverse=True):
        if not any(overlaps(box, other, 0.8) for other in regions):
            regions.append(box)
    height, width = image.shape[:2]
    if height < 1100 or height < width:
        return regions, mask
    # A second look at overlapping strips can recover small dialogue that the
    # full-page pass shrinks. Keep the original block whenever both passes see it.
    strip_height = round(height * 0.6)
    for offset in (0, height-strip_height):
        end = offset + strip_height
        boxes, scores = detect_pass(image[offset:end], detector, 0.45)
        for x1, y1, x2, y2 in boxes:
            if (offset and y1 < 12) or (end < height and y2 > strip_height-12):
                continue
            box = x1, y1+offset, x2, y2+offset
            if any(overlaps(box, other) for other in regions):
                continue
            if np.mean(scores[y1:y2, x1:x2] > 0.35) < 0.065:
                continue
            regions.append(box)
            area = mask[y1+offset:y2+offset, x1:x2]
            np.maximum(area, scores[y1:y2, x1:x2], out=area)
    return regions, mask


def split_tall_region(box, scores):
    x1, y1, x2, y2 = box
    w, h = x2-x1, y2-y1
    if h < 300 or h < 3.2*w:
        return [box]
    mask = scores[y1:y2, x1:x2] > 0.32
    gaps = np.flatnonzero(np.count_nonzero(mask, axis=1) <= 1)
    groups = np.split(gaps, np.where(np.diff(gaps) > 1)[0]+1)
    for gap in sorted(groups, key=len, reverse=True):
        if len(gap) < 4:
            break
        split = int(gap[len(gap)//2])
        if not h*0.2 < split < h*0.8:
            continue
        upper = np.nonzero(mask[:split])[1]
        lower = np.nonzero(mask[split:])[1]
        if not upper.size or not lower.size or abs(np.median(upper)-np.median(lower)) < 0.3*w:
            continue
        regions = []
        for ink, top, bottom in ((upper, y1, y1+split), (lower, y1+split, y2)):
            left = max(x1, x1 + round(np.quantile(ink, 0.05)) - 12)
            right = min(x2, x1 + round(np.quantile(ink, 0.95)) + 13)
            regions.append((left, top, right, bottom))
        return regions
    return [box]


class MangaOCR:
    def __init__(self):
        self.encoder = session("encoder_model.onnx")
        self.decoder = session("decoder_model.onnx" if DEVICE == "cuda" else "decoder_model_quantized.onnx")
        self.vocabulary = (MODEL_DIR / "vocab.txt").read_text(encoding="utf-8").splitlines()

    def read(self, crop):
        pixels = Image.fromarray(crop).convert("L").convert("RGB")
        pixels = np.asarray(pixels.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32)
        values = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None]) / 127.5 - 1
        hidden = self.encoder.run(None, {"pixel_values": values})[0]
        ids = [2]  # the model's [CLS] decoder start token
        for _ in range(96):
            result = self.decoder.run(None, {
                "input_ids": np.array([ids], np.int64), "encoder_hidden_states": hidden
            })[0]
            token = int(np.argmax(result[0, -1]))
            if token in (0, 3) or (len(ids) >= 5 and all(t == token for t in ids[-4:])):
                break
            ids.append(token)
        tokens = (self.vocabulary[i] for i in ids[1:] if i < len(self.vocabulary))
        text = "".join(token.removeprefix("##") for token in tokens if not token.startswith("["))
        return unicodedata.normalize("NFKC", text).strip()


class Balloons:
    def __init__(self, gray, kernel=None):
        if kernel is None:
            kernel = np.ones((3, 3), np.uint8)
        light = cv2.morphologyEx((gray >= 218).astype(np.uint8), cv2.MORPH_OPEN, kernel)
        _, self.labels, self.stats, _ = cv2.connectedComponentsWithStats(light, connectivity=4)

    def around(self, box, text_scores, width_ratio=4.5):
        x1, y1, x2, y2 = box
        w, h = x2-x1, y2-y1
        patch = self.labels[y1:y2, x1:x2]
        ids, counts = np.unique(patch, return_counts=True)
        for i in np.argsort(counts)[::-1]:
            label = ids[i]
            if label == 0:
                continue
            x, y, bw, bh, area = self.stats[label]
            if counts[i] < w*h*0.13 or bw < w*0.7 or bh < h*0.7 or area > 14*w*h:
                continue
            if area < 0.28*bw*bh or bw > width_ratio*w+45 or bh > 4.5*h+45:
                continue
            component = (self.labels[y:y+bh, x:x+bw] == label).astype(np.uint8)
            contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            filled = cv2.drawContours(np.zeros_like(component), contours, -1, 1, cv2.FILLED)
            left, top = max(x, x1), max(y, y1)
            right, bottom = min(x+bw, x2), min(y+bh, y2)
            inside = filled[top-y:bottom-y, left-x:right-x]
            ink = text_scores[y1:y2, x1:x2]
            ink_inside = ink[top-y1:bottom-y1, left-x1:right-x1]
            if inside.sum() < w*h*0.45 or (inside * ink_inside).sum() < ink.sum()*0.70:
                continue
            return (x, y), component, filled
        return None


def label_box(balloon, box):
    x1, y1, x2, y2 = box
    if balloon is None:
        return box
    (x, y), _, filled = balloon
    interior = cv2.erode(filled, np.ones((9, 9), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    height, width = interior.shape
    center_x = min(width-1, max(0, (x1+x2)//2-x))
    center_y = min(height-1, max(0, (y1+y2)//2-y))
    best, best_score = box, 0
    # Fit a horizontal label inside the bubble's contour, near the original dialogue.
    for cy in range(max(0, center_y-height//6), min(height, center_y+height//6+1), 4):
        for half in range(6, min(cy, height-cy-1, width//2)+1, 4):
            row = np.all(interior[cy-half:cy+half+1], axis=0)
            if not row[center_x]:
                continue
            before = np.flatnonzero(~row[:center_x])
            after = np.flatnonzero(~row[center_x:])
            left = int(before[-1])+1 if before.size else 0
            right = center_x+int(after[0]) if after.size else width
            w, h = right-left, 2*half+1
            if w < 9:
                continue
            score = w*h * min(1, w/h) / (1+abs(cy-center_y)/height)
            if score > best_score:
                best, best_score = (x+left, y+cy-half, x+right, y+cy+half+1), score
    return best


def has_english(text):
    return bool(re.search(r"[A-Za-z]", text) and not JAPANESE.search(text))


def recognize_region(recognizer, image, box):
    x1, y1, x2, y2 = box
    padding = min(8, max(2, round(min(x2-x1, y2-y1) * 0.07)))
    crop = image[max(0, y1-padding):y2+padding, max(0, x1-padding):x2+padding]
    original = recognizer.read(crop)
    if JAPANESE.search(original) or any(character.isalnum() for character in original):
        return original

    # A tightly framed horizontal line can read as punctuation alone.
    pad = max(12, padding + 4)
    original = recognizer.read(image[max(0, y1-pad):y2+pad, max(0, x1-pad):x2+pad])
    if JAPANESE.search(original):
        return original

    # Long ellipses can drown out the words in a narrow dialogue block.
    gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY)
    _, ids, stats, _ = cv2.connectedComponentsWithStats((gray < 160).astype(np.uint8))
    glyphs = np.flatnonzero((np.max(stats[1:, 2:4], axis=1) >= 8) & (stats[1:, 4] >= 12)) + 1
    if glyphs.size < 2 or len(stats) - 1 - glyphs.size < 3:
        return original
    return recognizer.read(np.where(np.isin(ids, glyphs), gray, 255).astype(np.uint8))


def read_page(image, state_file):
    detected, scores = detect(image)
    balloons = None
    boxes = []
    for region in detected:
        parts = split_tall_region(region, scores)
        if len(parts) == 2:
            if balloons is None:
                balloons = Balloons(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
            first, second = (balloons.around(part, scores) for part in parts)
            if first is not None and second is not None and first[0] == second[0] and first[1].shape == second[1].shape:
                parts = [region]
        boxes.extend(parts)
    recognized = []
    if boxes:
        recognizer = MangaOCR()
    for box in boxes:
        original = recognize_region(recognizer, image, box)
        if JAPANESE.search(original):
            recognized.append((box, original))
    # Approximate manga reading order by horizontal bands, right to left.
    band = max(1, image.shape[0] // 8)
    recognized.sort(key=lambda item: (item[0][1] // band, -item[0][0], item[0][1]))
    if recognized:
        boxes = np.array([box for box, _ in recognized], dtype=np.int32)
        np.savez(state_file, image=image, scores=scores, boxes=boxes)
    return [original for _, original in recognized]


def draw_page(state_file, output, translations):
    with np.load(state_file) as state:
        image, scores, boxes = state["image"], state["scores"], state["boxes"]
    translated = [(box, text) for box, text in zip(boxes, translations) if has_english(text)]
    if not translated:
        return []
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    balloons = Balloons(gray)
    separated_balloons = None
    labels = []
    inpaint = np.zeros_like(gray)
    cleaned = image.copy()
    for box, text in translated:
        x1, y1, x2, y2 = box
        balloon = balloons.around(box, scores)
        if balloon is None and y2-y1 > 2*(x2-x1):
            # Break thin connections to nearby artwork before falling back to the text box.
            if separated_balloons is None:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                separated_balloons = Balloons(gray, kernel)
            balloon = separated_balloons.around(box, scores, width_ratio=6)
        bounds = label_box(balloon, box)
        margin = 14 if balloon is not None else 3
        x, y = max(0, x1-margin), max(0, y1-margin)
        r, b = min(gray.shape[1], x2+margin), min(gray.shape[0], y2+margin)
        mask = (scores[y:b, x:r] > 0.28).astype(np.uint8)
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
        if not mask.any():
            continue
        if balloon is not None:
            (bx, by), component, filled = balloon
            # Limit cleanup to the bubble's interior and sample its actual paper color.
            interior = np.zeros_like(mask)
            left, top = max(x, bx), max(y, by)
            right, bottom = min(r, bx+filled.shape[1]), min(b, by+filled.shape[0])
            safe = cv2.erode(filled, np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
            interior[top-y:bottom-y, left-x:right-x] = safe[top-by:bottom-by, left-bx:right-bx]
            color = np.median(image[by:by+filled.shape[0], bx:bx+filled.shape[1]][component > 0], axis=0)
            # Collect dark fragments inside the same bubble even when the
            # segmentation head only marked part of a heavy glyph.
            nearby = cv2.dilate(mask, np.ones((13, 13), np.uint8))
            dark = (gray[y:b, x:r] < max(0, color.min()-28)).astype(np.uint8)
            cleaned[y:b, x:r][((mask | (nearby & dark)) & interior) != 0] = color.astype(np.uint8)
        else:
            inpaint[y:b, x:r] |= mask * 255
        labels.append({"box": [int(value) for value in bounds], "english": text, "outlined": balloon is None})
    if inpaint.any():
        cleaned = cv2.inpaint(cleaned, inpaint, 3, cv2.INPAINT_TELEA)
    Image.fromarray(cleaned).save(output)
    return labels


def main():
    cv2.setNumThreads(2)
    if "--install" in sys.argv:
        install_models()
        print("Manga detection and OCR models installed.")
        return
    require_models()
    if DEVICE == "cuda" and sys.argv[1] != "--draw":
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("GPU mode needs onnxruntime-gpu. See the GPU setup in README.md.")
        ort.preload_dlls()
    if sys.argv[1] == "--check":
        if DEVICE == "cuda":
            session("detector.onnx")
        print("Local OCR is ready.")
    elif sys.argv[1] == "--read":
        encoded = np.frombuffer(sys.stdin.buffer.read(), dtype=np.uint8)
        image = cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        print(json.dumps(read_page(image, sys.argv[2])))
    elif sys.argv[1] == "--draw":
        print(json.dumps(draw_page(sys.argv[2], sys.argv[3], json.load(sys.stdin))))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.exit(f"Manga processing failed ({type(error).__name__}): {error}")
