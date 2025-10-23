import cv2
from pathlib import Path
from paddleocr import PaddleOCR

# configuration
project_root = Path(__file__).resolve().parent

images_good_dir = project_root / "data/interim/cleaned/compliant"
images_bad_dir  = project_root / "data/interim/cleaned/non_compliant"
labels_good_dir = project_root / "data/labels/good"
labels_bad_dir = project_root / "data/labels/bad"

class_id = 0

# Heuristics
WORD_GAP_TOL_FRAC = 0.04
MIN_VERTICAL_VOV = 0.35
LINE_GAP_TOL_FRAC = 0.03
STACK_X_OVERLAP_MIN = 0.35
TOP_BAND_FRAC = 0.40
MIN_WIDTH_FRAC = 0.30

USE_ROI_TOP_FRACTION = 0.55
MAX_WORKING_WIDTH = 1600


ocr = PaddleOCR(
    lang="en",
    use_textline_orientation=True
)

def find_images(root: Path):
    return sorted([p for p in root.rglob("*")])


def imread_rgb(path: Path):
    im = cv2.imread(str(path))
    if im is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def resize_keep_aspect(W, H, max_w=None):
    if not max_w or W <= max_w:
        return 1.0
    sf = max_w / float(W)
    return sf


def top_roi_crop(im_rgb, roi_frac=None):
    H, W = im_rgb.shape[:2]
    if not roi_frac or roi_frac >= 1.0:
        return im_rgb, (0, 0), 1.0
    roi_h = int(H * roi_frac)
    crop = im_rgb[:roi_h, :, :]
    return crop, (0, 0), 1.0


def map_poly_back(poly, x_off, y_off, inv_scale):
    return [(x * inv_scale + x_off, y * inv_scale + y_off) for (x, y) in poly]


def get_word_polys_fast(image_path: Path):
    img_rgb = imread_rgb(image_path)
    H, W = img_rgb.shape[:2]

    sf = resize_keep_aspect(W, H, MAX_WORKING_WIDTH)
    if sf != 1.0:
        img_small = cv2.resize(img_rgb, (int(W * sf), int(H * sf)), interpolation=cv2.INTER_AREA)
    else:
        img_small = img_rgb.copy()

    roi_img, (x_off, y_off), _ = top_roi_crop(img_small, USE_ROI_TOP_FRACTION)
    h2, w2 = roi_img.shape[:2]

    result = ocr.predict(roi_img)
    polys = []
    if result and isinstance(result, list) and len(result) > 0:
        first = result[0]
        raw = first.get("dt_polys") or first.get("boxes") or []
        inv_scale = 1.0 / sf
        for poly in raw:
            poly_f = [(float(x), float(y)) for (x, y) in poly]
            poly_back = map_poly_back(poly_f, x_off=0, y_off=0,
                                      inv_scale=inv_scale)
            polys.append(poly_back)

    return polys, (W, H), img_rgb

if "poly_to_aabb" not in globals():
    def poly_to_aabb(poly):
        xs = [float(x) for x, y in poly]
        ys = [float(y) for x, y in poly]
        return [min(xs), min(ys), max(xs), max(ys)]
if "aabb_width" not in globals():
    def aabb_width(b):  return b[2] - b[0]
if "aabb_height" not in globals():
    def aabb_height(b): return b[3] - b[1]
if "union_aabb" not in globals():
    def union_aabb(a, b):
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]

def try_stack_lines(a, b, line_gap_tol_px, x_overlap_min=STACK_X_OVERLAP_MIN):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    overlap_x = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    min_width = min(aabb_width(a), aabb_width(b)) + 1e-6
    x_overlap_ratio = overlap_x / min_width
    vgap = max(0.0, by0 - ay1, ay0 - by1)
    if x_overlap_ratio >= x_overlap_min and vgap <= line_gap_tol_px:
        return union_aabb(a, b)
    return None


def cluster_lines_into_blocks(lines, W, H, line_gap_tol_frac=LINE_GAP_TOL_FRAC):
    if not lines:
        return []
    lines = sorted(lines, key=lambda b: (b[1], b[0]))
    line_gap_tol_px = line_gap_tol_frac * H

    blocks = []
    for b in lines:
        placed = False
        for i in range(len(blocks)):
            m = try_stack_lines(blocks[i], b, line_gap_tol_px)
            if m is not None:
                blocks[i] = m
                placed = True
                break
        if not placed:
            blocks.append(b)

    changed = True
    while changed:
        changed = False
        new_blocks = []
        for b in blocks:
            merged_any = False
            for j in range(len(new_blocks)):
                m2 = try_stack_lines(new_blocks[j], b, line_gap_tol_px)
                if m2 is not None:
                    new_blocks[j] = m2
                    merged_any = True
                    changed = True
                    break
            if not merged_any:
                new_blocks.append(b)
        blocks = new_blocks

    blocks.sort(key=lambda b: (b[1], b[0]))
    return blocks

def pick_title_block(blocks, W, H,
                     top_band=TOP_BAND_FRAC,
                     min_width_frac=MIN_WIDTH_FRAC):
    if not blocks:
        return None
    cands = []
    for b in blocks:
        x0, y0, x1, y1 = b
        w_frac = (x1 - x0) / W
        y_top_frac = y0 / H
        if y_top_frac <= top_band and w_frac >= min_width_frac:
            height_penalty = min(0.25, (y1 - y0) / H)
            score = (1.0 - y_top_frac) + w_frac - height_penalty
            cands.append((score, b))
    if not cands:
        blocks_sorted = sorted(blocks, key=lambda bb: (bb[1], -(bb[2] - bb[0])))
        return blocks_sorted[0]
    cands.sort(key=lambda t: -t[0])
    return cands[0][1]

if "aabb_to_yolo" not in globals():
    def aabb_to_yolo(b, W, H):
        x0, y0, x1, y1 = b
        xc = (x0 + x1) / 2.0 / W
        yc = (y0 + y1) / 2.0 / H
        w  = (x1 - x0) / float(W)
        h  = (y1 - y0) / float(H)
        return xc, yc, w, h

good_imgs = list(images_good_dir.rglob("*.png"))
bad_imgs  = list(images_bad_dir.rglob("*.png"))
all_imgs  = good_imgs + bad_imgs

for i, img_path in enumerate(all_imgs, 1):
    polys, (W, H), _ = get_word_polys_fast(img_path)
    line_boxes = [poly_to_aabb(p) for p in polys]
    line_boxes.sort(key=lambda bb: (bb[1], bb[0]))
    blocks = cluster_lines_into_blocks(line_boxes, W, H)
    title_blk = pick_title_block(blocks, W, H)
    print(
        f"[{i}/{len(all_imgs)}] {img_path.name}: polys={len(polys)}, blocks={len(blocks)}, title={'yes' if title_blk else 'no'}")

    labels_dir = labels_good_dir if str(img_path).startswith(str(images_good_dir)) else labels_bad_dir
    label_path = labels_dir / f"{img_path.stem}.txt"

    if title_blk is not None:
        xc, yc, w, h = aabb_to_yolo(title_blk, W, H)
        with open(label_path, "w", encoding="utf-8") as f:
            f.write(f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
    else:
        open(label_path, "w", encoding="utf-8").close()