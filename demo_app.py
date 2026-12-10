"""Facade crack inspection - single-file demo app.   GENERATED FILE, DO NOT EDIT.

Built from demo_cell_src.py (model, inference, measurement) and app_ui_src.py (the page),
so the measurement rules and the slides cannot drift apart.

Run:
    python3 demo_app.py --port 7860        # http://127.0.0.1:7860
    python3 demo_app.py --share            # ask Gradio for a public link
    python3 demo_app.py --batch photo.jpg  # no browser: writes demo_result.png
"""
from pathlib import Path

import numpy as np
import cv2

# ---------------------------------------------------------------- thresholds
MM_PER_PX = 0.5                      # demonstration scale: 0.5 mm per pixel
CLASS_NAMES = ("hairline", "medium", "wide")
HAIRLINE_MAX_MM = 0.3                # < 0.30 mm            -> hairline
MEDIUM_MAX_MM = 1.0                  # 0.30-1.00 mm         -> medium, > 1.0 mm -> wide
PRIORITY_LONG_MM = 500.0             # "wide or L > 500 mm -> inspect within 30 days"
BIAS_PX = 1.9                        # synthetic calibration: 2 x dt reads this high


def severity_class(width_mm):
    """Rule-based severity class from the estimated crack width in millimetres."""
    if width_mm < HAIRLINE_MAX_MM:
        return CLASS_NAMES[0]
    if width_mm <= MEDIUM_MAX_MM:
        return CLASS_NAMES[1]
    return CLASS_NAMES[2]


def priority_action(width_mm, length_mm):
    """Slide rule chain: wide, or longer than 500 mm, gets a 30-day inspection."""
    if severity_class(width_mm) == CLASS_NAMES[2] or length_mm > PRIORITY_LONG_MM:
        return "inspect within 30 days"
    return "scheduled inspection"


# ---------------------------------------------------------------- measurement
def _skeletonize(mask, max_iter=None):
    """Zhang-Suen thinning, pure OpenCV (no scikit-image).

    The mask must have a background margin around it, otherwise a fully filled
    array never erodes; the iteration cap is a second safety net.
    """
    img = (np.asarray(mask) > 0).astype(np.uint8)
    skel = np.zeros_like(img)
    cap = max_iter or (int(max(img.shape[:2])) + 4)
    for _ in range(cap):
        eroded = cv2.erode(img, np.ones((3, 3), np.uint8))
        temp = cv2.dilate(eroded, np.ones((3, 3), np.uint8))
        temp = cv2.subtract(img, temp)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded
        if cv2.countNonZero(img) == 0:
            break
    return skel


def _component_width_px(comp):
    """Width in px = 2 x mean distance transform sampled on the crack skeleton.

    2 x dt is the local thickness (radius to both boundaries); sampling it on the
    centreline avoids the underestimate you get when the average is taken over
    the whole filled area (edge pixels are only 1 px from the boundary).
    """
    comp = np.pad(comp, 1, mode="constant")            # thinning needs a margin
    skel = _skeletonize(comp)
    dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
    ys, xs = np.nonzero(skel)
    vals = dist[ys, xs]
    vals = vals[vals > 0]
    if vals.size == 0:                                  # degenerate blob
        vals = dist[comp > 0]
    return float(2.0 * vals.mean()) if vals.size else 0.0


def measure_mask(mask, mm_per_px=MM_PER_PX, min_area_px=60, top=5):
    """Measure every crack in a binary mask.

    width  = 2 x mean(distance transform) along the crack skeleton            [px]
    length = area / width                                                     [px]

    Returns (rows, summary): per-crack dicts sorted by length (longest first, at
    most ``top`` rows) plus the totals.
    """
    mask = (np.asarray(mask) > 0).astype(np.uint8)
    h, w = mask.shape[:2]
    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    rows = []
    for i in range(1, n_lab):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        x0, y0 = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
        x1 = x0 + int(stats[i, cv2.CC_STAT_WIDTH])
        y1 = y0 + int(stats[i, cv2.CC_STAT_HEIGHT])
        comp = (labels[y0:y1, x0:x1] == i).astype(np.uint8)   # crop = much faster
        width_px = max(_component_width_px(comp), 1e-6)
        length_px = float(area / width_px)
        rows.append(dict(
            area_px=area,
            width_px=round(width_px, 2),
            width_mm=round(width_px * mm_per_px, 2),
            length_px=round(length_px, 1),
            length_mm=round(length_px * mm_per_px, 1),
            bbox=(x0, y0, x1 - x0, y1 - y0),
            severity=severity_class(width_px * mm_per_px),
            action=priority_action(width_px * mm_per_px, length_px * mm_per_px),
        ))

    for r in rows:                                     # bias-corrected cross-check
        wc = max(r["width_px"] - BIAS_PX, 0.3)
        r["width_corr_px"] = round(wc, 2)
        r["width_corr_mm"] = round(wc * mm_per_px, 2)

    rows.sort(key=lambda r: r["length_px"], reverse=True)
    total = int(mask.sum())
    summary = dict(
        n_cracks=len(rows),
        coverage_pct=round(100.0 * total / max(1, h * w), 3),
        longest_mm=max([r["length_mm"] for r in rows], default=0.0),
        widest_mm=max([r["width_mm"] for r in rows], default=0.0),
        widest_corr_mm=max([r["width_corr_mm"] for r in rows], default=0.0),
        severities=sorted({r["severity"] for r in rows},
                          key=lambda s: CLASS_NAMES.index(s)),
        action=("inspect within 30 days" if any(r["action"] == "inspect within 30 days"
                                                for r in rows) else
                ("scheduled inspection" if rows else "no action")),
        mm_per_px=mm_per_px,
    )
    return rows[:top], summary


# ---------------------------------------------------------------- inference
def _find_ckpt(explicit=""):
    cands = [explicit] if explicit else []
    cands += [
        "/content/runs/unet/best.pt",
        "runs/unet/best.pt",
        "/content/drive/MyDrive/5735_nn_project/unet/best.pt",
        "best.pt",
    ]
    for c in cands:
        if c and Path(c).expanduser().exists():
            return Path(c).expanduser()
    raise FileNotFoundError(
        "best.pt not found; pass CKPT_PATH=... or copy it next to this notebook "
        "(searched: %s)" % ", ".join(str(c) for c in cands if c))


def build_model():
    """4-level U-Net, base=32 channels, 1.93 M parameters (same as in training)."""
    import torch
    import torch.nn as nn

    def double_conv(cin, cout):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True))

    class UNet(nn.Module):
        def __init__(self, cin=3, base=32):
            super().__init__()
            b = base
            self.e1, self.e2 = double_conv(cin, b), double_conv(b, b * 2)
            self.e3, self.e4 = double_conv(b * 2, b * 4), double_conv(b * 4, b * 8)
            self.pool = nn.MaxPool2d(2)
            self.u4 = nn.ConvTranspose2d(b * 8, b * 4, 2, stride=2)
            self.u3 = nn.ConvTranspose2d(b * 4, b * 2, 2, stride=2)
            self.u2 = nn.ConvTranspose2d(b * 2, b, 2, stride=2)
            self.d4, self.d3 = double_conv(b * 8, b * 4), double_conv(b * 4, b * 2)
            self.d2, self.head = double_conv(b * 2, b), nn.Conv2d(b, 1, 1)

        def forward(self, x):
            import torch as _t
            e1 = self.e1(x)
            e2 = self.e2(self.pool(e1))
            e3 = self.e3(self.pool(e2))
            e4 = self.e4(self.pool(e3))
            d4 = self.d4(_t.cat([self.u4(e4), e3], 1))
            d3 = self.d3(_t.cat([self.u3(d4), e2], 1))
            d2 = self.d2(_t.cat([self.u2(d3), e1], 1))
            return self.head(d2)

    return UNet()


def load_model(ckpt_path=""):
    """Load the trained weights; returns (model, checkpoint dict)."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    path = _find_ckpt(ckpt_path)
    ckpt = torch.load(str(path), map_location=dev)
    model = build_model().to(dev)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print("loaded %s | epoch %s | hold-out IoU %.4f | device %s"
          % (path, ckpt.get("epoch", "?"), ckpt.get("val_iou", float("nan")), dev))
    return model, ckpt


def read_grey(path):
    """Read any photo as 8-bit greyscale (handles non-ASCII paths)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("could not read image: %s" % path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def infer_image(model, path, thr=0.5, mm_per_px=MM_PER_PX, max_side=1088):
    """Full-image inference at native resolution (downscaled only if huge)."""
    import torch
    grey = read_grey(path)
    h0, w0 = grey.shape[:2]
    scale = 1.0
    if max(h0, w0) > max_side:                       # keep CPU/GPU work bounded
        scale = max_side / float(max(h0, w0))
        grey = cv2.resize(grey, (int(round(w0 * scale)), int(round(h0 * scale))),
                          interpolation=cv2.INTER_AREA)
    h, w = grey.shape[:2]
    ph, pw = (-h) % 16, (-w) % 16                    # pad to a multiple of 16
    x = np.pad(grey, ((0, ph), (0, pw)), mode="reflect")
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32) / 255.0)
    t = t[None, None].repeat(1, 3, 1, 1).to(next(model.parameters()).device)
    with torch.no_grad():
        prob = torch.sigmoid(model(t))[0, 0, :h, :w].cpu().numpy()

    _, otsu = cv2.threshold(grey, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return dict(path=str(path), grey=grey, prob=prob, mask=(prob > thr).astype(np.uint8),
                otsu=otsu.astype(np.uint8), scale=scale, thr=thr,
                eff_mm_per_px=mm_per_px / scale, note=("resized x%.3f" % scale) if scale < 1 else "native")


# ---------------------------------------------------------------- reporting
def print_report(res, rows, summary, top=5):
    print("\n" + "=" * 74)
    print("image: %s   (%d x %d px, %s)" % (Path(res["path"]).name,
                                            res["grey"].shape[1], res["grey"].shape[0], res["note"]))
    print("threshold %.2f | scale %.3f mm/px | %d crack component(s) >= 60 px"
          % (res["thr"], res["eff_mm_per_px"], summary["n_cracks"]))
    print("-" * 74)
    print("  #   length px   length mm   width px   width mm   class")
    for k, r in enumerate(rows, 1):
        print("  %-3d %10.1f %11.1f %10.2f %10.2f   %s"
              % (k, r["length_px"], r["length_mm"], r["width_px"], r["width_mm"], r["severity"]))
    if not rows:
        print("  (no crack above 60 px - nothing to report on this image)")
    print("-" * 74)
    print("action: %s" % summary["action"])
    print("longest %.1f mm | widest %.2f mm | classes %s | crack area %.2f %% of the frame"
          % (summary["longest_mm"], summary["widest_mm"],
             summary["severities"] or "none", summary["coverage_pct"]))
    print("mm values assume the demonstration scale %.2f mm/px; a real deployment needs"
          % summary["mm_per_px"])
    print("a calibrated scale (a ruler or a known marker in the frame). At this scale one")
    print("pixel is %.1f mm, and the width estimator is good to about 1-2 px, so the" % summary["mm_per_px"])
    print("severity class is coarse: 0.30 mm = %.1f px, 1.00 mm = %.1f px."
          % (HAIRLINE_MAX_MM / summary["mm_per_px"], MEDIUM_MAX_MM / summary["mm_per_px"]))
    print("bias-corrected width (subtract the %.1f px synthetic bias): widest %.2f mm"
          % (BIAS_PX, summary["widest_corr_mm"]))
    print("=" * 74)


def demo_figure(res, rows, out_png="demo_panel.png", dpi=150):
    """Four panels: photo | probability map | U-Net overlay | Otsu overlay."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grey = res["grey"]
    fig, ax = plt.subplots(1, 4, figsize=(16.4, 4.3), dpi=dpi,
                           gridspec_kw=dict(width_ratios=[1, 1, 1, 1]))
    ax[0].imshow(grey, cmap="gray", vmin=0, vmax=255)
    ax[0].set_title("input photograph (greyscale)", fontsize=10)

    im = ax[1].imshow(res["prob"], cmap="magma", vmin=0, vmax=1)
    ax[1].set_title("U-Net crack probability", fontsize=10)
    fig.colorbar(im, ax=ax[1], fraction=0.046, pad=0.02)

    base = cv2.cvtColor(grey, cv2.COLOR_GRAY2RGB)
    unet = base.copy()
    m = res["mask"] > 0
    unet[m] = (0.25 * unet[m] + 0.75 * np.array([235, 45, 45])).astype(np.uint8)
    ax[2].imshow(unet)
    ax[2].set_title("U-Net mask at threshold %.2f  (%d crack(s))"
                    % (res["thr"], len(rows)), fontsize=10, color="#a01b1b")

    otsu = base.copy()
    om = res["otsu"] > 0
    otsu[om] = (0.25 * otsu[om] + 0.75 * np.array([35, 170, 225])).astype(np.uint8)
    ax[3].imshow(otsu)
    ax[3].set_title("Otsu threshold, same image (classical baseline)", fontsize=10, color="#1f6f8b")

    for a in ax:
        a.axis("off")
    fig.suptitle("automated crack inspection: mask -> width -> severity class", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("figure written to", out_png)
    return out_png


def run_demo(paths, model=None, thr=0.5, mm_per_px=MM_PER_PX, out_png="demo_panel.png", top=5):
    """Full pipeline on a list of photographs; the last one also gets the figure."""
    if model is None:
        model, _ = load_model()
    results = []
    for p in paths:
        res = infer_image(model, p, thr=thr, mm_per_px=mm_per_px)
        rows, summary = measure_mask(res["mask"], mm_per_px=res["eff_mm_per_px"], top=top)
        print_report(res, rows, summary, top=top)
        results.append((res, rows, summary))
    if results:
        res, rows, summary = results[-1]
        demo_figure(res, rows, out_png=out_png)
    return results, out_png


# ---------------------------------------------------------------- self-test
def calibration_table(widths=(4, 6, 8, 12, 16, 20)):
    """Accuracy check of the width estimator on straight lines of known width."""
    rows = []
    for nominal in widths:
        cal = np.zeros((200, 400), np.uint8)
        cv2.line(cal, (30, 100), (370, 100), 1, nominal)
        rc, _ = measure_mask(cal, min_area_px=100)
        rows.append((nominal, rc[0]["width_px"] if rc else 0.0))
    return rows


def print_calibration():
    rows = calibration_table()
    bias = float(np.mean([m - n for n, m in rows]))
    print("width estimator calibration (synthetic straight lines, known width)")
    print("  nominal px | measured px | error px")
    for n, m in rows:
        print("  %10d | %11.2f | %8.2f" % (n, m, m - n))
    print("  mean bias %+.2f px -> the reported width reads slightly high on straight"
          % bias)
    print("  lines; on real irregular cracks the effect is smaller but not zero.")
    return bias


def _selftest():
    """Checks the measurement maths on synthetic masks with known geometry."""
    ok = 0
    # 1. long thin bar: 5 px wide, 200 px long.  2 x dt is accurate to about 1 px.
    m = np.zeros((240, 240), np.uint8)
    m[120:125, 20:220] = 1
    rows, s = measure_mask(m)
    assert len(rows) == 1, rows
    r = rows[0]
    assert 4.0 <= r["width_px"] <= 6.5, r
    assert abs(r["length_px"] * r["width_px"] - r["area_px"]) <= 1.0, r
    assert r["width_mm"] == round(r["width_px"] * 0.5, 2), r
    ok += 1
    # 2. effective scale doubles the millimetre numbers
    rows2, _ = measure_mask(m, mm_per_px=1.0)
    assert abs(rows2[0]["width_mm"] - 2 * r["width_mm"]) < 0.02, (rows2[0], r)
    ok += 1
    # 3. two components, longest first; a 9 px speck is ignored
    m2 = np.zeros((240, 300), np.uint8)
    m2[20:24, 20:120] = 1
    m2[150:157, 200:290] = 1
    m2[230:233, 20:23] = 1
    rows3, s3 = measure_mask(m2, min_area_px=60)
    assert len(rows3) == 2, rows3
    assert rows3[0]["length_px"] > rows3[1]["length_px"], rows3
    assert s3["n_cracks"] == 2 and s3["widest_mm"] > 0
    ok += 1
    # 4. severity boundaries
    assert severity_class(0.29) == "hairline"
    assert severity_class(0.30) == "medium"
    assert severity_class(1.00) == "medium"
    assert severity_class(1.01) == "wide"
    assert severity_class(2.54) == "wide"        # the worked example in the slides
    # priority chain: wide, or longer than 500 mm
    assert priority_action(2.54, 246.0) == "inspect within 30 days"
    assert priority_action(0.8, 640.0) == "inspect within 30 days"
    assert priority_action(0.8, 120.0) == "scheduled inspection"
    ok += 1
    # 5. empty mask
    rows4, s4 = measure_mask(np.zeros((64, 64), np.uint8))
    assert rows4 == [] and s4["n_cracks"] == 0 and s4["widest_mm"] == 0.0
    ok += 1
    # 6. Otsu finds a dark 6 px stripe on a light wall
    img = np.full((180, 260), 205, np.uint8)
    img[90:96, 30:230] = 55
    _, otsu = cv2.threshold(img, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    rows5, _ = measure_mask(otsu)
    assert rows5 and abs(rows5[0]["width_px"] - 6.0) <= 2.0, rows5
    ok += 1
    # 7. fully filled mask (no background margin) must terminate, not hang
    rows6, s6 = measure_mask(np.ones((80, 80), np.uint8))
    assert s6["n_cracks"] == 1 and rows6[0]["width_px"] > 0, (rows6, s6)
    ok += 1
    # 8. calibration: cracks of known width drawn with cv2.line
    print("  nominal px | measured px | error px")
    worst = 0.0
    for nominal in (4, 6, 8, 12, 16, 20):
        cal = np.zeros((200, 400), np.uint8)
        cv2.line(cal, (30, 100), (370, 100), 1, nominal)
        rc, _ = measure_mask(cal, min_area_px=100)
        got = rc[0]["width_px"] if rc else 0.0
        worst = max(worst, abs(got - nominal))
        print("  %10d | %11.2f | %8.2f" % (nominal, got, got - nominal))
    assert worst <= 2.0, worst
    ok += 1
    print("selftest passed: %d/8 checks" % ok)
    return True


# =============================================================== UI helpers
_FONT_CACHE = {}


def _font(size, bold=False):
    """A real font for the captions; falls back to whatever PIL provides."""
    key = (size, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    from PIL import ImageFont
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else ""),
        "/usr/share/fonts/truetype/liberation/LiberationSans%s.ttf" % ("-Bold" if bold else ""),
        "DejaVuSans%s.ttf" % ("-Bold" if bold else ""),
    )
    for path in candidates:
        try:
            _FONT_CACHE[key] = ImageFont.truetype(path, size)
            return _FONT_CACHE[key]
        except Exception:
            continue
    try:
        _FONT_CACHE[key] = ImageFont.load_default(size)      # Pillow >= 10.1
    except Exception:
        _FONT_CACHE[key] = None
    return _FONT_CACHE[key]


def _label(panel, text, accent=(255, 255, 255)):
    """Caption bar at the top of one panel: dark strip, comfortable padding, real font."""
    from PIL import Image, ImageDraw

    img = Image.fromarray(panel)
    w, _ = img.size
    size = max(13, int(round(w * 0.030)))
    bar = size + 20
    strip = Image.new("RGBA", (w, bar), (18, 18, 20, 235))
    img.paste(Image.alpha_composite(img.crop((0, 0, w, bar)).convert("RGBA"), strip).convert("RGB"),
              (0, 0))
    draw = ImageDraw.Draw(img)
    font = _font(size)
    left = int(w * 0.028)
    if font is None:                                  # last resort
        img_np = np.array(img)
        cv2.putText(img_np, text, (left, int(bar * 0.72)), cv2.FONT_HERSHEY_SIMPLEX,
                    size / 34.0, accent, 1, cv2.LINE_AA)
        return img_np
    draw.text((left, bar // 2), text, font=font, fill=accent, anchor="lm")
    return np.array(img)


def _view_key(view):
    """'U-Net mask' -> 'unetmask', so the radio label can be matched forgivingly."""
    return "".join(ch for ch in str(view).lower() if ch.isalnum())


def _fit_height(panel, target=440):
    """Scale one panel to a common height so the strip stays readable on a web page."""
    h, w = panel.shape[:2]
    if h == target:
        return panel
    scale = target / float(h)
    return cv2.resize(panel, (max(1, int(round(w * scale))), target),
                      interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)


def compose_panels(res, view="Side by side"):
    """original | U-Net mask | Otsu baseline, side by side with captions (RGB)."""
    grey = res["grey"]
    base = cv2.cvtColor(grey, cv2.COLOR_GRAY2RGB)

    unet = base.copy()
    m = res["mask"] > 0
    unet[m] = (0.25 * unet[m] + 0.75 * np.array([235, 45, 45])).astype(np.uint8)
    unet = cv2.copyMakeBorder(unet, 0, 0, 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))

    otsu = base.copy()
    om = res["otsu"] > 0
    otsu[om] = (0.25 * otsu[om] + 0.75 * np.array([35, 170, 225])).astype(np.uint8)
    otsu = cv2.copyMakeBorder(otsu, 0, 0, 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))

    views = {
        _view_key("Photograph"): _label(_fit_height(base, 560), "photograph"),
        _view_key("U-Net mask"): _label(_fit_height(unet, 560),
                                        "U-Net mask  threshold %.2f" % res["thr"]),
        _view_key("Otsu baseline"): _label(_fit_height(otsu, 560), "Otsu baseline"),
    }
    if _view_key(view) in views:
        return views[_view_key(view)]
    panels = [_label(_fit_height(base), "photograph"),
              _label(_fit_height(unet), "U-Net  threshold %.2f" % res["thr"]),
              _label(_fit_height(otsu), "Otsu baseline")]
    return np.concatenate(panels, axis=1)


# ---------------------------------------------------------------- footer CSS
# The Gradio footer carries "Runs . Use via API . Built with Gradio . Settings".
# For a demonstration page only the settings button is wanted, so the rest is hidden.
APP_CSS = """
/* use the whole browser width: the result table is the widest element on the page */
.gradio-container {
    max-width: 100% !important;
}
footer .show-api,
footer .built-with,
footer .runs,
footer .divider {
    display: none !important;
}
footer .settings img {
    margin-left: 4px;
}
"""


# ---------------------------------------------------------------- English JS shim
# Gradio picks the interface language from the browser, and its own I18n hook only
# reaches keys we author ourselves - not the built-in widget text.  This shim rewrites
# the built-in Chinese strings (text nodes AND aria-label/alt/title attributes) into
# English, so the page reads as English whatever the browser is set to.
ENGLISH_JS = r"""
() => {
  // longest first: substrings are replaced in order, so the specific cases win
  const pairs = [
    ["\u5c06\u56fe\u50cf\u6587\u4ef6\u62d6\u653e\u5230\u6b64\u5904\u4ee5\u4e0a\u4f20", "Drop an image file here to upload"],
    ["\u5c06\u56fe\u50cf\u62d6\u653e\u5230\u6b64\u5904", "Drop Image Here"],
    ["\u5c06\u6587\u4ef6\u62d6\u653e\u5230\u6b64\u5904", "Drop File Here"],
    ["\u5c06\u97f3\u9891\u62d6\u653e\u5230\u6b64\u5904", "Drop Audio Here"],
    ["\u5c06\u89c6\u9891\u62d6\u653e\u5230\u6b64\u5904", "Drop Video Here"],
    ["\u70b9\u51fb\u4e0a\u4f20", "Click to Upload"],
    ["\u4ece\u526a\u8d34\u677f\u7c98\u8d34", "Paste from Clipboard"],
    ["\u901a\u8fc7 API \u4f7f\u7528", "Use via API"],
    ["\u4f7f\u7528 Gradio \u6784\u5efa", "Built with Gradio"],
    ["\u7b49\u5f85\u6587\u4ef6\u4e0a\u4f20\u5b8c\u6210\uff0c\u8bf7\u7a0d\u540e\u91cd\u8bd5\u3002",
     "Waiting for the upload to finish, please retry."],
    ["\u4e0a\u4f20\u4e2d", "Uploading"],
    ["\u6b63\u5728\u52a0\u8f7d", "Loading"],
    ["\u6807\u5fd7", "logo"],
    ["\u8bbe\u7f6e", "Settings"],
    ["\u6e05\u9664", "Clear"],
    ["\u4e0b\u8f7d", "Download"],
    ["\u79fb\u9664", "Remove"],
    ["\u63d0\u4ea4", "Submit"],
    ["\u6216", "or"]
  ];

  const translate = (raw) => {
    if (!raw) return raw;
    let out = raw;
    for (const [zh, en] of pairs) {
      if (out.includes(zh)) out = out.split(zh).join(en);
    }
    return out;
  };

  const ATTRS = ["aria-label", "alt", "title", "placeholder"];

  const fixText = (node) => {
    if (!node || node.nodeType !== 3) return;
    const next = translate(node.nodeValue);
    if (next !== node.nodeValue) node.nodeValue = next;
  };

  const fixAttrs = (el) => {
    if (!el || el.nodeType !== 1 || !el.getAttribute) return;
    for (const a of ATTRS) {
      const v = el.getAttribute(a);
      if (!v) continue;
      const next = translate(v);
      if (next !== v) el.setAttribute(a, next);
    }
  };

  const fixTree = (root) => {
    if (!root) return;
    if (root.nodeType === 3) { fixText(root); return; }
    if (root.nodeType !== 1) return;
    fixAttrs(root);
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
    let n;
    while ((n = walker.nextNode())) {
      if (n.nodeType === 3) fixText(n);
      else fixAttrs(n);
    }
  };

  const clearIconLabels = () => {
    document.querySelectorAll("footer img, footer svg title").forEach((el) => {
      if (el.tagName === "IMG") { el.setAttribute("alt", ""); el.removeAttribute("title"); }
      else { el.textContent = ""; }
    });
  };

  const start = () => {
    fixTree(document.body);
    clearIconLabels();
    new MutationObserver((muts) => {
      for (const m of muts) {
        if (m.type === "childList") {
          m.addedNodes.forEach(fixTree);
          clearIconLabels();
        } else if (m.type === "characterData") {
          fixText(m.target);
        } else if (m.type === "attributes") {
          fixAttrs(m.target);
        }
      }
    }).observe(document.body, {
      childList: true, subtree: true, characterData: true, attributes: true,
      attributeFilter: ATTRS
    });
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start);
  } else {
    start();
  }
}
"""


# =============================================================== English-only UI
def english_ui_strings():
    """Gradio translates its own widget text into the browser language.

    A Chinese browser therefore shows Chinese placeholders ("drop image here", "or",
    "click to upload") even though every label we write is English. These overrides
    pin those built-in strings to English for the Chinese locales, so the page is
    English whatever the browser is set to.
    """
    return {
        "upload_text": {
            "click_to_upload": "Click to Upload",
            "drop_image": "Drop Image Here",
            "drop_file": "Drop File Here",
            "drop_audio": "Drop Audio Here",
            "drop_csv": "Drop CSV Here",
            "drop_video": "Drop Video Here",
            "drop_gallery": "Drop Media Here",
            "paste_clipboard": "Paste from Clipboard",
        },
        "common": {
            "or": "or", "clear": "Clear", "download": "Download", "remove": "Remove",
            "submit": "Submit", "undo": "Undo", "edit": "Edit", "empty": "Empty",
            "error": "Error", "loading": "Loading", "settings": "Settings",
            "language": "Language", "progress": "Progress", "share": "Share",
            "built_with": "built with", "hosted_on": "Hosted on",
            "display_theme": "Display Theme", "no_devices": "No devices found",
        },
        "image": {
            "upload": "Upload", "remove_image": "Remove image", "webcam": "Webcam",
            "drop_to_upload": "Drop an image file here to upload",
        },
        "blocks": {
            "waiting_for_inputs": "Waiting for the upload to finish, please retry.",
            "connection_can_break": "The connection can break if this tab loses focus.",
            "long_requests_queue": "There is a queue of requests pending.",
            "lost_connection": "Lost connection, rejoining the queue...",
        },
        "status": {"queue_position": "In queue: {position} of {size}"},
    }


def english_i18n():
    """English strings for the locales Gradio would otherwise translate."""
    import gradio as gr
    strings = english_ui_strings()
    return gr.I18n(**{"zh-CN": strings, "zh-TW": strings})


# =============================================================== example photographs
APP_DIR = Path(__file__).resolve().parent
EXAMPLE_DIR = APP_DIR / "examples"
EXAMPLE_FILES = ("example1.jpg", "example2.jpg", "example3.jpg")
VIEW_CHOICES = ("Side by side", "Photograph", "U-Net mask", "Otsu baseline")


def example_paths():
    """The three bundled photographs, in order, skipping any that are missing."""
    return [EXAMPLE_DIR / name for name in EXAMPLE_FILES if (EXAMPLE_DIR / name).exists()]


def _image_size(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return (img.shape[1], img.shape[0]) if img is not None else (0, 0)


def example_label(path):
    return "%s - %d x %d px" % (Path(path).stem.replace("example", "Example "),
                                *_image_size(path))


# =============================================================== the result panel
SANS = "Inter,'Segoe UI',Helvetica,Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"
INK, GREY, LIGHT, HAIR = "#222222", "#6E6067", "#8A7C85", "#EFE7ED"
MAGENTA = "#761669"


def _chip(text):
    palette = {"wide": ("#F6E6F2", MAGENTA), "medium": ("#E7F0FB", "#1F5FA8"),
               "hairline": ("#EAF4E6", "#2F6B3A")}
    bg, fg = palette.get(text, ("#F1EEF1", "#4A4148"))
    return ('<span style="display:inline-block;padding:3px 11px;border-radius:999px;background:%s;'
            'color:%s;font-size:11.5px;font-weight:600;">%s</span>' % (bg, fg, text))


def _pill(label, value):
    return ('<span style="display:inline-flex;align-items:baseline;gap:6px;padding:5px 12px;'
            'border-radius:999px;background:#F6F1F6;border:1px solid #EDE4EB;font-size:11.5px;'
            'color:%s;">%s<b style="font-family:%s;font-size:12.5px;color:%s;">%s</b></span>'
            % (GREY, label, MONO, "#222222", value))


def _trigger(rows, summary):
    """Which rule fired, in the words of the rule chain."""
    mm = summary["mm_per_px"]
    widest = max((r for r in rows), key=lambda r: r["width_mm"], default=None)
    longest = max((r for r in rows), key=lambda r: r["length_mm"], default=None)
    reasons = []
    if widest is not None and widest["width_mm"] > MEDIUM_MAX_MM:
        reasons.append("widest crack %.1f px = %.1f mm &gt; %.1f mm"
                       % (widest["width_px"], widest["width_mm"], MEDIUM_MAX_MM))
    if longest is not None and longest["length_mm"] > PRIORITY_LONG_MM:
        reasons.append("longest crack %.0f mm &gt; %.0f mm"
                       % (longest["length_mm"], PRIORITY_LONG_MM))
    if not reasons:
        return ("neither rule fired: widest %.1f mm &lt; %.1f mm and longest %.0f mm &lt; %.0f mm"
                % (widest["width_mm"] if widest else 0.0, MEDIUM_MAX_MM,
                   longest["length_mm"] if longest else 0.0, PRIORITY_LONG_MM))
    return "rule fired: " + ", ".join(reasons)


def result_html(rows, summary, elapsed=None, source=None):
    """The right-hand panel: verdict banner, metric pills, table, calibration note."""
    mm = summary["mm_per_px"]

    if not rows:
        return ('<div style="font-family:%s;color:%s;">'
                '<div style="font-size:21px;font-weight:700;">No crack found</div>'
                '<div style="font-size:13px;color:%s;margin-top:8px;line-height:1.6;">'
                'No connected region above 60 px at this threshold. Try a closer photograph, or '
                'lower the mask threshold in the settings above.</div></div>' % (SANS, INK, GREY))

    urgent = summary["action"].startswith("inspect")
    # the banner stays transparent: the priority is carried by the rail and the label colour,
    # so the text keeps full contrast on any theme (light text on a filled bar was unreadable)
    rail = MAGENTA if urgent else "#2F6B3A"
    accent = MAGENTA if urgent else "#1F4426"

    out = ['<div style="font-family:%s;color:%s;">' % (SANS, INK)]
    if source:
        out.append('<div style="font-size:12px;color:%s;margin-bottom:4px;">%s</div>' % (LIGHT, source))
    out.append('<div style="display:flex;align-items:baseline;justify-content:space-between;'
               'gap:12px;flex-wrap:wrap;">'
               '<span style="font-size:23px;font-weight:700;letter-spacing:-.01em;color:%s;">%d crack%s '
               'measured</span><span style="font-size:12px;color:%s;">%s</span></div>'
               % (INK, len(rows), "" if len(rows) == 1 else "s", LIGHT,
                  " &nbsp;&middot;&nbsp; ".join((["%.1f s" % elapsed] if elapsed else []) +
                                                ["threshold 0.50", "%.2f mm/px" % mm])))

    out.append('<div style="display:flex;margin:16px 0 0;border-radius:10px;overflow:hidden;'
               'border:1px solid #E2D8E1;background:transparent;">'
               '<div style="width:6px;flex:0 0 6px;background:%s;"></div>'
               '<div style="flex:1;padding:13px 18px 13px 16px;background:transparent;">'
               '<div style="font-size:10.5px;letter-spacing:.16em;text-transform:uppercase;'
               'font-weight:700;color:%s;">priority: %s</div>'
               '<div style="font-size:20px;font-weight:700;margin-top:5px;line-height:1.25;color:%s;">%s'
               '</div>'
               '<div style="font-size:11.5px;margin-top:6px;color:%s;">%s</div></div></div>'
               % (rail, accent, "high" if urgent else "routine", INK,
                  summary["action"].capitalize(), GREY, _trigger(rows, summary)))

    out.append('<div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:11px;">')
    out.append(_pill("longest", "%.0f mm" % summary["longest_mm"]))
    out.append(_pill("widest", "%.1f px = %.1f mm" % (summary["widest_mm"] / mm, summary["widest_mm"])))
    out.append(_pill("crack area", "%.2f %%" % summary["coverage_pct"]))
    out.append(_pill("components", "%d" % summary["n_cracks"]))
    out.append("</div>")

    # table: every column left-aligned, generous side padding, tabular figures
    PAD = "padding:11px 16px;"
    head = ('font-size:10.5px;letter-spacing:.1em;text-transform:uppercase;color:%s;font-weight:600;'
            'padding:0 16px 10px 16px;border-bottom:1px solid #E2D8E1;text-align:left;' % LIGHT)
    out.append('<table style="width:100%;border-collapse:collapse;table-layout:fixed;margin-top:20px;">'
               '<colgroup><col style="width:22px"><col style="width:22%"><col style="width:26%">'
               '<col style="width:24%"><col style="width:28%"></colgroup><thead><tr>')
    for i, label in enumerate(("#", "length", "width", "class", "area")):
        extra = ("padding-left:22px;" if i == 0 else
                 ("padding-right:22px;text-align:right;" if i == 4 else ""))
        out.append('<th style="%s%s">%s</th>' % (head, extra, label))
    out.append('</tr></thead><tbody>')

    def _num(value, unit, bold=True, size="13.5px"):
        """One number and its unit, with a single normal space between them."""
        return ('<span style="font-family:%s;%sfont-size:%s;">%s</span>'
                ' <span style="font-family:%s;font-size:11.5px;color:%s;">%s</span>'
                % (MONO, "font-weight:600;" if bold else "", size, value, SANS, GREY, unit))

    widest_row = max(rows, key=lambda r: r["width_mm"])
    for k, r in enumerate(rows, 1):
        is_widest = r is widest_row and len(rows) > 1
        bg = "#FBF6FA" if is_widest else "#ffffff"
        row = ('%sborder-bottom:1px solid %s;font-size:13.5px;vertical-align:top;background:%s;'
               'text-align:left;' % (PAD, HAIR, bg))
        out.append('<tr>'
                   '<td style="%spadding-left:22px;font-size:12px;color:%s;">%d</td>'
                   '<td style="%s">%s</td>'
                   '<td style="%sline-height:1.45;">%s<br>%s</td>'
                   '<td style="%s">%s%s</td>'
                   '<td style="%spadding-right:22px;text-align:right;">%s</td></tr>'
                   % (row, LIGHT, k,
                      row, _num("%.0f" % r["length_mm"], "mm"),
                      row, _num("%.1f" % r["width_mm"], "mm"), _num("%.1f" % r["width_px"], "px", False),
                      row, _chip(r["severity"]),
                      ('&nbsp;<span style="font-size:10px;letter-spacing:.08em;text-transform:uppercase;'
                       'color:%s;">widest</span>' % LIGHT) if is_widest else "",
                      row, _num("{:,}".format(r["area_px"]), "px", False)))
    out.append('</tbody></table>')

    # calibration note as a scannable card, matching the slide's wording
    bullets = ['<b>Scale preset %.2f mm/px</b> - a stand-off and optics assumption, not a '
               'calibration.' % mm,
               '<b>The pixel width is scale-free</b>; the millimetres are not.']
    if len({r["severity"] for r in rows}) == 1:
        bullets.append('Here the &ldquo;wide&rdquo; boundary is <b>%.1f px</b> and the annotations in '
                       'this dataset are 2-11 px wide, so the class tracks the scale. Set 0.20 in the '
                       'settings above and the classes separate.' % (MEDIUM_MAX_MM / mm))
    else:
        bullets.append('Severity bands: hairline &lt; %.2f mm, medium %.2f-%.2f mm, wide &gt; %.2f mm.'
                       % (HAIRLINE_MAX_MM, HAIRLINE_MAX_MM, MEDIUM_MAX_MM, MEDIUM_MAX_MM))
    out.append('<div style="margin-top:16px;padding:12px 16px;border-radius:10px;'
               'box-sizing:border-box;width:100%%;background:#F6F1F6;'
               'border:1px solid #EDE4EB;"><div style="font-size:10.5px;letter-spacing:.14em;'
               'text-transform:uppercase;color:%s;font-weight:600;margin-bottom:7px;">calibration '
               'note</div><ul style="margin:0;padding-left:16px;font-size:11.5px;line-height:1.65;'
               'color:%s;">%s</ul></div>'
               % (LIGHT, GREY, "".join("<li>%s</li>" % b for b in bullets)))
    return "".join(out) + "</div>"


def result_markdown(rows, summary, elapsed=None, source=None):
    """Plain-text version of the same result, used by the command line."""
    lines = []
    if source:
        lines.append("**%s**" % source)
    if not rows:
        return "\n\n".join(lines + ["### No crack found",
                                      "No connected region above 60 px at this threshold."])
    head = "### %d crack%s measured" % (len(rows), "" if len(rows) == 1 else "s")
    if elapsed:
        head += "  `%.1f s`" % elapsed
    lines += [head, "| # | length | width | class |", "|---|---|---|---|"]
    for k, r in enumerate(rows, 1):
        lines.append("| %d | %.0f mm | %.1f px = %.1f mm | **%s** |"
                     % (k, r["length_mm"], r["width_px"], r["width_mm"], r["severity"]))
    lines.append("**Recommended action: %s**" % summary["action"])
    lines.append("_Rule: %s_" % re.sub("<[^>]+>", "", _trigger(rows, summary)))
    return "\n\n".join(lines)


def _error_html(title, detail):
    return ('<div style="font-family:%s;color:%s;">'
            '<div style="font-size:21px;font-weight:700;">%s</div>'
            '<div style="font-size:12.5px;color:%s;margin-top:8px;line-height:1.6;font-family:%s;">'
            '%s</div></div>' % (SANS, INK, title, GREY, MONO, str(detail)))


def _choose_html():
    return ('<div style="font-family:%s;color:%s;">'
            '<div style="font-size:21px;font-weight:700;">Choose a photograph</div>'
            '<div style="font-size:13px;color:%s;margin-top:8px;line-height:1.6;">'
            'Upload your own on the left, or click one of the three examples below the upload box.'
            '</div></div>' % (SANS, INK, GREY))


def stats_html(res, elapsed):
    h, w = res["grey"].shape[:2]
    bits = ["threshold %.2f" % res["thr"], "%.2f s" % elapsed, "%d x %d px" % (w, h),
            res["note"]]
    return ('<div style="font-family:%s;font-size:11.5px;color:%s;padding:2px 0 6px;">%s</div>'
            % (SANS, LIGHT, " &nbsp;&middot;&nbsp; ".join(bits)))


# =============================================================== model plumbing
_MODEL = {}


def get_model(ckpt=""):
    """Load the weights once, and reload if a different checkpoint appears on disk."""
    try:
        found = str(_find_ckpt(ckpt))
    except FileNotFoundError:
        _MODEL.clear()
        raise
    if _MODEL.get("path") != found:
        _MODEL["model"], _MODEL["ckpt"] = load_model(ckpt)
        _MODEL["path"] = found
        print("model loaded:", found)
    return _MODEL["model"], _MODEL["ckpt"]


def analyse(path, thr=0.5, mm_per_px=MM_PER_PX, ckpt=""):
    """One photograph in; returns (res, rows, summary, elapsed seconds)."""
    import time
    model, _ = get_model(ckpt)
    t0 = time.time()
    res = infer_image(model, path, thr=float(thr), mm_per_px=float(mm_per_px))
    rows, summary = measure_mask(res["mask"], mm_per_px=res["eff_mm_per_px"], top=5)
    return res, rows, summary, time.time() - t0


def analyse_example(index, thr=0.5, mm_per_px=MM_PER_PX, ckpt=""):
    """Measure one of the bundled examples by index."""
    paths = example_paths()
    if not paths or index < 0 or index >= len(paths):
        raise IndexError("example %d not available" % index)
    return analyse(paths[index], thr, mm_per_px, ckpt)


# =============================================================== Gradio UI
def build_ui(ckpt=""):
    import gradio as gr

    examples = example_paths()

    def _render(view, res, rows, summary, elapsed, source=None):
        image = compose_panels(res, view)
        return stats_html(res, elapsed), image, result_html(rows, summary, elapsed, source)

    def run(img, thr, mm, view):
        if img is None:
            return None, "", None, _choose_html()
        try:
            res, rows, summary, elapsed = analyse(img, thr, mm, ckpt)
        except FileNotFoundError as exc:
            return None, "", None, _error_html("Model not found", exc)
        except Exception as exc:                                  # keep the UI alive
            return None, "", None, _error_html("Could not process this image", exc)
        stats, image, panel = _render(view, res, rows, summary, elapsed)
        return res, stats, image, panel

    def run_example(index, thr, mm, view):
        try:
            res, rows, summary, elapsed = analyse_example(index, thr, mm, ckpt)
        except FileNotFoundError as exc:
            return None, "", None, _error_html("Model not found", exc)
        except Exception as exc:
            return None, "", None, _error_html("Could not process this image", exc)
        stats, image, panel = _render(view, res, rows, summary, elapsed,
                                      example_label(example_paths()[index]))
        return res, stats, image, panel

    def switch_view(state, view):
        if state is None:
            return None
        return compose_panels(state, view)

    with gr.Blocks(title="Facade crack inspection", analytics_enabled=False) as app:
        gr.Markdown(
            "# Facade crack inspection\n"
            "A U-Net outlines cracks in a photograph of a concrete facade, and fixed rules turn the "
            "outline into a length, a width, a severity class and an inspection action.")

        with gr.Row():
            thr = gr.Slider(0.10, 0.90, value=0.5, step=0.05, label="mask threshold")
            mm = gr.Number(value=MM_PER_PX,
                           label="mm per pixel (0.50 is the report preset; a deployment calibrates it)")
        state = gr.State(value=None)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("#### 1 - Upload your own photograph")
                img = gr.Image(label="photograph", type="filepath", height=280)
                gr.Markdown("#### 2 - Or click one of the examples")
                gr.Gallery(value=[str(p) for p in examples], show_label=False, columns=3,
                           height=140, allow_preview=False, interactive=False)
                with gr.Row():
                    buttons = [gr.Button("Example %d" % (i + 1), size="sm", min_width=60)
                               for i in range(len(examples))]
            with gr.Column(scale=2):
                with gr.Row(equal_height=True):
                    view = gr.Radio(choices=list(VIEW_CHOICES), value=VIEW_CHOICES[0],
                                    show_label=False, container=False, scale=3)
                    stats = gr.HTML("", elem_classes=["stats-line"])
                panel_img = gr.Image(label="", show_label=False)

        out = gr.HTML(_choose_html())          # full page width: the table needs the room

        outputs = [state, stats, panel_img, out]
        img.change(run, [img, thr, mm, view], outputs)
        for i, button in enumerate(buttons):
            button.click(lambda t, m, v, i=i: run_example(i, t, m, v), [thr, mm, view], outputs,
                         api_name="example_%d" % (i + 1))
        thr.change(run, [img, thr, mm, view], outputs)
        mm.change(run, [img, thr, mm, view], outputs)
        view.change(switch_view, [state, view], [panel_img])
    return app


# =============================================================== CLI
def _batch(path, thr, mm, ckpt):
    res, rows, summary, elapsed = analyse(path, thr, mm, ckpt)
    image = compose_panels(res, VIEW_CHOICES[0])
    dst = Path(path).with_name("demo_result.png")
    cv2.imwrite(str(dst), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    print(result_markdown(rows, summary, elapsed).replace("\n\n", "\n"))
    print()
    print_report(res, rows, summary)
    print("composite written to", dst)


if __name__ == "__main__":
    import argparse
    import sys

    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", help="process one photograph, write demo_result.png")
    ap.add_argument("--share", action="store_true", help="ask Gradio for a public link")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1",
                    help="127.0.0.1 = this machine only; 0.0.0.0 = reachable from the host")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--mm", type=float, default=MM_PER_PX)
    ap.add_argument("--ckpt", default="", help="path to best.pt")
    a = ap.parse_args()

    if a.batch:
        _batch(a.batch, a.thr, a.mm, a.ckpt)
        sys.exit(0)
    import gradio as gr
    app = build_ui(a.ckpt)
    app.launch(theme=gr.themes.Soft(), server_name=a.host, server_port=a.port,
               share=a.share, inbrowser=False, i18n=english_i18n(), js=ENGLISH_JS, css=APP_CSS)
