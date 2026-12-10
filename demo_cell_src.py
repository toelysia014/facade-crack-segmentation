"""Demo code for the presentation: one photograph in -> mask, crack width, severity class.

The helpers here are importable and unit-testable WITHOUT torch (torch is imported
inside build_model()/load_model() only).  Exactly this file is embedded into the
Colab notebook as section 9 by ``make_demo_section.py``, so the notebook stays a
single self-contained artefact.

Command line (after training, with best.pt available):
    python3 demo_cell_src.py path/to/facade.jpg
Self-test (no torch, no checkpoint):
    python3 demo_cell_src.py --selftest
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


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        _selftest()
    elif len(sys.argv) > 1 and sys.argv[1] == "--calibrate":
        print_calibration()
    elif len(sys.argv) > 1:
        run_demo(sys.argv[1:])
    else:
        print(__doc__)
