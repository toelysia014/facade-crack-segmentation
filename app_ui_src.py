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
