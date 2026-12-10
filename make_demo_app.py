"""Generate demo_app.py = demo_cell_src.py (model + measurement) + app_ui_src.py (UI + CLI).

Two real source files, concatenated; the app is a plain script you can hand to anyone.

    python3 make_demo_app.py
    python3 demo_app.py --port 7860
"""
import ast
from pathlib import Path

MODEL_SRC = Path("demo_cell_src.py")
UI_SRC = Path("app_ui_src.py")
OUT = Path("demo_app.py")

HEADER = '''"""Facade crack inspection - single-file demo app.   GENERATED FILE, DO NOT EDIT.

Built from demo_cell_src.py (model, inference, measurement) and app_ui_src.py (the page),
so the measurement rules and the slides cannot drift apart.

Run:
    python3 demo_app.py --port 7860        # http://127.0.0.1:7860
    python3 demo_app.py --share            # ask Gradio for a public link
    python3 demo_app.py --batch photo.jpg  # no browser: writes demo_result.png
"""
'''


def body(path):
    """Source of a file without its module docstring, up to its __main__ block."""
    src = path.read_text()
    tree = ast.parse(src)
    start = tree.body[0].end_lineno if isinstance(tree.body[0], ast.Expr) else 0
    text = "\n".join(src.splitlines()[start:])
    return text.split('if __name__ == "__main__":')[0].rstrip() + "\n"


def main():
    model_part = body(MODEL_SRC)
    ui_part = UI_SRC.read_text()                      # UI file keeps its own __main__
    out = HEADER + model_part + "\n\n" + ui_part
    ast.parse(out)                                    # generated file must be valid
    OUT.write_text(out)
    n_main = ui_part.count('__main__')
    print("wrote %s (%d lines) from %s + %s | __main__ blocks: %d"
          % (OUT, len(out.splitlines()), MODEL_SRC, UI_SRC, n_main))


if __name__ == "__main__":
    main()
