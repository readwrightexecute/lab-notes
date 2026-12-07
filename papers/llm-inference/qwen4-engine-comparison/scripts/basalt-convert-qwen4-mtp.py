#!/usr/bin/env python3
"""Run Basalt's convert.py with model_sections.Mtp at Qwen4-35B-A3B's widths (stock code hard-codes Flash-Next's
2560/640/512). Usage: python3 basalt-convert-qwen4-mtp.py BASALT_DIR <convert.py args...>"""
import runpy, sys
from pathlib import Path
conv = Path(sys.argv[1]) / "tools" / "convert"
sys.path.insert(0, str(conv)); sys.path.insert(0, str(conv.parent))
import model_sections as S
S.MTP_H, S.MTP_FF, S.MTP_NE = 2048, 512, 256
sys.argv = [str(conv / "convert.py")] + sys.argv[2:]
runpy.run_path(str(conv / "convert.py"), run_name="__main__")
