import glob
import os
import re
import sys

import fitz

sys.stdout.reconfigure(encoding="utf-8")
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pdfs = glob.glob(os.path.join(root, "report", "*.pdf"))
pdf_path = pdfs[0]
doc = fitz.open(pdf_path)
text = "".join(page.get_text() for page in doc)
cn = len(re.findall(r"[\u4e00-\u9fff]", text))
print("pdf:", os.path.basename(pdf_path))
print("pages:", doc.page_count)
print("chinese_chars:", cn)
print("total_chars:", len(text))
out = os.path.join(root, "report", "preview")
os.makedirs(out, exist_ok=True)
for i, page in enumerate(doc):
    if i >= 14:
        break
    pix = page.get_pixmap(dpi=80)
    pix.save(os.path.join(out, f"page_{i + 1:02d}.png"))
print("previews saved:", min(14, doc.page_count))
for i in range(min(6, doc.page_count)):
    t = doc[i].get_text().strip().replace("\n", " | ")[:160]
    print(f"--- page {i + 1}: {t}")
