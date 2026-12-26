"""Patch header title and footer page count inside the generated report DOCX."""
import glob
import os
import sys
import zipfile

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
docx_files = [f for f in glob.glob(os.path.join(root, "report", "*.docx"))
              if not os.path.basename(f).startswith("~$")]
path = max(docx_files, key=os.path.getmtime)
title = "基于改进U-Net的多类别语义分割系统设计与实现"
pages = sys.argv[1] if len(sys.argv) > 1 else None

tmp = path + ".tmp"
with zipfile.ZipFile(path, "r") as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename.startswith("word/header") and item.filename.endswith(".xml"):
            txt = data.decode("utf-8").replace("XXXX系统设计与实现", "基于改进U-Net的语义分割系统")
            # 压缩页眉中的连续空格，避免标题换行
            import re as _re
            txt = _re.sub(r"(<w:t[^>]*>)( +)(</w:t>)",
                          lambda m: m.group(1) + " " * min(len(m.group(2)), 4) + m.group(3), txt)
            data = txt.encode("utf-8")
        if item.filename.startswith("word/footer") and item.filename.endswith(".xml") and pages:
            txt = data.decode("utf-8").replace("共 X 页", "共 %s 页" % pages)
            data = txt.encode("utf-8")
        zout.writestr(item, data)
os.replace(tmp, path)
print("patched:", os.path.basename(path), "pages=", pages)
