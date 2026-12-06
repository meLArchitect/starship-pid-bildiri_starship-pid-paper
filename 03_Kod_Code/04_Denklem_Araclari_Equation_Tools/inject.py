# -*- coding: utf-8 -*-
import json, re, io, os, shutil

ROOT = "printbuild"
DOC  = os.path.join(ROOT, "word", "document.xml")
RELS = os.path.join(ROOT, "word", "_rels", "document.xml.rels")
MEDIA= os.path.join(ROOT, "word", "media")

meta = json.load(open("meta.json"))
doc  = io.open(DOC, encoding="utf-8").read()
rels = io.open(RELS, encoding="utf-8").read()

# next free rId and docPr id
maxr = max(int(x) for x in re.findall(r'Id="rId(\d+)"', rels))
maxd = max([int(x) for x in re.findall(r'<wp:docPr id="(\d+)"', doc)] or [0])

REL_T = ('<Relationship Id="rId{rid}" Type="http://schemas.openxmlformats.org/'
         'officeDocument/2006/relationships/image" Target="media/{fn}"/>')

RUN_T = (
 '<w:r><w:rPr><w:noProof/><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr>'
 '<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
 '<wp:extent cx="{cx}" cy="{cy}"/>'
 '<wp:effectExtent l="0" t="0" r="0" b="0"/>'
 '<wp:docPr id="{did}" name="Denklem {n}"/>'
 '<wp:cNvGraphicFramePr><a:graphicFrameLocks '
 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/>'
 '</wp:cNvGraphicFramePr>'
 '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
 '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
 '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
 '<pic:nvPicPr><pic:cNvPr id="{did}" name="Denklem {n}"/><pic:cNvPicPr/></pic:nvPicPr>'
 '<pic:blipFill><a:blip r:embed="rId{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
 '<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
 '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
 '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')

EMU = 12700.0  # per point
blocks = list(re.finditer(r"<m:oMath>.*?</m:oMath>", doc, re.S))
assert len(blocks) == len(meta), (len(blocks), len(meta))

newrels = []
out, prev = [], 0
for k, m in enumerate(blocks):
    info = meta[k]
    rid, did = maxr + 1 + k, maxd + 1 + k
    fn = "denklem%02d.png" % k
    shutil.copy(info["file"], os.path.join(MEDIA, fn))
    newrels.append(REL_T.format(rid=rid, fn=fn))
    out.append(doc[prev:m.start()])
    out.append(RUN_T.format(cx=int(round(info["w_pt"] * EMU)),
                            cy=int(round(info["h_pt"] * EMU)),
                            did=did, rid=rid, n=k + 1))
    prev = m.end()
out.append(doc[prev:])
doc = "".join(out)

rels = rels.replace("</Relationships>", "".join(newrels) + "</Relationships>")
io.open(DOC, "w", encoding="utf-8").write(doc)
io.open(RELS, "w", encoding="utf-8").write(rels)
print("replaced", len(blocks), "equations; rIds", maxr + 1, "-", maxr + len(blocks))
