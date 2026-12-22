import os
import csv
import json
import math
import shutil
import subprocess
from io import BytesIO
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from lxml import etree as ET
from playwright.sync_api import sync_playwright
from pypdf import PdfReader, PdfWriter
from pypdf.generic import RectangleObject

base = Path(os.environ.get('SCMORA_FIGURE1_ROOT', str(Path(__file__).resolve().parent / 'fig1_assets'))).resolve()
folder = base
out = folder / "figures"
out.mkdir(exist_ok=True,parents=True)
dest = out / "scMORA_Figure1_A4_portrait.pdf"
W, H = 210*72/25.4, 297*72/25.4
ns = "http://www.w3.org/2000/svg"
def tag(name): return "{"+ns+"}"+name
def add(parent, name, **kw):
    return ET.SubElement(parent,tag(name),{k.replace("_","-"):str(v) for k,v in kw.items()})
def tx(parent,x,y,s,size=7.3,fill="#172A34",bold=False,anchor="start",italic=False):
    e=add(parent,"text",x=x,y=y,font_size=size,fill=fill,text_anchor=anchor,font_weight="bold" if bold else "normal",font_style="italic" if italic else "normal")
    e.text=s
    return e
def line(parent,x,y,xx,yy,col="#BBC9CC",width=.5):
    return add(parent,"line",x1=x,y1=y,x2=xx,y2=yy,stroke=col,stroke_width=width)
def rect(parent,x,y,w,h,col):
    return add(parent,"rect",x=x,y=y,width=w,height=h,fill=col)
def table(fn):
    with (folder/"supporting_info"/fn).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f,delimiter="\t"))
panels={k:ET.parse(str(out/f"scMORA_Figure1{k}.svg")).getroot() for k in "ABC"}
species = table("species_counts_and_credits.tsv")
studies_by_species = defaultdict(set)
linked_series = set()
source_libraries, source_cells = Counter(), Counter()
s1 = Path(os.environ.get('SCMORA_LIBRARY_MANIFEST', str(base / 'supporting_info' / 'library_manifest.tsv'))).resolve()
with s1.open(encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        name = row["species"].replace("_", " ")
        primary = row["study_id"]
        sources = json.loads(row["source_studies_json"])
        assert primary and primary in sources
        studies_by_species[name].add(primary)
        linked_series.update(sources)
        source_libraries[name] += 1
        source_cells[name] += int(row["cells_retained"])
assert set(studies_by_species) == {r["species"] for r in species}
primary_total = len(set.union(*studies_by_species.values()))
species_study_total = sum(len(ids) for ids in studies_by_species.values())
study_heading = f"{primary_total} primary studies ({len(linked_series)} GEO series)"
for r in species:
    name = r["species"]
    assert (int(r["canonical_libraries"]), int(r["retained_paired_cells"])) == (source_libraries[name], source_cells[name])
    r["primary_studies"] = len(studies_by_species[name])
columns = [k for k in species[0] if k != "primary_studies"]
columns.insert(columns.index("canonical_libraries"), "primary_studies")
with (folder / "supporting_info/species_counts_and_credits.tsv").open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, columns, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(species)
tissues = table("tissue_counts.tsv")
status = table("annotation_evidence.tsv")
total=9_608_137
assert len(species)==24 and sum(int(r["retained_paired_cells"]) for r in species)==total
assert sum(int(r["canonical_libraries"]) for r in species)==1520
tissue_cells_total = sum(int(r["paired_cells"]) for r in tissues)
tissue_libraries = sum(int(r["libraries"]) for r in tissues)
summary_path = Path(os.environ.get('SCMORA_SUMMARY_JSON', str(base / 'supporting_info' / 'current_summary.json'))).resolve()
summary = json.loads(summary_path.read_text(encoding='utf-8'))
assert (tissue_cells_total,tissue_libraries)==(summary["native_anatomy_eligible"]["cells"],summary["native_anatomy_eligible"]["libraries"])
obs=[r for r in status if int(r["cells"])]
assert sum(int(r["cells"]) for r in obs)==total
def by_id(node,id): return node.xpath(".//*[@id=$id]",id=id)[0]
# Keep the original vector silhouettes, tree, and both bar axes in the standalone plate.
panel_b = panels["B"]
panel_b.find(tag("desc")).text = "Cladogram of 24 species with per-species primary study counts, library counts and retained paired-cell counts. Both bar axes use square-root scales."
header = by_id(panel_b, "figure-header")
header.find(f"{tag('text')}[@y='57']").text = f"24 species   ·   {study_heading}   ·   1,520 libraries   ·   9,608,137 paired RNA–ATAC cells"
for old in panel_b.xpath(".//*[@id='primary-study-counts']"):
    old.getparent().remove(old)
study_column = add(panel_b, "g", id="primary-study-counts")
tx(study_column, 398, 96, "Studies", 14, bold=True, anchor="end")
for r in species:
    key = r["species"].replace(" ", "_")
    row = by_id(panel_b, "row-" + key)
    y = row.find(f"{tag('text')}[@x='594']").get("y")
    item = tx(study_column, 398, y, str(r["primary_studies"]), 13.1, anchor="end")
    item.set("id", "studies-" + key)
panel_path = out / "scMORA_Figure1B.svg"
panel_path.write_bytes(ET.tostring(panel_b, encoding="utf-8", xml_declaration=True))
svg=ET.Element(tag("svg"),nsmap={None:ns},attrib={"width":f"{W}pt","height":"630pt","viewBox":f"0 0 {W} 630","font-family":"Arial","fill":"#172A34"})
ink,muted,blue,teal,gray="#172A34","#52656C","#436B91","#087F74","#A7BEBD"
# Panel A retains the original four-stage vector drawing and its real UMAP points.
tx(svg,22,28,"A",14,bold=True)
a=add(svg,"g",id="panelA",transform="translate(10.15 -7) scale(.655)")
for node in panels["A"]:
    if node.tag==tag("g") and node.get("id")!="panel-title": a.append(deepcopy(node))
def lower(name,left):
    g=add(svg,"g",id="panel"+name,transform=f"translate({left} -24)")
    tx(g,0,220,name,14,bold=True)
    return g
b=lower("B",22)
c=lower("C",334)
tx(b,16,219,study_heading,7.0,muted)
tx(b,0,240,"Phylogeny",7.2,bold=True)
tx(b,54,240,"Species",7.6,bold=True)
tx(b,140.7,240,"Studies",7.2,bold=True,anchor="end")
tx(b,145,240,"Libraries",7.6,blue,True)
tx(b,204,240,"Paired cells",7.6,teal,True)
row0,dy=268,15.65
def gx(v): return 1.4+(float(v)-21)*(33/153)
def gy(v): return row0+(float(v)-138)*(dy/24)
for l in by_id(panels["B"],"cladogram"):
    line(b,gx(l.get("x1")),gy(l.get("y1")),gx(l.get("x2")),gy(l.get("y2")),"#53666B",.53)
def grid(parent,x,span,cap,ticks,start,end):
    for val,label in ticks:
        p=x+span*math.sqrt(val/cap)
        line(parent,p,start,p,end,"#DBE4E5",.42)
        tx(parent,p,start-2.8,label,6.1,muted,anchor="middle")
end=gy(138+23*24)+5.4
grid(b,145,38,1000,[(0,"0"),(100,"100"),(400,"400"),(900,"900")],256,end)
grid(b,204,62,6250000,[(0,"0"),(250000,"250k"),(1000000,"1M"),(4000000,"4M")],256,end)
for i,r in enumerate(species):
    name=r["species"]
    key=name.replace(" ","_")
    row=by_id(panels["B"],"row-"+key)
    y=row0+dy*i
    icon=deepcopy(by_id(row,"icon-"+key))
    for k,v in dict(x=35,y=y-5.7,width=16.6,height=11.4).items(): icon.set(k,str(v))
    b.append(icon)
    tx(b,54,y+2.35,name,7.0,italic=True)
    tx(b,140.7,y+2.35,str(r["primary_studies"]),7.1,anchor="end")
    for col,x,span,cap,color,endx in [("canonical_libraries",145,38,1000,blue,197),("retained_paired_cells",204,62,6250000,teal,298)]:
        n=int(r[col])
        rect(b,x,y-1.85,span*math.sqrt(n/cap),3.7,color)
        tx(b,endx,y+2.35,f"{n:,}",7.1,anchor="end")
line(b,0,638,298,638)
tx(b,0,649,"Square-root count axes. Branch lengths are schematic.",6.8,muted)

tx(c,16,219,f"{len(tissues)} single native sites · {tissue_libraries:,} of {summary['libraries']:,} libraries ({tissue_cells_total/1e6:.2f}M of {total/1e6:.2f}M cells)",7.0,muted)
for x,label,color in [(0,"Human",blue),(50,"Mouse",teal),(99,"Other 22 species",gray)]:
    rect(c,x,234,5.4,5.4,color)
    tx(c,x+8.4,239,label,6.95,muted)
tx(c,0,255.8,"Sampled tissue",7.25,bold=True)
tx(c,239,255.8,"Cells (libraries)",7.25,bold=True,anchor="end")
site=defaultdict(Counter)
for r in tissues:
    for key in ["human_cells","mouse_cells","other_species_cells","libraries"]:
        site[r["figure_group"]][key]+=int(r[key])
keys=["human_cells","mouse_cells","other_species_cells"]
def tissue_cells(t): return sum(site[t][k] for k in keys)
names=sorted((s for s in site if s!="Other tissues"),key=tissue_cells,reverse=True)+["Other tissues"]
assert len(names)==16
grid(c,69,105,1440000,[(0,"0"),(62500,"62.5k"),(250000,"250k"),(562500,"562.5k"),(1000000,"1M")],266.5,489)
for i,name in enumerate(names):
    y=277.2+i*13.5+(4.5 if i==15 else 0)
    if i==15: line(c,0,y-8,239,y-8,"#C4D0D1")
    tx(c,0,y+2.35,name,7.3)
    n=tissue_cells(name)
    size=105*math.sqrt(n/1440000); x=69
    for key,color in zip(keys,[blue,teal,gray]):
        w=size*site[name][key]/n
        if w: rect(c,x,y-2,w,4,color)
        x+=w
    tx(c,239,y+2.35,f"{n:,} ({site[name]['libraries']:,})",7.2,anchor="end")
line(c,0,499,239,499)
tx(c,0,515.5,"Annotation evidence",9.2,bold=True)
tx(c,0,528.7,"All 9,608,137 retained paired cells",7.15,muted)
original=by_id(panels["C"],"annotation-evidence")
legend=[e.text for e in original if e.tag==tag("text")]
assert all(r["category"] in legend for r in obs)
colors=[e.get("fill") for e in original if e.tag==tag("rect") and float(e.get("height"))==23]
assert len(colors)==len(obs)==4
x=0
for i,(r,col) in enumerate(zip(obs,colors)):
    n=int(r["cells"]); w=239*n/total
    rect(c,x,537,w,10,col);x+=w
    y=565.5+i*18.5
    rect(c,0,y-5.2,5.4,5.4,col)
    tx(c,9,y,r["category"],7.8)
    tx(c,192,y,f"{n:,}",7.6,anchor="end")
    tx(c,239,y,"("+r["display_percent"]+")",7.6,muted,anchor="end")
line(c,0,638,239,638)
tx(c,0,649,"Tissue bars show species shares within each site.",6.8,muted)

caption=f"""<h1>Figure 1. Construction and coverage of the scMORA paired single-cell RNA–ATAC resource.</h1>
<p><b>(A)</b> RNA and ATAC measurements from 253 GEO series were paired by cell barcode. After quality control and duplicate consolidation, 1,520 libraries contributed 9,608,137 paired cells. The RNA, ATAC and joint weighted nearest neighbor (WNN) embeddings show the same 160 cells from the mouse atrial WT1 library (GSE284093). The four swatches denote the evidence categories observed in retained cells (C). The peak–gene arc is schematic.</p>
<p><b>(B)</b> Each primary GEO study is counted once per species. The {primary_total} studies yield {species_study_total} species–study pairs because three studies span multiple species. Bars show libraries and retained paired cells on separate square-root scales. Tree topology follows Open Tree of Life v16.1.</p>
<p><b>(C)</b> The 15 largest of {len(tissues)} single native sampling sites are shown separately and {len(tissues)-15} are pooled ({tissue_libraries:,} libraries, {tissue_cells_total:,} cells). Bar length scales with the square root of the cell count. Segments show species shares. Eye and Retina form one navigation group in Supplementary Fig. S1B. Across all 9,608,137 cells, annotation evidence was marker supported (80.7%), broad supported (12.3%), source identity (5.3%) or unresolved (1.8%). Percentages rounded independently to one decimal place sum to 100.1%.</p>
<p class="credit">Silhouettes from PhyloPic and scMORA. The <i>Sorghum bicolor</i> silhouette by Stefan Lefnaer was recolored and scaled under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.</p>"""
body="""<!DOCTYPE html><meta charset="utf-8"><title>Figure 1 | scMORA</title><style>
@page {size:210mm 297mm;margin:0} *{box-sizing:border-box} html,body{margin:0;padding:0} body{color:#172A34} svg{display:block} .legend{margin:12pt 22pt 0;font:9.35pt/1.21 'Times New Roman';color:#17252d} h1{margin:0 0 3.5pt;font: bold 11pt/1.14 'Times New Roman'} p{margin:0 0 2.0pt} p.credit{font-size:8pt;color:#46575c;margin-top:3pt} a{color:inherit;text-decoration:none}</style>"""
with sync_playwright() as pw:
    browser=pw.chromium.launch(channel="msedge",headless=True)
    page=browser.new_page(viewport={"width":794,"height":1123})
    page.set_content('<style>@page{size:183mm 155.4875mm;margin:0}body{margin:0}svg{display:block}</style>'+ET.tostring(panel_b,encoding="unicode"))
    page.evaluate("document.fonts.ready")
    panel_pdf = page.pdf(prefer_css_page_size=True,print_background=True)
    assert len(PdfReader(BytesIO(panel_pdf)).pages) == 1
    panel_path.with_suffix(".pdf").write_bytes(panel_pdf)
    subprocess.run(["pdftoppm","-singlefile","-png","-r","300",str(panel_path.with_suffix(".pdf")),str(panel_path.with_suffix(""))],check=True)
    page.set_content(body+ET.tostring(svg,encoding="unicode")+'<section class="legend">'+caption+'</section>')
    page.emulate_media(media="print")
    page.evaluate("document.fonts.ready")
    print("bottom of caption in points:",page.locator(".legend").bounding_box()["y"]*.75+page.locator(".legend").bounding_box()["height"]*.75)
    pdf_bytes=page.pdf(prefer_css_page_size=True,print_background=True,display_header_footer=False)
    browser.close()
pdf=PdfReader(BytesIO(pdf_bytes))
assert len(pdf.pages)==1
p=pdf.pages[0]
assert abs(float(p.mediabox.height)-H)<2 and abs(float(p.mediabox.width)-W)<2
# Normalize Chromium's sub-point rounding of the ISO page size.
p.mediabox=RectangleObject([0,0,W,H])
p.cropbox=RectangleObject([0,0,W,H])
writer=PdfWriter()
writer.add_page(p)
writer.add_metadata({"/Title":"Figure 1. Construction and coverage of scMORA","/Subject":"Paired single-cell RNA and ATAC across 24 species"})
with open(dest,"wb") as f: writer.write(f)
subprocess.run(["pdftocairo","-svg",str(dest),str(dest.with_suffix(".svg"))],check=True)
subprocess.run(["pdftoppm","-singlefile","-png","-r","300",str(dest),str(dest.with_suffix(""))],check=True)
export_dir = os.environ.get('SCMORA_FIGURE_OUTPUT_DIR')
if export_dir:
    Path(export_dir).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(dest, Path(export_dir) / dest.name)
print(dest)

