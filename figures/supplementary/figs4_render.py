"""Render the paired Figure 2D/S4 using the current Figure 2 A-C SVG as a template."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
from lxml import etree as ET
from playwright.sync_api import sync_playwright
from pypdf import PdfReader

RELEASE_ROOT = Path(os.environ.get("SCMORA_RELEASE_ROOT", str(Path(__file__).resolve().parents[2]))).resolve()
PAPER = RELEASE_ROOT / "source_tables" / "paper"
TABLES = Path(os.environ.get("SCMORA_MARKER_TABLES", str(PAPER))).resolve()
SOURCE = Path(os.environ.get("SCMORA_FIGURE2_SUPPORT", str(RELEASE_ROOT / "figures" / "main" / "fig2_assets" / "supporting_info"))).resolve()
FIG2 = Path(os.environ.get("SCMORA_FIGURE2_ROOT", str(RELEASE_ROOT / "figures" / "main" / "fig2_assets" / "figures"))).resolve()
FIGS4 = Path(os.environ.get("SCMORA_S4_ROOT", str(Path(__file__).resolve().parent / "figs4_assets" / "figures"))).resolve()
LATEX = Path(os.environ.get("SCMORA_FIGURE_OUTPUT_DIR", str(Path(__file__).resolve().parent / "figs4_assets" / "latex"))).resolve()
NS = "{http://www.w3.org/2000/svg}"
BLUE, TEAL, INK, GRAY = "#436B91", "#087F74", "#172A34", "#52656C"
DATA = pd.read_csv(TABLES/"Table_S_marker_paired_effects.tsv",sep="\t").query("stratum == 'All'")
GENES = DATA.gene.drop_duplicates().tolist()
SHORT = {"Neuron":"Neuron","Glial cell":"Glial","Epithelial cell":"Epithelial","Endothelial cell":"Endothelial",
         "Mesenchymal cell":"Mesenchymal","Myeloid cell":"Myeloid","T cell":"T cell","B cell":"B cell"}


def element(parent, tag, **attrs):
    return ET.SubElement(parent,NS+tag,{key.replace("_","-"):str(val) for key,val in attrs.items()})


def text(p,x,y,value,size=7,anchor="start",color=INK,bold=False):
    obj=element(p,"text",x=x,y=y,font_size=size,text_anchor=anchor,fill=color,
                font_weight="bold" if bold else "normal")
    obj.text=str(value)


def line(p,x,y,xx,yy,color,width):
    element(p,"line",x1=x,y1=y,x2=xx,y2=yy,stroke=color,stroke_width=width)


def panel_d(scope):
    main=scope=="all"
    g=ET.Element(NS+"g",id="panel-D")
    text(g,20,490,"D",15,bold=True)
    text(g,40,490,"Within-library marker contrasts" if main else "Within-library contrasts after overlap exclusion",10,bold=True)
    text(g,575,490,"Point: median    Line: IQR",7,"end",GRAY)
    text(g,20,507,"Marker",7,bold=True)
    text(g,75,507,"Target class",7,bold=True)
    part=DATA[(DATA.scope==scope)&(DATA.comparator=="mean")]
    first = part[part.modality=="rna"].set_index("gene")
    for j,gene in enumerate(GENES):
        y=523+9.45*j
        if j%2==0:
            element(g,"rect",x=20,y=y-6.8,width=555,height=9.45,fill="#F1F5F5")
        text(g,20,y,gene,7)
        text(g,75,y,SHORT[first.loc[gene,"target"]],7)
        text(g,572,y,first.loc[gene,"studies"],7,"end")
    for modality,title,x0,x1,ticks,xk,c in [
            ("rna","RNA",154,287,[0,1,2,3],350,BLUE),
            ("atac","Promoter ATAC",370,470,[0,.2,.4,.6],529,TEAL)]:
        xmin,xmax=(-.10,3) if modality=="rna" else (-.03,.6)
        fx=lambda z: x0+(x1-x0)*(z-xmin)/(xmax-xmin)
        text(g,x0,507,title,7.5,color=c,bold=True)
        text(g,xk,507,"Positive / N",6.8,"end",bold=True)
        for k in ticks:
            x=fx(k)
            line(g,x,514,x,668,"#BAC8CD" if k==0 else "#DBE1E4",.65)
            text(g,x,679,f"{k:g}",6.4,"middle",GRAY)
        for j,gene in enumerate(GENES):
            row=part[(part.gene==gene)&(part.modality==modality)].iloc[0]
            y=523+9.45*j
            if row.libraries:
                assert xmin <= row.q25 <= row.q75 <= xmax
                line(g,fx(row.q25),y-2,fx(row.q75),y-2,c,1.3)
                element(g,"circle",cx=fx(row["median"]),cy=y-2,r=2.05,fill=c)
            text(g,xk,y,f"{row.positive_libraries}/{row.libraries}" if row.libraries else "NA",7,"end")
    text(g,572,507,"GSEs",7,"end",bold=True)
    text(g,285,692,"Target minus mean of other measurable classes in the same library (log1p counts per 10,000)",7,"middle")
    return g


def full_figure():
    sys.path.insert(0,str(SOURCE/"reproduce"))
    from panel_bc import caption, update_pairing_audit
    out=FIG2/"scMORA_Figure2_ABCD"
    root=ET.parse(str(out.with_suffix(".svg"))).getroot()
    current=root.xpath(".//*[@id='panel-D']")[0]
    root.replace(current,panel_d("all"))
    update_pairing_audit(root, TABLES)
    ET.ElementTree(root).write(str(out.with_suffix(".svg")),encoding="UTF-8",xml_declaration=True)
    cap=caption(True).split("<p><b>(D)")[0]
    cap+=("<p><b>(D)</b> Each contrast compares the target class with the unweighted mean of other measurable classes "
          "in one library. Points and lines show library medians and interquartile ranges. Positive / N gives "
          "libraries with a positive difference out of all paired libraries. GSEs count contributing series. "
          "924 libraries provided at least one paired contrast. Figure S4 compares annotation-overlap exclusions "
          "and the strongest other class.</p>")
    css="""<style>@page{size:210mm 297mm;margin:0}*{box-sizing:border-box}html,body{margin:0}svg{display:block}
    section{margin:3pt 20pt 0;font:8.7pt/1.13 'Times New Roman';color:#17252d}h1{font:bold 10.7pt/1.15
    'Times New Roman';margin:0 0 3pt}p{margin:0 0 2.1pt}</style>"""
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="msedge",headless=True)
        page=browser.new_page(viewport={"width":794,"height":1123},device_scale_factor=2)
        page.set_content(css+ET.tostring(root,encoding="unicode")+"<section>"+cap+"</section>")
        page.pdf(path=str(out.with_suffix(".pdf")),prefer_css_page_size=True,print_background=True)
        for scope,stem in [("all","Figure2D"),("excluded_overlap","Figure2D_overlap_sensitivity")]:
            sub=ET.Element(NS+"svg",nsmap={None:NS[1:-1]},width="595pt",height="220pt",
                           viewBox="0 476 595 220",attrib={"font-family":"Arial"})
            sub.append(panel_d(scope))
            dest=FIG2/stem
            ET.ElementTree(sub).write(str(dest.with_suffix(".svg")),encoding="UTF-8",xml_declaration=True)
            page.set_content(css+ET.tostring(sub,encoding="unicode"))
            page.locator("svg").screenshot(path=str(dest.with_suffix(".png")))
        browser.close()
    assert len(PdfReader(out.with_suffix(".pdf")).pages)==1
    subprocess.run(["pdftoppm","-singlefile","-r","300","-png",str(out.with_suffix(".pdf")),str(out)],check=True)
    shutil.copyfile(out.with_suffix(".pdf"),LATEX/out.with_suffix(".pdf").name)


def supplement():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,"svg.fonttype":"none"})
    fig=plt.figure(figsize=(210/25.4,297/25.4))
    fig.text(.04,.969,"Supplementary Figure S4",fontsize=14,weight="bold",color=INK)
    fig.text(.04,.945,"Within-library marker effects before and after annotation-overlap exclusion",fontsize=10.5)
    fig.text(.04,.921,"Point and line: library median and IQR. Counts beside each row refer to the excluded-overlap analysis.",fontsize=8)
    fig.legend(handles=[Line2D([0],[0],color="#92A1AA",marker="o",mfc="white",label="All eligible observations"),
                        Line2D([0],[0],color=TEAL,marker="o",label="Overlap excluded (blue: RNA; green: ATAC)")],
               bbox_to_anchor=(.035,.909),loc="upper left",ncol=2,frameon=False,fontsize=7.5)
    for i,(mod,c) in enumerate([("rna",BLUE),("atac",TEAL)]):
        for j,comp in enumerate(["mean","max"]):
            left=.16+.486*j
            bottom=.565-.343*i
            ax=fig.add_axes([left,bottom,.204,.270])
            counts=fig.add_axes([left+.210,bottom,.093,.270])
            for pos in range(0,16,2):
                for a in [ax,counts]:
                    a.axhspan(pos-.5,pos+.5,color="#F0F4F5",zorder=-2)
            ax.axvline(0,color="#70838B",lw=.8,zorder=-1)
            for key,dy,col,fill in [("all",-.15,"#92A1AA","white"),("excluded_overlap",.15,c,c)]:
                sub=DATA[(DATA.scope==key)&(DATA.modality==mod)&(DATA.comparator==comp)].set_index("gene")
                for row,gene in enumerate(GENES):
                    r=sub.loc[gene]
                    if r.libraries:
                        ax.plot([r.q25,r.q75],[row+dy]*2,color=col,lw=1.15)
                        ax.plot(r["median"],row+dy,"o",mec=col,mfc=fill,ms=3.7,mew=.7)
                    if key=="excluded_overlap":
                        counts.text(.47,row,f"{r.positive_libraries}/{r.libraries}" if r.libraries else "NA",va="center",ha="right",fontsize=6.9)
                        counts.text(.99,row,str(r.studies),va="center",ha="right",fontsize=6.9)
            for a in [ax,counts]:
                a.set_ylim(15.5,-.5)
                for side in ["left","right","top"]: a.spines[side].set_visible(False)
            ax.set_yticks(range(16),GENES if j==0 else [""]*16,fontsize=7.2)
            ax.tick_params(axis="y",length=0,pad=3)
            ax.tick_params(axis="x",labelsize=7,length=2)
            limits,ticks=((-0.12,3.0),[0,1,2,3]) if i==0 else ((-.045,.60),[0,.2,.4,.6])
            ax.set_xlim(*limits);ax.set_xticks(ticks)
            ax.set_xlabel("Within-library difference",fontsize=7.2)
            counts.axis("off")
            counts.text(.47,1.008,"+ / N",fontsize=7,transform=counts.transAxes,ha="right")
            counts.text(.99,1.008,"GSE",fontsize=7,transform=counts.transAxes,ha="right")
            name="RNA" if i==0 else "Promoter ATAC"
            title="other-class mean" if j==0 else "highest other class"
            fig.text(left-.11,bottom+.287,chr(ord("A")+i*2+j)+"   "+name+" · target minus "+title,fontsize=9,weight="bold",color=INK)
    fig.text(.04,.164,"CD79A promoter accessibility after overlap exclusion",fontsize=9,weight="bold")
    fig.text(.04,.143,"Separate class medians: B cells 0.362 (22 libraries), T cells 0.436 (274 libraries).",fontsize=8)
    fig.text(.04,.124,"Within the 14 libraries containing both classes, 12 had higher B-cell signal (median B − T, +0.163).",fontsize=8)
    fig.text(.04,.092,"Species represented in the paired analysis",fontsize=9,weight="bold")
    fig.text(.04,.072,"47 of 49 libraries from rat, rhesus macaque, cat and cow contributed paired estimates before exclusion.",fontsize=8)
    fig.text(.04,.053,"After exclusion, three rhesus macaque libraries contributed paired estimates outside human and mouse.",fontsize=8)
    for ext in ["pdf","svg","png"]:
        fig.savefig(FIGS4/f"Figure_S4_marker_overlap_sensitivity.{ext}",dpi=300)
    plt.close(fig)
    shutil.copyfile(FIGS4/"Figure_S4_marker_overlap_sensitivity.pdf",LATEX/"Figure_S4_marker_overlap_sensitivity.pdf")


if __name__=="__main__":
    full_figure()
    supplement()
