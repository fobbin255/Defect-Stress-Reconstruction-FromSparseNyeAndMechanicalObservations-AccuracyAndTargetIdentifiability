"""Compare rebuilt exhibits to final TeX/PDF, including vector coordinates in Figure 7."""
import argparse
from io import BytesIO
from zipfile import ZipFile
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from pypdf import PdfReader

REPO=Path(__file__).resolve().parent
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def field_rasters(page):
    rasters = []
    for item in page["/Resources"]["/XObject"].get_object().values():
        image = item.get_object()
        if image["/Subtype"] == "/Image":
            rasters.append((int(image["/Width"]), int(image["/Height"]),
                            hashlib.sha256(image.get_data()).hexdigest()))
    return sorted(rasters)

def figure7(path, records):
    page=PdfReader(path).pages[0]
    ops=page.get_contents().operations
    clips=sorted(set(tuple(map(float, a)) for a,op in ops if op==b"re"))
    assert len(clips)==2
    text=page.extract_text()
    assert all(label in text for label in ["m=10","m=45","Training order","Stress error","Reduced smoothness SF128"])
    results=[]
    for count,clip,dy in zip([10,45],clips,[.25,.1]):
        x0,y0,w,h=clip
        segments=[]
        ticks_x=[]
        ticks_y=[]
        here=None
        stack=[]
        for i,(a,op) in enumerate(ops):
            if op==b"q":
                stack.append(here)
            elif op==b"Q":
                here=stack.pop()
            elif op==b"re":
                here=tuple(map(float,a))
            elif op==b"m" and i+2<len(ops) and ops[i+1][1]==b"l":
                x,y=map(float,a)
                xx,yy=map(float,ops[i+1][0])
                paint=ops[i+2][1]
                if here==clip and paint==b"S":
                    segments.append((x,y,xx,yy))
                if paint==b"B" and abs(x-x0)<2e-5 and abs(x-xx-3.5)<2e-5 and abs(yy-y)<2e-5:
                    ticks_y.append(y)
                if paint==b"B" and abs(y-y0)<2e-5 and abs(y-yy-3.5)<2e-5 and x0<x<x0+w:
                    ticks_x.append(x)
        xs=sorted(set(ticks_x))
        ys=sorted(set(ticks_y))
        assert len(xs)==2 and abs(ys[0]-y0)<2e-5 and len(ys)>=6
        yscale=(ys[-1]-ys[0])/((len(ys)-1)*dy)
        xmax=xs[1]
        def xv(x):
            return 6+4*(x-xs[0])/(xmax-xs[0])
        def yv(y):
            return (y-y0)/yscale
        intervals=[(xv(x),yv(y),yv(yy)) for x,y,xx,yy in segments if abs(x-xx)<1e-6]
        medians=[value for x,y,xx,yy in segments if abs(x-xx)>10 for value in [(xv(x),yv(y)),(xv(xx),yv(yy))]]
        assert len(intervals)==len(medians)==12, (path,count,len(intervals),len(medians))
        rows=[r for r in records if r["count"]==count]
        assert len(rows)==12
        worst=0
        for row,(x1,lo,hi),(x2,med) in zip(rows,intervals,medians,strict=True):
            x=row["order"]+(.06 if row["method"]=="SF128" else -.06)
            if max(abs(x-x1),abs(x-x2))>2e-6:
                raise ValueError(f"Figure 7 x-coordinate mismatch at {row}")
            worst=max(worst,abs(row["low"]-lo),abs(row["median"]-med),abs(row["high"]-hi))
        upper=h/yscale
        assert worst<2e-6 and abs(upper-rows[0]["ylim"][1])<2e-6
        results.append(dict(mechanical_count=count,statistics=len(rows),max_absolute_plot_error=worst,
            upper_limit_from_pdf=upper,maximum_interval_endpoint=max(r["high"] for r in rows)))
    return results

def normalized_drawing(page):
    """Read the lines, interval caps and point markers within the data axes."""
    geometry=[]
    clip=None
    tx=ty=0.
    stack=[]
    for a,op in page.get_contents().operations:
        if op==b"q":
            stack.append((clip,tx,ty))
        elif op==b"Q":
            clip,tx,ty=stack.pop()
        elif op==b"re":
            clip=tuple(map(float,a))
        elif clip and op==b"cm":
            a0,b,c,d,x,y=map(float,a)
            assert (a0,b,c,d)==(1.,0.,0.,1.)
            tx+=x
            ty+=y
        elif clip and op in (b"m",b"l",b"Do"):
            x,y=(0.,0.) if op==b"Do" else map(float,a)
            left,bottom,width,height=clip
            geometry.append((op,(tx+x-left)/width,(ty+y-bottom)/height))
    return geometry

def printed_table(pdf, tex):
    rows=[s for s in tex.splitlines() if re.match(r"(Smooth|Localized|Reduced smoothness) &",s)]
    assert len(rows)==6
    pages=PdfReader(pdf).pages
    caption = re.compile(r"Table8[.:]Training-budgetsensitivityofrelative")
    selected = []
    for i, page in enumerate(pages):
        text = unicodedata.normalize("NFKC", page.extract_text())
        text = re.sub(r"\s+", "", text)
        match = caption.search(text)
        if match:
            selected.append((i, text[match.start():]))
    (i, table), = selected
    norm=lambda s:re.sub(r"\s+","",s)
    for line in rows:
        flat=line.removesuffix(r"\\").replace(" & "," ").replace(r"$^{\dagger}$","†")
        assert norm(flat) in norm(table),(line,i+1)
    assert "thenominal95%percentileintervalspansthesampleextrema" in norm(table)
    return dict(page=i+1,groups=6,cells=24,statistics=72,daggers=2,caption_sample_extrema=True)

def printed_budget_checks(pdf, tex):
    """Compare the printed rows of S26 and S27 with the independently regenerated TeX."""
    blocks = re.findall(r"\\begin\{(?:table|longtable)\}.*?\\end\{(?:table|longtable)\}", tex, re.S)
    if len(blocks) != 29:
        raise ValueError("Expected 29 supplementary tables")
    pages = [unicodedata.normalize("NFKC", p.extract_text()) for p in PdfReader(pdf).pages]
    checks = {}
    for number in (26, 27):
        caption = f"Table S{number}:"
        idx, = (i for i, page in enumerate(pages) if caption in page)
        text = "\n".join(pages[idx:]).split(caption, 1)[1]
        text = re.split(r"Table S\d+:", text, maxsplit=1)[0]
        first_cell = r"B[123]" if number == 26 else r"(?:Smooth|Localized|Reduced smoothness)(?:\s*†)?"
        printed = [line for line in text.splitlines() if re.match(first_cell + r"\s+\d+\s", line.strip())]
        rows = [line for line in blocks[number-1].splitlines()
                if " & " in line and line.endswith(r"\\") and not line.startswith("\\")]
        flatten = lambda line: "".join(line.split())
        expected = [flatten(line[:-2].replace(" & ", " ").replace(r"$^{\dagger}$", "†")) for line in rows]
        if [flatten(line) for line in printed] != expected:
            raise ValueError(f"Printed Table S{number} differs from rebuilt rows")
        checks[f"S{number}"] = dict(page=idx+1, rows=len(rows),
                                    daggers=sum("†" in line for line in printed))
    return checks


def figure7_page(pdf, figure):
    stream = PdfReader(figure).pages[0].get_contents().get_data()
    matches = []
    for number, page in enumerate(PdfReader(pdf).pages, 1):
        objects = page["/Resources"].get("/XObject")
        if objects and any(obj.get_object().get_data() == stream for obj in objects.get_object().values()):
            matches.append(number)
    page, = matches
    return page


def check_page_text(pdf, expected_hashes):
    pages = PdfReader(pdf).pages
    if len(pages) != len(expected_hashes):
        raise ValueError(f"Page count differs for {pdf.name}: {len(pages)} vs {len(expected_hashes)}")
    for number, (page, expected) in enumerate(zip(pages, expected_hashes), 1):
        text = "".join(unicodedata.normalize("NFKC", page.extract_text()).split())
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != expected:
            raise ValueError(f"Text differs on {pdf.name} page {number}")
    return dict(pages=len(pages), normalized_page_text_equal=True)


def printed_exhibits(manuscript, supplement, figure, table_tex, supplement_tex):
    return (figure7_page(manuscript, figure), printed_table(manuscript, table_tex),
            printed_budget_checks(supplement, supplement_tex))


def main(out, submission, report_path, compiled=False):
    publication=out/"publication"
    expected=REPO/"reference"
    receipts=json.loads((publication/"exhibits.json").read_bytes())
    assert receipts["mode"]=="saved"
    blocks={}
    for name in receipts["figure_files"]:
        a=expected/name
        b=publication/name
        aa,bb=[PdfReader(f).pages[0] for f in [a,b]]
        oa=aa.get_contents().operations
        ob=bb.get_contents().operations
        same_text=aa.extract_text()==bb.extract_text()
        equal_ops=[op for _,op in oa]==[op for _,op in ob]
        stream_equal=aa.get_contents().get_data()==bb.get_contents().get_data()
        blocks[name]=dict(pdf_sha256_equal=sha(a)==sha(b),drawing_stream_equal=stream_equal,text_equal=same_text,
            drawing_operator_sequence_equal=equal_ops,reference_sha256=sha(a),rebuilt_sha256=sha(b))
        if Path(name).stem in {"source_lower", "source_higher", "reconstruction_cases_lower",
                               "reconstruction_cases_higher"}:
            reference_rasters = field_rasters(aa)
            if not reference_rasters or reference_rasters != field_rasters(bb):
                raise ValueError(f"Field raster dimensions or pixel data differ for {name}")
            blocks[name]["matching_field_rasters"] = len(reference_rasters)
        if Path(name).stem in ("capacity","shifted_sources"):
            old,new=normalized_drawing(aa),normalized_drawing(bb)
            assert [k for k,_,_ in old]==[k for k,_,_ in new] and old
            delta=max(max(abs(x-u),abs(y-v)) for (_,x,y),(_,u,v) in zip(old,new,strict=True))
            assert delta<1e-6,(name,delta)
            blocks[name].update(plotted_coordinates=len(old),max_axes_fraction_difference=delta)
        assert same_text and equal_ops,name
    series=json.loads((out/"baseline/analysis/figure7.json").read_bytes())
    ref_fig=expected/"main/figures/training_order.pdf"
    rebuilt_fig=publication/"main/figures/training_order.pdf"
    results=dict(exhibits=receipts,figures=blocks,figure7=dict(reference=figure7(ref_fig,series),
        rebuilt=figure7(rebuilt_fig,series)),table8=receipts["tables"]["main"][-1])
    table_tex = (publication/"main/budget_table.tex").read_text(encoding="utf8")
    supplement_tex = (publication/"supplement/supplement.tex").read_text(encoding="utf8")
    original_checks = None
    if submission:
        manifest = json.loads((expected/"submission_sha256.json").read_bytes())
        documents = {
            "manuscript/Main manuscript (PDF).pdf": "main",
            "supplementary/Supplementary information (PDF).pdf": "supplement"
        }
        originals = {}
        def verify_members(read_member):
            for name, digest in manifest.items():
                content = read_member(name)
                if hashlib.sha256(content).hexdigest() != digest:
                    raise ValueError(f"Submission checksum mismatch: {name}")
                if name in documents:
                    originals[documents[name]] = BytesIO(content)
        if submission.is_dir():
            verify_members(lambda name: (submission/name).read_bytes())
        else:
            with ZipFile(submission) as archive:
                if sorted(archive.namelist()) != sorted(manifest):
                    raise ValueError("Submission archive member list mismatch")
                verify_members(archive.read)
        original_checks = printed_exhibits(originals["main"], originals["supplement"],
                                           ref_fig, table_tex, supplement_tex)
        page, results["table8_pdf"], results["supplement_budget_tables_pdf"] = original_checks
        results["figure7"]["identical_reference_graphics_stream_in_manuscript_page"] = page
    if compiled:
        rebuilt_main = publication/"main/manuscript.pdf"
        rebuilt_supplement = publication/"supplement/supplement.pdf"
        expected_pages = json.loads((expected/"page_text_sha256.json").read_bytes())
        results["documents"] = dict(main=check_page_text(rebuilt_main, expected_pages["main"]),
                                    supplement=check_page_text(rebuilt_supplement, expected_pages["supplement"]))
        compiled_checks = printed_exhibits(rebuilt_main, rebuilt_supplement,
                                           rebuilt_fig, table_tex, supplement_tex)
        if original_checks is not None and compiled_checks != original_checks:
            raise ValueError("Printed exhibits differ from the original submission")
        page, results["table8_pdf"], results["supplement_budget_tables_pdf"] = compiled_checks
        results["figure7"]["rebuilt_graphics_stream_in_manuscript_page"] = page
    report_path.write_text(json.dumps(results,indent=2),encoding="utf8")
    print(json.dumps({k:v for k,v in results.items() if k not in ["exhibits","figures"]},indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path,help="Completed saved-mode run")
    p.add_argument("--submission",type=Path,help="Original submission ZIP or extracted directory, for PDF checks")
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--compiled", action="store_true", help="Compare both rebuilt PDFs after typesetting")
    a=p.parse_args()
    main(a.out,a.submission,a.report,a.compiled)

