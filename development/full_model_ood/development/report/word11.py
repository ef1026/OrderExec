"""Render the Markdown analyses as editable Word reports, using the report9 typography."""
from pathlib import Path
import re
from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.enum.text import WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

navy='142E45'
green='00685D'
muted='475F71'
out=Path(__file__).parent


def xml(parent,tag,**attrs):
    x=OxmlElement('w:'+tag)
    for k,v in attrs.items():x.set(qn('w:'+k),str(v))
    parent.append(x)
    return x


def font(r,size,bold=False,color=navy):
    r.font.name='Times New Roman'
    r._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Hiragino Sans GB')
    r.font.size=Pt(size)
    r.font.bold=bold
    r.font.color.rgb=RGBColor.from_string(color)


def format_p(p,leading=17.5,before=0,after=7):
    a=p.paragraph_format
    a.space_before=Pt(before)
    a.space_after=Pt(after)
    a.line_spacing=Pt(leading)
    a.widow_control=True


def rich(p,s,size=11.5,head=False):
    s=re.sub(r'\[([^\]]+)\]\([^)]+\)',r'\1',s).replace(chr(96),'')
    for j,x in enumerate(s.split('**')):
        if x:font(p.add_run(x),size,head or j%2==1,'FFFFFF' if head else green if j%2 else navy)


def table(doc,lines):
    data=[[v.strip() for v in l.strip('|').split('|')] for l in lines]
    align=data.pop(1)
    n=len(align)
    assert all(len(r)==n for r in data)
    widths={2:[5.5,12.5],3:[4,5.5,8.5],4:[3.4,4.7,4.8,5.1],5:[3.2,4.2,4.2,3.2,3.2],
            6:[2.5,3.5,3,3,3,3],7:[1.8,2.8,2.6,2.6,2.6,2.8,2.8],8:[1.55,2.45,2.1,2.1,2.4,2.4,2.5,2.5]}[n]
    key=data[0][:2]
    if key==['品种','时期'] and n==6:widths=[1.8,2.6,3.4,3.4,3.4,3.4]
    if key==['预测方法','执行方法']:widths=[3.5,4.4,1.7,2.5,2.5,3.4]
    if key==['品种','预测方法'] and n==5:widths=[1.6,3.8,5.2,3.7,3.7]
    if key==['品种','时期'] and n==5:widths=[1.8,2.5,4.5,6.2,3]
    tb=doc.add_table(rows=len(data),cols=n)
    tb.autofit=False
    m=xml(tb._tbl.tblPr,'tblCellMar')
    for k,v in [('top',64),('bottom',64),('left',65),('right',65)]:xml(m,k,w=v,type='dxa')
    for col,w in zip(tb.columns,widths):col.width=Cm(w)
    for i,row in enumerate(tb.rows):
        prop=row._tr.get_or_add_trPr()
        xml(prop,'cantSplit')
        if not i:xml(prop,'tblHeader')
        for j,c in enumerate(row.cells):
            c.width=Cm(widths[j])
            c.vertical_alignment=1
            xml(c._tc.get_or_add_tcPr(),'shd',fill=navy if not i else 'ECF3F6' if i%2 else 'F8FAFB')
            p=c.paragraphs[0]
            if align[j].endswith(':'):p.alignment=2
            format_p(p,13.6,0,0)
            rich(p,data[i][j],10 if n<7 else 9.5,not i)


def write(stem):
    md=(out/(stem+'.md')).read_text()
    doc=Document()
    sec=doc.sections[0]
    sec.page_width=Cm(21);sec.page_height=Cm(29.7)
    sec.left_margin=sec.right_margin=Cm(1.5)
    sec.top_margin=sec.bottom_margin=Cm(1.6)
    sec.header_distance=sec.footer_distance=Cm(.7)
    title=md.splitlines()[0].lstrip('# ')
    doc.core_properties.title=title
    doc.core_properties.author='OrderExec'
    for name,pt in [('Normal',11.5),('Title',19),('Heading 1',16),('Heading 2',14)]:
        st=doc.styles[name]
        st.font.name='Times New Roman'
        st.font.size=Pt(pt)
        st._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Hiragino Sans GB')
        for prop in list(st._element.get_or_add_pPr()):
            if prop.tag==qn('w:pBdr'):st._element.pPr.remove(prop)
    p=sec.header.paragraphs[0]
    format_p(p,13,0,0)
    font(p.add_run(title),9,False,muted)
    p=sec.footer.paragraphs[0]
    format_p(p,13,0,0)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(18),WD_TAB_ALIGNMENT.RIGHT)
    font(p.add_run('历史数据截至 2024 年 4 月 30 日\t'),9,False,muted)
    xml(p._p,'fldSimple',instr='PAGE')
    page=False
    for block in re.split(r'\n\s*\n',md.strip()):
        if block=='<!-- page -->':
            page=True
            continue
        if block.startswith('|'):
            assert not page
            table(doc,block.splitlines())
            continue
        if block.startswith('#'):
            n=len(block)-len(block.lstrip('#'))
            p=doc.add_paragraph(style=['Title','Heading 1','Heading 2'][n-1])
            p.paragraph_format.keep_with_next=True
            format_p(p,[27,23,20][n-1],0 if page or n==1 else 5,6)
            font(p.add_run(block[n:].strip()),[19,16,14][n-1],True,green if n==3 else navy)
        elif block.startswith('!['):
            alt,path=re.fullmatch(r'!\[(.*?)\]\((.*?)\)',block).groups()
            p=doc.add_paragraph()
            p.alignment=1
            p.paragraph_format.space_after=Pt(6)
            p.paragraph_format.space_before=Pt(1)
            p.paragraph_format.line_spacing=1.
            shape=p.add_run().add_picture(str(out/path),width=Cm(18))
            shape._inline.docPr.set('descr',alt)
        else:
            p=doc.add_paragraph()
            format_p(p,before=3)
            rich(p,block.replace('\n',' '))
        if page:p.paragraph_format.page_break_before=True
        page=False
    target=out/(stem+'.docx')
    doc.save(target)
    f=Document(target)
    assert len(f.inline_shapes)==md.count('![')
    print(stem,len(f.tables),len(f.inline_shapes))


if __name__=='__main__':
    for name in ('report11','report11_pbo'):write(name)
