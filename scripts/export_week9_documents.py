#!/usr/bin/env python3
"""Render both existing notes into a combined illustrated HTML document for Writer."""
import html,re,textwrap
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'docs/week9/source'
NAME='ProyekAkhir_20230140248_Progress1_Week9_Notes'

def inline(text,base):
    escaped=html.escape(text)
    escaped=re.sub(r'`([^`]+)`',r'<code>\1</code>',escaped)
    escaped=re.sub(r'\*\*([^*]+)\*\*',r'<b>\1</b>',escaped)
    def link(m):
        target=html.unescape(m[2]);uri=target if '://' in target else (base/target).resolve().as_uri()
        return '<a href="'+html.escape(uri,quote=True)+'">'+m[1]+'</a>'
    return re.sub(r'\[([^]]+)\]\(([^)]+)\)',link,escaped)

def render(path,lang="en"):
    path=path.resolve();base=path.parent;out=[];para=[];code=None;listing=False
    def flush():
        if para:out.append('<p>'+inline(' '.join(para),base)+'</p>');para.clear()
    for line in path.read_text().splitlines():
        if line.startswith('```'):
            flush()
            if code is None:code=[]
            else:
                wrapped='\n'.join(line.rstrip() for x in code for line in (textwrap.wrap(x,84,replace_whitespace=False,drop_whitespace=False) if len(x)>84 else [x]))
                out.append('<pre>'+html.escape(wrapped)+'</pre>');code=None
            continue
        if code is not None:code.append(line);continue
        if not line.strip():flush();continue
        if line.startswith('#'):
            flush()
            if listing:out.append('</ul>');listing=False
            level=min(4,len(line)-len(line.lstrip('#'))+1);label=line.lstrip('# ').strip()
            style=' style="page-break-before:always"' if re.match(r'\d+\. ',label) else ''
            out.append(f'<h{level}{style}>'+inline(label,base)+f'</h{level}>');continue
        m=re.fullmatch(r'!\[([^]]*)\]\(([^)]+)\)',line)
        if m:
            flush();img=(base/m[2]).resolve()
            if not img.is_file():raise FileNotFoundError(img)
            out.append('<p class="figure"><img src="'+html.escape(img.as_uri(),quote=True)+'" width="580" alt="'+html.escape(m[1],quote=True)+'"></p>')
            out.append('<p class="caption">'+('Bukti pelaksanaan — ' if lang=='id' else 'Evidence screenshot — ')+html.escape(m[1])+'</p>');continue
        if line.startswith('- '):
            flush()
            if not listing:out.append('<ul>');listing=True
            out.append('<li>'+inline(line[2:],base)+'</li>');continue
        if listing:out.append('</ul>');listing=False
        para.append(line)
    flush()
    if listing:out.append('</ul>')
    return '\n'.join(out)

def main(lang="en"):
    OUT.mkdir(parents=True,exist_ok=True)
    cover='''<h1>Big Data Final Project — v2.5</h1><h2>Week 9 / Progress 1</h2><p class="subtitle">Learning notes, screenshots and verified checkpoint evidence</p><p><b>Galih Maulana Syawalqi</b><br>NIM 20230140248<br>Information Technology, Universitas Muhammadiyah Yogyakarta<br>8 November 2026</p><p><b>Status: storage and preprocessing verified.</b></p><table border="1" cellspacing="0" cellpadding="7"><tr><th>Prepared records</th><th>Categories</th><th>Full verification</th></tr><tr><td>309,652</td><td>123</td><td>All records match</td></tr></table><h3>How to use this document</h3><p>Read Part I to understand each step and practice explaining it. Part II records measured evidence and limitations. The twelve screenshots are embedded so this document can be read independently of the original folders.</p><p>This covers the week-9 storage/preprocessing checkpoint. Model training and predictive performance evaluation are later work. Earlier practicals are references for familiar HDFS usage; their results are separate.</p>'''
    if lang=='id':
        cover='''<h1>Catatan Proyek Akhir Analisis Big Data</h1><h2>Progres Minggu 9 — Penyimpanan dan Preprocessing</h2><p><b>Galih Maulana Syawalqi</b><br>NIM 20230140248<br>Program Studi Teknologi Informasi<br>Universitas Muhammadiyah Yogyakarta</p><p>Pelaksanaan: 8 November 2026<br>Penyusunan versi Indonesia: 10 November 2026</p><h3>Ringkasan</h3><p>Berkas sumber dan tabel POI sudah disimpan di HDFS. Pengolahan Spark menghasilkan 309.652 baris dengan 123 kategori. Pemeriksaan terhadap seluruh baris menunjukkan hasil yang sama dengan data acuan.</p><p>Bagian pertama menjelaskan langkah pengerjaan beserta tangkapan layarnya. Bagian kedua merangkum hasil, pengukuran sumber daya, dan batasan data. Dokumen ini hanya mencakup penyimpanan serta preprocessing untuk proyek v2.5. Pelatihan model belum dilakukan.</p>'''
    css='''@page { size:A4; margin:1.8cm 2cm; } body {font-family:"Liberation Sans",Arial,sans-serif;font-size:11pt;line-height:1.18;color:#172536;} h1 {font-size:25pt;color:#153c59;} h2 {font-size:18pt;color:#153c59;} h3 {font-size:14pt;color:#153c59;page-break-after:avoid;} h4 {font-size:12pt;page-break-after:avoid;} p {margin:0 0 9pt;} li {margin-bottom:6pt;} code,pre {font-family:"Liberation Mono",monospace;} code {font-size:9pt;} pre {font-size:8pt;line-height:1.1;white-space:pre-wrap;background:#f2f5f7;} .caption {font-size:9pt;color:#52606d;} .subtitle {font-size:15pt;} .figure {text-align:center;page-break-inside:avoid;} img {width:15.35cm;height:auto;} table {width:100%;border-collapse:collapse;} th {background:#e5eef5;}'''
    if lang=='id':
        css+='body {font-family:"Liberation Sans",Arial,sans-serif;font-size:11pt;color:#000;} h1 {font-family:"Liberation Sans",Arial,sans-serif;font-size:16pt;color:#000;} h2,h3,h4 {font-family:"Liberation Sans",Arial,sans-serif;font-size:12pt;color:#000;} .caption,a {color:#000;} pre,th {color:#000;background:#fff;} .subtitle {font-size:11pt;}'
        content=cover+'<h1 style="page-break-before:always">Bagian I — Catatan pengerjaan</h1>'+render(ROOT/'docs/week9/catatan-id.md',lang)+'<h1 style="page-break-before:always">Bagian II — Bukti hasil pengerjaan</h1>'+render(ROOT/'docs/week9/bukti-minggu9-id.md',lang)
        name=NAME+'_ID';title='Catatan dan Bukti Progres Minggu 9'
    else:
        content=cover+'<h1 style="page-break-before:always">Part I — Explanatory notes and screenshots</h1>'+render(ROOT/'docs/week9/notes.md')+'<h1 style="page-break-before:always">Part II — Checkpoint evidence report</h1>'+render(ROOT/'docs/week9/WEEK9_EVIDENCE.md')
        name=NAME;title='Week 9 — Notes and Evidence'
    target=OUT/(name+'.html');target.write_text('<!DOCTYPE html><html lang="'+lang+'"><head><meta charset="utf-8"><title>'+title+'</title><style>'+css+'</style></head><body>'+content+'</body></html>')
    print(target)
def embed_docx(path):
    from zipfile import ZipFile,ZIP_DEFLATED
    from urllib.parse import urlparse,unquote
    from xml.etree import ElementTree as ET
    with ZipFile(path) as z: files={n:z.read(n) for n in z.namelist()}
    ET.register_namespace('', 'http://schemas.openxmlformats.org/package/2006/relationships')
    rel=ET.fromstring(files['word/_rels/document.xml.rels']); count=0
    doc=files['word/document.xml'].decode()
    for r in rel:
        if r.get('Type','').endswith('/image') and r.get('TargetMode')=='External':
            source=Path(unquote(urlparse(r.get('Target')).path))
            count+=1; target=f'media/screenshot-{count:02d}.png'
            files['word/'+target]=source.read_bytes()
            doc=doc.replace('r:link="'+r.get('Id')+'"','r:embed="'+r.get('Id')+'"')
            r.set('Target',target);r.attrib.pop('TargetMode')
    files['word/document.xml']=doc.encode()
    files['word/_rels/document.xml.rels']=ET.tostring(rel,encoding='utf-8',xml_declaration=True)
    types=files['[Content_Types].xml'].decode()
    if 'Extension="png"' not in types: types=types.replace('</Types>','<Default Extension="png" ContentType="image/png"/></Types>')
    files['[Content_Types].xml']=types.encode()
    temp=path.with_suffix('.tmp')
    with ZipFile(temp,'w',ZIP_DEFLATED) as z:
        for n,b in files.items():z.writestr(n,b)
    temp.replace(path);print('Embedded screenshots:',count)
    assert count==12

def fix_layout(path):
    import struct
    from zipfile import ZipFile,ZIP_DEFLATED
    from xml.etree import ElementTree as ET
    with ZipFile(path) as z: files={n:z.read(n) for n in z.namelist()}
    rel=ET.fromstring(files['word/_rels/document.xml.rels']); dims={}
    for r in rel:
        if r.get('Type','').endswith('/image'):
            image=files['word/'+r.get('Target')]
            width,height=struct.unpack('>II',image[16:24]);dims[r.get('Id')]=(width,height)
    def resize(m):
        block=m[0];rid=re.search(r'r:embed="([^"]+)"',block)[1]
        w,h=dims[rid];cx=5500000;cy=round(cx*h/w)
        block=re.sub(r'<wp:extent cx="[0-9]+" cy="[0-9]+"/>',f'<wp:extent cx="{cx}" cy="{cy}"/>',block)
        return re.sub(r'<a:ext cx="[0-9]+" cy="[0-9]+"/>',f'<a:ext cx="{cx}" cy="{cy}"/>',block)
    files['word/document.xml']=re.sub(r'<w:drawing>.*?</w:drawing>',resize,files['word/document.xml'].decode()).encode()
    temp=path.with_suffix('.tmp')
    with ZipFile(temp,'w',ZIP_DEFLATED) as z:
        for n,b in files.items():z.writestr(n,b)
    temp.replace(path);print('Screenshot aspect ratios verified:',len(dims))

if __name__=='__main__':
    import sys
    if len(sys.argv)==3 and sys.argv[1]=='--embed-docx':
        embed_docx(Path(sys.argv[2]));fix_layout(Path(sys.argv[2]))
    elif len(sys.argv)==3 and sys.argv[1]=='--fix-layout':fix_layout(Path(sys.argv[2]))
    elif sys.argv[1:]==["--lang","id"]:main("id")
    else:main()
