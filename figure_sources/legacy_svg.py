"""Small dependency-free SVG primitives for the blog's historical diagrams."""
from html import escape
from pathlib import Path
import base64

ROOT = Path(__file__).resolve().parents[1]

class Diagram:
    def __init__(self, height, title, description, source):
        self.height, self.count = height, 0
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{height}" viewBox="0 0 900 {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
            f'<metadata>{escape(source)}</metadata>',
            '<defs><style>@font-face{font-family:Lato;src:url(data:font/ttf;base64,'+base64.b64encode((ROOT/'figure_sources/fonts/Lato-subset.ttf').read_bytes()).decode()+') format("truetype");font-weight:400;font-style:normal;}</style><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M1 1L7 4L1 7" fill="none" stroke="#c8c8c8" stroke-width="1.3"/></marker></defs>',
            f'<rect width="900" height="{height}" fill="#101010"/>',
            '<g font-family="Lato, Arial, sans-serif" font-size="24" font-weight="400" fill="#f2f2f2">']
    def id(self, role):
        self.count += 1
        return f'id="element-{self.count}" data-role="{role}" data-editable="true"'
    def text(self, x, y, text, anchor='middle', fill='#f2f2f2'):
        for i, value in enumerate(text.split('\n')):
            self.parts.append(f'<text {self.id("label")} x="{x}" y="{y+i*32}" text-anchor="{anchor}" fill="{fill}">{escape(value)}</text>')
    def box(self, x, y, w, h, text, fill='#191919', stroke='#858585'):
        self.parts.append(f'<rect {self.id("module")} x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
        lines=len(text.split('\n'))
        self.text(x+w/2,y+h/2-(lines-1)*16+8,text)
    def path(self, d, arrow=True, dashed=False):
        marker=' marker-end="url(#arrow)"' if arrow else ''
        dash=' stroke-dasharray="7 6"' if dashed else ''
        self.parts.append(f'<path {self.id("connector")} d="{d}" fill="none" stroke="#c8c8c8" stroke-width="2" stroke-linejoin="round"{marker}{dash}/>')
    def circle(self, x, y, radius, label):
        self.parts.append(f'<circle {self.id("node")} cx="{x}" cy="{y}" r="{radius}" fill="#191919" stroke="#bcbcbc" stroke-width="1.5"/>')
        self.text(x,y+8,label)
    def save(self, slug, name):
        path=ROOT/'img'/'technical'/slug/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('\n'.join(self.parts+['</g></svg>'])+'\n')
        return path
