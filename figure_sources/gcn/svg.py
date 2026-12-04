from pathlib import Path
from html import escape
import base64
import math

ROOT = Path(__file__).resolve().parents[2]
FONT = ROOT / 'figure_sources/fonts/Lato-subset.ttf'
if not FONT.exists():
    FONT = ROOT / 'figure_sources/fonts/Lato-Regular.ttf'

class Figure:
    def __init__(self, title, height, source):
        self.height, self.parts, self.n = height, [], 0
        self.title, self.source = title, source
        self.rect(0, 0, 900, height, fill='#101010', stroke='none', radius=0)
        self.text(32, 42, title, size=25)
    def attrs(self, role):
        self.n += 1
        return f'id="e{self.n}" data-role="{role}" data-editable="true"'
    def rect(self,x,y,w,h,fill='#1b1b1b',stroke='#727272',radius=9,dash=None):
        d=f' stroke-dasharray="{dash}"' if dash else ''
        self.parts.append(f'<rect {self.attrs("panel")} x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"{d}/>')
    def text(self,x,y,s,size=20,fill='#f2f2f2',anchor='start'):
        label=''
        for char in str(s):
            if char in 'ₖₜⱼ':
                base={'ₖ':'k','ₜ':'t','ⱼ':'j'}[char]
                label += f'<tspan {self.attrs("subscript")} baseline-shift="sub" font-size="{size*.75}">{base}</tspan>'
            else:
                label += escape('~' if char == '∼' else char)
        self.parts.append(f'<text {self.attrs("label")} x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}">{label}</text>')
    def box(self,x,y,w,h,lines,fill='#1b1b1b',stroke='#727272',size=20):
        self.rect(x,y,w,h,fill,stroke)
        if isinstance(lines,str): lines=[lines]
        start=y+h/2-(len(lines)-1)*14+7
        for i,line in enumerate(lines): self.text(x+w/2,start+i*28,line,size,anchor='middle')
    def line(self,x1,y1,x2,y2,stroke='#a9a9a9',width=2,dash=None):
        d=f' stroke-dasharray="{dash}"' if dash else ''
        self.parts.append(f'<line {self.attrs("connector")} x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{width}"{d}/>')
    def arrow(self,x1,y1,x2,y2,stroke='#c9c9c9',width=2,dash=None):
        self.line(x1,y1,x2,y2,stroke,width,dash)
        angle=math.atan2(y2-y1,x2-x1)
        points=[(x2,y2),(x2-10*math.cos(angle-.42),y2-10*math.sin(angle-.42)),(x2-10*math.cos(angle+.42),y2-10*math.sin(angle+.42))]
        self.parts.append(f'<polygon {self.attrs("arrowhead")} points="'+ ' '.join(f'{x:.2f},{y:.2f}' for x,y in points)+f'" fill="{stroke}"/>')
    def path(self,d,stroke='#ddd',width=2,fill='none',dash=None):
        a=f' stroke-dasharray="{dash}"' if dash else ''
        self.parts.append(f'<path {self.attrs("path")} d="{d}" stroke="{stroke}" stroke-width="{width}" fill="{fill}"{a}/>')
    def circle(self,x,y,r,label='',fill='#1b1b1b',stroke='#b0b0b0',size=19):
        self.parts.append(f'<circle {self.attrs("node")} cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1.7"/>')
        if label: self.text(x,y+6,label,size,fill='#101010' if fill=='#f2f2f2' else '#f2f2f2',anchor='middle')
    def footer(self,text): self.text(32,self.height-22,text,16,'#bdbdbd')
    def save(self,slug,name):
        font=base64.b64encode(FONT.read_bytes()).decode()
        s=f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{self.height}" viewBox="0 0 900 {self.height}" role="img" aria-labelledby="title desc"><title id="title">{escape(self.title)}</title><desc id="desc">{escape(self.source)}</desc><style>@font-face{{font-family:Lato;src:url(data:font/ttf;base64,{font}) format("truetype");font-weight:400;}}text{{font-family:Lato,Arial,sans-serif;font-weight:400;}}</style>'+''.join(self.parts)+'</svg>'
        target=ROOT/'img'/'technical'/slug/(name+'.svg')
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(s)
        print(target.relative_to(ROOT))
