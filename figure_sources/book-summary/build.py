"""Original schematics for the book-summary article, not measured results.

Sources: article's rolling/chapter algorithms; TextRank (Mihalcea & Tarau 2004,
https://aclanthology.org/W04-3252/); Miller 2019, https://arxiv.org/abs/1906.04165.
"""
from pathlib import Path
import sys,base64
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from legacy_svg import Diagram,ROOT
FONT=base64.b64encode((ROOT/'figure_sources/fonts/Lato-subset.ttf').read_bytes()).decode()
def save(d,name):
    p=d.save('book-summary',name)
    s=p.read_text().replace('<defs>','<defs><style>@font-face{font-family:Lato;src:url(data:font/ttf;base64,'+FONT+') format("truetype");font-weight:400}</style>',1)
    p.write_text(s)

s='Original diagram of the rolling summary algorithm in this article.'
d=Diagram(440,'A running summary','Each page and the preceding summary produce the next summary. The final summary alone is passed onward.',s)
d.text(450,50,'One update for each page')
d.box(48,115,230,85,'Summary so far');d.box(48,245,230,85,'New page')
d.box(390,180,205,85,'Model');d.box(682,180,170,85,'Updated\nsummary')
d.path('M278 157 H335 V205 H390');d.path('M278 287 H335 V240 H390');d.path('M595 222 H682')
d.path('M767 265 V365 H20 V157 H48',dashed=True)
d.text(450,403,'Repeat with the next page',fill='#c8c8c8')
save(d,'rolling-summary.svg')

d=Diagram(555,'Two ways to select sentences','TextRank scores sentence nodes in a similarity graph. Clustering selects representatives near cluster centers. Both restore source order.', 'TextRank: https://aclanthology.org/W04-3252/ ; BERT extraction: https://arxiv.org/abs/1906.04165 . Conceptual diagram, not fitted sentence embeddings.')
d.text(245,50,'Graph ranking');d.text(655,50,'Clustering')
positions=[(115,150),(240,110),(345,190),(280,280),(140,280)]
for a,b in [(0,1),(1,2),(0,3),(1,3),(2,3),(3,4),(4,0)]:
 x,y=positions[a];xx,yy=positions[b];d.path(f'M{x} {y} L{xx} {yy}',arrow=False)
for i,(x,y) in enumerate(positions):d.circle(x,y,26,str(i+1))
d.parts.append('<circle cx="280" cy="280" r="34" fill="none" stroke="#eee" stroke-width="2"/>')
for cx,cy in [(570,160),(750,160),(660,285)]:
 d.parts.append(f'<ellipse cx="{cx}" cy="{cy}" rx="67" ry="58" fill="none" stroke="#666" stroke-dasharray="5 5"/>')
 for dx,dy in [(-32,-15),(25,-24),(-15,28),(8,2)]:
  d.parts.append(f'<circle cx="{cx+dx}" cy="{cy+dy}" r="6" fill="#ccc"/>')
 d.parts.append(f'<circle cx="{cx+8}" cy="{cy+2}" r="12" fill="none" stroke="#eee" stroke-width="2"/>')
d.text(235,365,'Select central sentences',fill='#c8c8c8');d.text(655,365,'Select representatives',fill='#c8c8c8')
d.path('M235 390 V425 H450 V455');d.path('M655 390 V425 H450',arrow=False)
d.box(250,455,400,65,'Restore original sentence order')
save(d,'extraction.svg')

d=Diagram(465,'Summarize chapters, then combine','For each chapter, select passages and write a summary. Combine the chapter summaries in source order and retain page references.', 'Original diagram of the chapter-level hybrid algorithm described in this article.')
for i,y in enumerate([55,170,285]):
 d.box(35,y,170,65,f'Chapter {i+1}');d.box(265,y,220,65,'Select passages');d.box(545,y,225,65,'Chapter summary')
 d.path(f'M205 {y+32} H265');d.path(f'M485 {y+32} H545');d.path(f'M770 {y+32} H825',arrow=False)
d.path('M825 87 V382 H450 V400')
d.box(240,400,420,50,'Combine in chapter order')
save(d,'chapter-pipeline.svg')
