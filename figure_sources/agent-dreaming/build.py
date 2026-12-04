"""Native vector reconstruction of the architecture specified in the author's article.
No experimental measurements or claims of implemented production behavior.
"""
from pathlib import Path
import sys,base64
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from legacy_svg import Diagram,ROOT
s='Design source: _posts/2026-06-05-how-to-make-your-agents-dream.md. Proposed architecture, not an empirical result.'
d=Diagram(700,'Offline memory consolidation','Workflows write trace records. Offline consolidation gathers scoped evidence and proposes memories. Evaluation gates promotion; unsuccessful candidates leave active memory unchanged. Version history supports rollback.',s)
d.text(450,48,'Experience → evidence → tested guidance')
d.box(50,92,220,85,'Agent workflow');d.box(340,92,220,85,'Episode records');d.box(630,92,220,85,'Scoped retrieval')
d.path('M270 134 H340');d.path('M560 134 H630');d.path('M740 177 V235 H450 V267')
d.text(450,220,'Offline consolidation',fill='#c8c8c8')
d.box(300,267,300,75,'Build evidence pack');d.path('M450 342 V385')
d.box(300,385,300,75,'Propose replacement');d.path('M450 460 V503')
d.box(300,503,300,75,'Replay and evaluate')
d.box(35,503,205,75,'Keep current\nguidance');d.path('M300 540 H240');d.text(267,490,'Fail',fill='#c8c8c8')
d.box(660,503,205,75,'Promote new\nversion');d.path('M600 540 H660');d.text(630,490,'Pass',fill='#c8c8c8')
d.path('M762 578 V630 H15 V134 H50',dashed=True)
d.text(480,665,'Version history retains evidence and supports rollback',fill='#c8c8c8')
p=d.save('agent-dreaming','consolidation.svg');font=base64.b64encode((ROOT/'figure_sources/fonts/Lato-subset.ttf').read_bytes()).decode();p.write_text(p.read_text().replace('<defs>','<defs><style>@font-face{font-family:Lato;src:url(data:font/ttf;base64,'+font+') format("truetype");font-weight:400}</style>',1))
