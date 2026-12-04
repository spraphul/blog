"""Rebuild the schematic from Vaswani et al. (2017), Sections 3.2–3.5."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from legacy_svg import Diagram

d=Diagram(800,'Learned projections in multi-head self-attention','The same input sequence enters separate learned query, key and value projections for each head. Each head computes scaled dot-product attention. Outputs are concatenated and projected. Two of h heads are shown.','https://arxiv.org/html/1706.03762v5#S3.SS2')
d.text(450,46,'Multi-head self-attention · two of h heads shown')
d.box(220,90,460,65,'Input sequence X')
d.path('M450 155V185H235V220');d.path('M450 185H665V220')
for x,label in [(60,'Head 1'),(490,'Head h')]:
    d.box(x,220,350,100,label+'\nLearned Q, K, V projections')
    d.path(f'M{x+175} 320V365')
    d.box(x,365,350,100,'Scaled dot-product attention\nsoftmax(QKᵀ / √(d_k))V')
d.text(450,275,'…')
d.path('M235 465V505H450V545');d.path('M665 465V505H450',False)
d.box(240,545,420,65,'Concatenate head outputs')
d.path('M450 610V655');d.box(240,655,420,65,'Learned output projection Wᴼ')
d.text(450,770,'Every head can mix all input embedding coordinates.',fill='#bfbfbf')
d.save('multi-head-self-attention','learned-heads.svg')
