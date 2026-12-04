# Press, Smith & Lewis, Train Short, Test Long, Section 3 and Figure 3.
# https://arxiv.org/abs/2108.12409
# Vaswani et al., Attention Is All You Need, Section 3.5.
# https://arxiv.org/abs/1706.03762
# Sinusoidal curves and bias cells are evaluated from the published formulas.
import sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gcn'))
from svg import Figure
f=Figure('Two places to introduce position information',390,'Vaswani et al. 2017 Section 3.5; Press et al. 2022 Section 3.')
f.text(35,95,'Absolute positional encoding',21)
f.box(35,125,185,75,['Token embedding'],size=19);f.arrow(220,163,260,163)
f.circle(285,163,22,'+')
f.box(35,250,185,65,['Position vector'],size=19);f.arrow(220,282,285,186)
f.arrow(307,163,350,163);f.box(365,125,155,75,['Attention'],size=20)
f.line(550,85,550,325,stroke='#505050')
f.text(580,95,'ALiBi',21)
f.box(580,125,285,75,['Scaled query–key scores'],size=19)
f.arrow(722,200,722,232)
f.box(580,245,285,75,['Add relative-distance bias','Then apply softmax'],size=19)
f.footer('ALiBi adds a fixed head-specific bias to attention logits; token embeddings get no position vector.')
f.save('alibi','position-paths')

f=Figure('Sinusoidal position features are defined beyond training',445,'Analytic curves from Vaswani et al. 2017 Section 3.5. d_model = 16; selected even dimensions; no empirical measurements.')
x0,y0,w,h=85,100,750,220
for value in [-1,0,1]:
 y=y0+h/2-value*h/2;f.line(x0,y,x0+w,y,stroke='#3d3d3d',width=1);f.text(x0-15,y+6,str(value),17,anchor='end')
f.line(x0,y0,x0,y0+h);f.line(x0,y0+h,x0+w,y0+h)
for pos in [0,16,32,48,64]:
 x=x0+w*pos/64;f.line(x,y0+h,x,y0+h+6);f.text(x,y0+h+28,str(pos),17,anchor='middle')
for i,color,dash in [(0,'#f2f2f2',None),(1,'#b7b7b7','8 5'),(2,'#808080','2 5')]:
 pts=[(x0+w*p/256,y0+h/2-math.sin((64*p/256)/(10000**(2*i/16)))*h/2) for p in range(257)]
 f.path('M '+' L '.join(f'{x:.2f},{y:.2f}' for x,y in pts),color,2.1,dash=dash)
 x=95+i*255;f.line(x,375,x+35,375,color,2,dash);f.text(x+45,381,f'PE(pos, {2*i})',18,color)
f.text(800,349,'Position',17,anchor='end')
f.footer('Computed example: d_model = 16. Analytic availability alone does not establish extrapolation quality.')
f.save('alibi','sinusoidal-features')

f=Figure('ALiBi bias for one causal attention head',470,'Press et al. 2022 Section 3: B_ij = -m(i-j) for j <= i. Exact illustrative values for m = 1/2; upper triangle masked.')
f.text(75,102,'Query i',18);f.text(360,92,'Key j',18,anchor='middle')
for j in range(5):f.text(180+j*73,119,str(j+1),19,anchor='middle')
for i in range(5):
 f.text(110,165+i*54,str(i+1),19,anchor='middle')
 for j in range(5):
  v=-.5*(i-j)
  fill='#242424' if j<=i else '#141414'
  f.rect(148+j*73,134+i*54,64,46,fill=fill,stroke='#505050',radius=3)
  f.text(180+j*73,165+i*54,('0' if i == j else f'{v:g}') if j<=i else '−∞',18,'#eee' if j<=i else '#777',anchor='middle')
f.box(570,140,290,95,['Bias = −m × distance','Example slope m = 1/2'],size=20)
f.box(570,275,290,95,['Content score + bias','Causal mask → softmax'],size=20)
f.footer('Diagonal bias is zero. Larger distances receive more-negative bias; future keys stay masked.')
f.save('alibi','causal-bias')
