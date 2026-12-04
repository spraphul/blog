# Yao et al., Tree of Thoughts, Figure 1, Section 3 and Algorithms 1-2.
# https://arxiv.org/abs/2305.10601
# https://github.com/princeton-nlp/tree-of-thought-llm
# All trees are schematic search states, without fabricated task scores.
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gcn'))
from svg import Figure
f=Figure('Prompting can expand from a single path to a search',430,'Yao et al. 2023 Figure 1 and Section 3. Schematic comparison, no experimental scores.')
for x,title in [(20,'Input → output'),(240,'Chain of thought'),(460,'Self-consistency'),(680,'Tree of thoughts')]:
 f.rect(x,80,200,300,fill='#171717',stroke='#484848');f.text(x+100,112,title,18,anchor='middle')
for x in [120,340,560,780]:f.circle(x,155,17,'x',size=17)
f.arrow(120,174,120,311);f.circle(120,330,18,'y',size=17)
for y1,y2 in [(174,211),(249,291)]:f.arrow(340,y1,340,y2)
f.circle(340,230,18,'z',size=17);f.circle(340,310,18,'y',size=17)
for x in [500,560,620]:
 f.arrow(560,174,x,208);f.circle(x,225,15,'z',size=15);f.arrow(x,242,x,278);f.circle(x,294,15,'y',size=15);f.arrow(x,311,560,342)
f.text(560,365,'Vote on answers',16,anchor='middle')
for x in [730,830]:f.arrow(780,174,x,208);f.circle(x,225,16,'z',size=16)
for x in [705,755]:f.arrow(730,244,x,286);f.circle(x,305,14,'z',size=15)
f.line(816,211,844,239,stroke='#aaa');f.line(844,211,816,239,stroke='#aaa')
f.text(780,365,'Evaluate and select',16,anchor='middle')
f.footer('x: input · z: an intermediate text step · y: answer. Search branches are candidate continuations.')
f.save('tot','prompting-patterns')

f=Figure('Tree of Thoughts separates generation, evaluation, and search',360,'Yao et al. 2023 Section 3. Generator G, state evaluator V and search control are distinct components.')
f.box(30,125,145,90,['Current state','Input + steps'],size=19);f.arrow(175,170,215,170)
f.box(230,125,170,90,['Generate','Candidate steps'],size=19);f.arrow(400,170,440,170)
f.box(455,125,170,90,['Evaluate','Value or vote'],size=19);f.arrow(625,170,665,170)
f.box(680,125,190,90,['Search controller','Keep / prune / return'],size=18)
f.line(775,215,775,285);f.line(775,285,102,285);f.arrow(102,285,102,218)
f.text(450,277,'Continue from selected states',18,anchor='middle')
f.footer('The evaluator is a heuristic. Its judgment can be wrong, so task validation remains important.')
f.save('tot','search-loop')

f=Figure('Breadth-first and depth-first search use different frontiers',450,'Yao et al. 2023 Algorithms 1-2. Illustrative traversal; retained beam and pruning depend on evaluation.')
for ox,title in [(0,'Breadth-first: retain a frontier'),(450,'Depth-first: explore and backtrack')]:
 f.text(ox+225,100,title,20,anchor='middle')
 pts=[(ox+225,150),(ox+125,240),(ox+325,240),(ox+75,330),(ox+175,330),(ox+275,330),(ox+375,330)]
 for a,b in [(0,1),(0,2),(1,3),(1,4),(2,5),(2,6)]:f.line(*pts[a],*pts[b],stroke='#707070')
 for i,(x,y) in enumerate(pts):f.circle(x,y,19,str(i+1 if ox==0 else [1,2,5,3,4,6,7][i]),size=18)
 if ox==0:
  f.rect(80,209,290,62,fill='none',stroke='#ddd',radius=8,dash='6 5')
  f.text(225,389,'Select the best b states at each depth',17,anchor='middle')
 else:
  f.path('M 511 329 Q 480 235 550 243',stroke='#ddd',dash='6 5')
  f.arrow(540,243,550,243)
  f.text(675,389,'Return when a branch fails or is pruned',17,anchor='middle')
f.footer('Numbers show traversal order on this small tree, not probabilities or model scores.')
f.save('tot','search-order')

# Source case: Yao et al. Figure 2, arithmetic trajectory for the Game of 24.
f=Figure('A source example: the Game of 24',425,'Yao et al. 2023 Figure 2. Original input 4, 9, 10, 13; successful trajectory (13 − 9) × (10 − 4) = 24. Alternative shown exactly as a source candidate.')
f.box(30,145,155,85,['4, 9, 10, 13'],size=20)
f.arrow(185,187,225,187);f.box(240,145,170,85,['10 − 4 = 6','Left: 6, 9, 13'],size=19)
f.arrow(410,187,450,187);f.box(465,145,170,85,['13 − 9 = 4','Left: 4, 6'],size=19)
f.arrow(635,187,675,187);f.box(690,145,180,85,['4 × 6 = 24','Complete'],size=20)
f.arrow(108,230,108,285);f.box(30,300,380,60,['Alternative: 4 + 9 = 13; left 10, 13, 13'],size=18)
f.text(630,328,'Evaluate alternatives before expanding',18,anchor='middle')
f.footer('The successful path uses each input once. Intermediate states can be checked arithmetically.')
f.save('tot','game-24')

# Source case: Yao et al. Figure 4, example votes for candidate writing plans.
f=Figure('A source example: compare candidate writing plans',365,'Yao et al. 2023 Figure 4. The displayed illustration reports plan 1 with 0/5 votes and plan 2 with 3/5 votes. Other plan vote totals are unspecified.')
f.box(30,135,185,100,['Writing task','Four paragraphs','Required endings'],size=19)
f.arrow(215,170,270,128);f.arrow(215,200,270,262)
f.box(275,90,245,75,['Plan 1','0 of 5 votes'],size=20)
f.box(275,225,245,75,['Plan 2','3 of 5 votes'],size=20)
f.arrow(520,127,575,185);f.arrow(520,262,575,220)
f.box(590,155,280,100,['Compare coherence','Select a plan','Generate the passage'],size=19)
f.footer('Counts come from the paper’s illustration; vote totals for plans 3–5 are not specified there.')
f.save('tot','writing-votes')
