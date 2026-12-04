"""Draw the exact graph used by the post and compute its PageRank example."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from legacy_svg import Diagram

def pagerank(outlinks,d=0.3,steps=50):
    n=len(outlinks);rank=[1/n]*n
    for _ in range(steps):
        dangling=sum(rank[j] for j in range(n) if not outlinks[j])
        nxt=[(1-d)/n+d*dangling/n for _ in range(n)]
        for j,targets in outlinks.items():
            for target in targets:nxt[target]+=d*rank[j]/len(targets)
        rank=nxt
    return rank

outlinks={0:[1],1:[2],2:[0,1],3:[2],4:[5],5:[4]}
rank=pagerank(outlinks)
assert abs(sum(rank)-1)<1e-12
assert abs(sum(pagerank({0:[1],1:[]}))-1)<1e-12
d=Diagram(620,'The six-node PageRank example','Directed edges are zero to one, one to two, two to zero and one, three to two, four to five and five to four. The graph has two disconnected components. Teleportation can move between them. Ranks are computed from the displayed graph with damping probability 0.3 after fifty updates.','Graph: original blog code. PageRank definition: Brin and Page (1998), https://snap.stanford.edu/class/cs224w-readings/Brin98Anatomy.pdf')
d.text(450,48,'The example graph · d = 0.3 · 50 updates')
positions={0:(150,190),1:(420,190),2:(420,410),3:(150,410),4:(720,190),5:(720,410)}
for path in ['M192 190H378','M408 232V368','M432 368V232','M387 382L180 220','M192 410H378','M708 232V368','M732 368V232']:d.path(path)
for node,(x,y) in positions.items():
    d.circle(x,y,42,str(node))
    if node in (1,4): d.text(x+68,y+8,f'{rank[node]:.6f}',anchor='start',fill='#bfbfbf')
    else: d.text(x,y+83,f'{rank[node]:.6f}',fill='#bfbfbf')
d.text(450,565,'Arrows are links. Teleportation is not drawn as an edge.',fill='#bfbfbf')
d.save('page-rank','example-graph.svg')
(Path(__file__).parent/'example-ranks.json').write_text(json.dumps({'d':0.3,'iterations':50,'outlinks':outlinks,'ranks':rank},indent=2)+'\n')
