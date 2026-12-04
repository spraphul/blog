# Sources: Kipf & Welling (2017), Eq. 2, https://arxiv.org/abs/1609.02907;
# Velickovic et al. (2018), Eqs. 1-6, https://arxiv.org/abs/1710.10903;
# Li et al. (2016), Eqs. 2-6, https://arxiv.org/abs/1511.05493;
# Kipf & Welling (2016), Eqs. 1-3, https://arxiv.org/abs/1611.07308;
# Hamilton et al. (2017), Algorithm 1, https://arxiv.org/abs/1706.02216;
# Defferrard et al. (2016), Sec. 2.1, https://arxiv.org/abs/1606.09375.
# The labeled graphs are schematic structures, not measured experimental data.
from svg import Figure

f=Figure('A graph keeps entities and their relationships together',420,'Graph representation and local aggregation; Kipf & Welling 2017, Section 2. Schematic graph.')
nodes=[(180,210,'v'),(85,120,'u1'),(295,120,'u2'),(80,310,'u3'),(310,310,'u4')]
for x,y,n in nodes[1:]: f.line(180,210,x,y)
f.line(85,120,295,120)
for x,y,n in nodes: f.circle(x,y,26,n,fill='#f2f2f2' if n=='v' else '#1b1b1b')
f.text(185,365,'Edges encode relationships',17,anchor='middle')
f.arrow(350,210,405,210)
f.box(425,95,190,80,['Node features','X: one row per node'])
f.box(425,235,190,80,['Connectivity','A: node × node'])
f.arrow(615,135,660,190); f.arrow(615,275,660,225)
f.box(675,158,190,100,['Shared local','aggregation','Updated features'])
f.footer('Message passing combines a node’s features with information from its neighbors.')
f.save('gcn','graph-representation')

f=Figure('Graph attention: independent heads, shared neighborhood',410,'GAT Eqs. 1-6, https://arxiv.org/abs/1710.10903. Head count shown schematically.')
f.box(30,150,165,100,['Node i and','its neighbors'])
for y,k in [(92,1),(192,2),(292,3)]:
 f.arrow(195,200,260,y+30)
 f.box(275,y,255,60,[f'Head {k}: score → softmax'],size=19)
 f.arrow(530,y+30,580,y+30)
 f.box(595,y,125,60,['Weighted sum'],size=17)
 f.arrow(720,y+30,762,200)
f.box(772,150,100,100,['Join','heads'],size=19)
f.footer('Intermediate layers concatenate head outputs; the output layer can average them.')
f.save('gcn','attention-heads')

f=Figure('Gated updates carry a node state through propagation',390,'Li et al. 2016, Gated Graph Sequence Neural Networks, equations 2-6.')
f.box(35,95,225,78,['Neighbor states','at step t − 1'])
f.box(35,235,225,78,['Own state','at step t − 1'])
f.arrow(260,134,320,134)
f.box(335,95,220,78,['Edge-type transforms','Aggregate messages'],size=19)
f.arrow(555,134,615,192)
f.arrow(260,274,615,234)
f.box(630,167,105,95,['GRU','update'])
f.arrow(735,215,775,215)
f.box(790,167,82,95,['New','state'],size=18)
f.footer('Repeat the propagation step; messages and the node’s previous state have distinct roles.')
f.save('gcn','gated-update')

f=Figure('Graph autoencoding: reconstruct links from node latents',400,'Kipf & Welling 2016, Variational Graph Auto-Encoders, equations 1-3.')
f.box(30,150,150,90,['Node features X','Adjacency A'],size=18)
f.arrow(180,195,225,195)
f.box(240,150,165,90,['GCN encoder','Means and scales'],size=18)
f.arrow(405,195,450,195)
f.box(465,150,120,90,['Sample','Z'],size=21)
f.arrow(585,195,630,195)
f.box(645,150,220,90,['Inner-product decoder','sigmoid(zᵢᵀzⱼ)'],size=19)
f.text(525,100,'Gaussian noise ε',19,anchor='middle'); f.arrow(525,110,525,148)
f.text(755,288,'Link probabilities Â',20,anchor='middle')
f.arrow(755,240,755,261)
f.footer('The deterministic GAE uses encoder embeddings directly; VGAE samples from q(Z | X, A).')
f.save('gcn','graph-autoencoder')

f=Figure('GraphSAGE: sample, aggregate, and combine',410,'Hamilton et al. 2017, Algorithm 1 and Section 3.3, https://arxiv.org/abs/1706.02216.')
for x in [65,130,195]: f.circle(x,135,23,'h')
f.text(130,90,'Sampled neighbors',19,anchor='middle')
for x in [65,130,195]: f.arrow(x,160,130,200)
f.box(35,210,190,70,['Aggregator'],size=21)
f.arrow(225,245,325,245)
f.box(355,210,185,70,['Concatenate'],size=21)
f.box(355,85,185,65,['Own node state'],size=20); f.arrow(447,150,447,205)
f.arrow(540,245,600,245)
f.box(615,210,250,70,['Linear map + activation'],size=20)
f.arrow(740,280,740,310)
f.text(740,340,'Normalize output',19,anchor='middle')
f.footer('Aggregator choices include mean, pooling, and an LSTM applied to a sampled ordering.')
f.save('gcn','graphsage')

f=Figure('Polynomial graph filters expand a local receptive field',400,'Defferrard et al. 2016 Section 2.1; Kipf & Welling 2017 Section 2.2. Schematic path graph, no measured data.')
for y,degree in [(125,0),(225,1),(325,2)]:
 f.text(35,y+7,f'Degree {degree}',20)
 for i in range(6): f.line(270+i*100,y,370+i*100,y)
 for i in range(7): f.circle(270+i*100,y,21,'v' if i==3 else '',fill='#f2f2f2' if abs(i-3)<=degree else '#1b1b1b')
f.footer('A polynomial of degree K can reach at most K hops; one standard GCN layer reaches one hop.')
f.save('gcn','spectral-locality')
