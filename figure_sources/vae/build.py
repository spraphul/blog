# Kingma & Welling, Auto-Encoding Variational Bayes, Sections 2.2-3 and Appendix B.
# https://arxiv.org/abs/1312.6114
# The diagrams describe transformations and distributions, not experimental results.
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gcn'))
from svg import Figure
f=Figure('Autoencoder: encode an input and reconstruct it',290,'Deterministic encoder-decoder schematic; contrasted with Kingma & Welling, Auto-Encoding Variational Bayes, Section 3.')
boxes=[(30,110,110,['Input x']),(200,110,170,['Encoder','f(x)']),(430,110,90,['Code z']),(580,110,170,['Decoder','g(z)']),(805,110,70,['x′'])]
for x,y,w,lines in boxes: f.box(x,y,w,90,lines,size=20)
for x1,x2 in [(140,195),(370,425),(520,575),(750,800)]:f.arrow(x1,155,x2,155)
f.footer('Training compares the reconstruction x′ with x; compression is different from encryption.')
f.save('vae','autoencoder')
f=Figure('Variational autoencoder: a distribution over latent codes',420,'Kingma & Welling, Sections 2.2-3: Gaussian encoder, reparameterization, decoder and ELBO.')
f.box(30,165,95,85,['Input x'])
f.arrow(125,207,175,207)
f.box(190,165,145,85,['Encoder','qφ(z | x)'],size=20)
f.arrow(335,195,390,120);f.arrow(335,220,390,295)
f.box(405,80,150,75,['Mean μ'],size=21)
f.box(405,260,150,75,['Log variance','ℓ = log σ²'],size=20)
f.arrow(555,117,610,187);f.arrow(555,297,610,227)
f.box(625,165,110,85,['Sample z'],size=20)
f.text(680,105,'ε ∼ N(0, I)',19,anchor='middle'); f.arrow(680,115,680,160)
f.arrow(735,207,775,207);f.box(790,165,85,85,['Decode','pθ(x | z)'],size=16)
f.text(450,375,'Elementwise: z = μ + exp(ℓ / 2) × ε',23,anchor='middle')
f.footer('Optimize reconstruction likelihood and KL divergence to the prior p(z) = N(0, I).')
f.save('vae','variational-autoencoder')
