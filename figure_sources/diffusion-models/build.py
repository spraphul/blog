# Ho, Jain & Abbeel (2020), DDPM, Eqs. 1-4 and Algorithm 2.
# https://arxiv.org/abs/2006.11239
# Rombach et al. (2022), Latent Diffusion, Section 3.3.
# https://arxiv.org/abs/2112.10752
# Kingma & Welling (2014), https://arxiv.org/abs/1312.6114
# Goodfellow et al. (2014), https://arxiv.org/abs/1406.2661
# All figures show model structure; they contain no synthesized benchmark results.
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gcn'))
from svg import Figure
f=Figure('Diffusion learns a reverse chain from a fixed noising process',360,'Ho et al. 2020, Eqs. 1-4. Conceptual chain; intermediate steps are omitted.')
for x,label,sub in [(100,'x₀','Data'),(330,'x₁','Noisy data'),(560,'x(t)','Noisy state'),(800,'x(T)','Near-Gaussian')]:
 f.circle(x,200,40,label if x!=800 else 'x(T)',size=25);f.text(x,270,sub,18,anchor='middle')
for a,b in [(145,285),(375,515),(605,755)]:
 f.arrow(a,170,b,170);f.arrow(b,230,a,230,stroke='#888',dash='6 4')
f.text(450,112,'Forward q: add Gaussian noise',21,anchor='middle')
f.text(450,315,'Reverse pθ: learned denoising transitions',21,anchor='middle')
f.footer('Generation starts at x(T) sampled from N(0, I), then follows the learned reverse transitions.')
f.save('diffusion-models','forward-reverse')

f=Figure('Conditioning a denoiser with text and time',430,'Rombach et al. 2022, Section 3.3 and Figure 3: text encoder, cross-attention conditioning, denoising in latent space.')
f.box(30,95,165,75,['Text prompt'],size=20);f.arrow(195,132,235,132)
f.box(250,95,200,75,['Text encoder'],size=20);f.arrow(450,132,540,180)
f.box(30,265,165,75,['Timestep t'],size=20);f.arrow(195,302,235,302)
f.box(250,265,200,75,['Time embedding'],size=20);f.arrow(450,302,540,250)
f.box(555,170,155,100,['Denoiser','Cross-attention'],size=18)
f.text(630,100,'Noisy latent z(t)',19,anchor='middle');f.arrow(630,110,630,165)
f.arrow(710,220,755,220);f.box(770,170,100,100,['Noise','estimate'],size=19)
f.footer('In latent diffusion, denoising happens in an autoencoder latent space before decoding to pixels.')
f.save('diffusion-models','text-conditioning')

f=Figure('Three generative models organize learning differently',530,'Method schematics from Goodfellow et al. 2014, Kingma & Welling 2014, and Ho et al. 2020. No performance comparison.')
f.text(32,100,'GAN',23);f.text(32,128,'Adversarial objective',17,'#bbb')
f.box(250,83,95,65,['Noise z'],size=17);f.arrow(345,115,380,115);f.box(395,83,150,65,['Generator'],size=18)
f.arrow(545,115,580,115);f.box(595,83,105,65,['Sample'],size=18);f.arrow(700,115,735,115)
f.box(750,83,120,65,['Discriminator'],size=15);f.text(810,180,'Also sees real data',16,anchor='middle');f.arrow(810,162,810,151)
f.line(30,205,870,205,stroke='#484848',width=1)
f.text(32,250,'VAE',23);f.text(32,278,'Variational bound',17,'#bbb')
for x,w,txt in [(250,95,'Input x'),(395,150,'Encoder'),(595,105,'Latent z'),(750,120,'Decoder')]: f.box(x,233,w,65,[txt],size=18)
for a,b in [(345,390),(545,590),(700,745)]: f.arrow(a,265,b,265)
f.text(690,330,'Reconstruction likelihood + KL to prior',17,anchor='middle')
f.line(30,355,870,355,stroke='#484848',width=1)
f.text(32,400,'Diffusion',23);f.text(32,428,'Denoising objective',17,'#bbb')
for x,txt in [(285,'x₀'),(450,'x₁'),(615,'x(t)'),(810,'x(T)')]:f.circle(x,418,31,txt,size=22)
for a,b in [(320,415),(485,580),(650,775)]:f.arrow(a,400,b,400);f.arrow(b,437,a,437,stroke='#888',dash='5 4')
f.footer('These are learning and sampling mechanisms; the diagram makes no quality or speed ranking.')
f.save('diffusion-models','generative-families')
