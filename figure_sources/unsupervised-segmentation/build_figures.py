"""Rebuild methodological diagrams from Kanezaki (2018) and Tsai et al. (2018)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from legacy_svg import Diagram

d = Diagram(850, 'Segmentation by alternating labels and network updates',
    'One image produces network features and provisional pixel labels. Fixed superpixels refine these labels, which supervise the next network update.',
    'Source: Kanezaki, Unsupervised Image Segmentation by Backpropagation, ICASSP 2018, Figure 1 and section 2. https://kanezaki.github.io/pytorch-unsupervised-segmentation/ICASSP2018_kanezaki.pdf')
d.box(290, 35, 320, 65, 'One unlabelled image')
d.path('M450 100V140')
d.box(250, 140, 400, 90, 'CNN features\n+ pixel classifier')
d.path('M450 230V270')
d.box(250, 270, 400, 90, 'Normalize responses\n+ choose argmax labels')
d.path('M450 360V410')
d.box(250, 410, 400, 90, 'Majority label within\neach fixed superpixel')
d.path('M450 500V550')
d.box(250, 550, 400, 90, 'Cross-entropy against\nrefined pixel labels')
d.path('M650 595H770V185H650')
d.text(730, 700, 'Update network', fill='#bcbcbc')
d.text(450, 770, 'Repeat label refinement and parameter updates.')
d.text(450, 810, 'Cluster identities have no semantic names.', fill='#bcbcbc')
d.path('M290 68H120V455H250', dashed=True)
d.text(100, 285, 'Fixed', anchor='end', fill='#bcbcbc')
d.text(100, 317, 'regions', anchor='end', fill='#bcbcbc')
d.save('unsupervised-segmentation', 'self-training.svg')

d = Diagram(900, 'Adapting semantic segmentation in output space',
    'Labelled source and unlabelled target images share a segmentation network. Source predictions receive label supervision; both predicted segmentation maps enter a domain discriminator. The target branch trains the segmenter to fool the discriminator.',
    'Source: Tsai et al., Learning to Adapt Structured Output Space for Semantic Segmentation, CVPR 2018, Figure 2 and section 3. https://arxiv.org/abs/1802.10349')
d.box(45, 40, 350, 85, 'Source image\nwith pixel labels')
d.box(505, 40, 350, 85, 'Target image\nwithout pixel labels')
d.path('M220 125V160H450V195')
d.path('M680 125V160H450', arrow=False)
d.box(230, 195, 440, 80, 'Shared segmentation network G')
d.path('M450 275V310H220V350')
d.path('M450 310H680V350')
d.box(45, 350, 350, 90, 'Source probability map\nH × W × C')
d.box(505, 350, 350, 90, 'Target probability map\nH × W × C')
d.path('M220 440V490')
d.box(45, 490, 350, 90, 'Source segmentation loss\nagainst ground truth')
d.path('M680 440V625H450V665')
d.path('M395 395H450V665')
d.box(230, 665, 440, 80, 'Domain discriminator D')
d.text(450, 800, 'D learns source versus target output maps.')
d.text(450, 840, 'G learns to make target maps look like source maps.')
d.save('unsupervised-segmentation', 'output-space-adaptation.svg')
