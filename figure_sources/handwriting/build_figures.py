"""Analytic inverse-kinematics illustration and Graves (2013) MDN generation flow."""
from pathlib import Path
import sys, math
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from legacy_svg import Diagram

d = Diagram(550, 'One endpoint can require two different joint configurations',
    'Two unit-length links connect the origin to (1.2, 0), through an elbow at (0.6, 0.8) or (0.6, -0.8). Both are exact geometric solutions, illustrating a multimodal inverse problem.',
    'Constructed analytically from equal unit links: elbow=(0.6,+/-sqrt(1-0.6^2)). Motivation: Bishop, Mixture Density Networks, 1994. https://publications.aston.ac.uk/id/eprint/373/1/NCRG_94_004.pdf')
origin, end = (210, 270), (690, 270)
upper, lower = (450, 110), (450, 430)
# Different screen scaling in x and y is avoided: link units use scale 200.
origin, end, upper, lower = (330,270),(570,270),(450,110),(450,430)
d.path('M330 270L450 110L570 270', arrow=False)
d.path('M330 270L450 430L570 270', arrow=False, dashed=True)
for x,y,label in [(330,270,'O'),(570,270,'P'),(450,110,'A'),(450,430,'B')]:
    d.circle(x,y,24,label)
d.text(450, 52, 'Two valid elbows for the same endpoint')
d.text(265, 280, '(0, 0)', anchor='end', fill='#bcbcbc')
d.text(635, 280, '(1.2, 0)', anchor='start', fill='#bcbcbc')
d.text(450, 500, 'A = (0.6, 0.8)     B = (0.6, −0.8)', fill='#bcbcbc')
assert math.isclose(math.hypot(.6,.8),1)
d.save('handwriting','two-solutions.svg')

d = Diagram(820, 'Generating a stroke from a recurrent mixture density model',
    'Previous pen state and displacement enter a recurrent network. Its output defines Gaussian mixture parameters and pen-up probability. Sampling produces the next displacement and pen state, which are fed into the next recurrent step.',
    'Source: Graves, Generating Sequences With Recurrent Neural Networks, 2013, section 4 and equations 20–26. https://arxiv.org/abs/1308.0850')
d.box(230, 40, 440, 75, 'Previous stroke (b, Δx, Δy)')
d.path('M450 115V155')
d.box(230, 155, 440, 85, 'Recurrent state\nhistory of preceding strokes')
d.path('M450 240V280')
d.box(170, 280, 560, 100, 'Mixture parameters: π, μ, σ, ρ\nPen-up probability: e')
d.path('M450 380V425H220V465')
d.path('M450 425H680V465')
d.box(45, 465, 350, 100, 'Sample mixture component\nthen sample Δx, Δy')
d.box(505, 465, 350, 100, 'Sample pen-up flag\nb ~ Bernoulli(e)')
d.path('M220 565V610H450V650')
d.path('M680 565V610H450', arrow=False)
d.box(230, 650, 440, 75, 'Next stroke (b, Δx, Δy)')
d.path('M670 688H875V78H670', dashed=True)
d.text(450, 785, 'During training, the observed next stroke defines the loss.', fill='#bcbcbc')
d.save('handwriting','recurrent-mixture.svg')
