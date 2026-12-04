"""Architecture reconstructed from the author's five linked Keras gists."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from legacy_svg import Diagram

d=Diagram(910,'The blog VQA encoder and decoder','A 50 by 50 grayscale image enters a convolutional encoder and becomes a 300-dimensional vector repeated at ten question positions. Concatenating it with question embeddings creates a sequence consumed by bidirectional LSTMs and attention. Encoder states initialize the decoder, which takes five placeholder tokens and predicts an answer-vocabulary distribution at each position. This fixed-length teaching model is not autoregressive decoding.','Author code: https://gist.github.com/spraphul/dcb28162e6d2db5460da351d267017ba and linked encoder/decoder gists in the article.')
d.box(45,50,370,65,'Image · 50 × 50 × 1');d.box(485,50,370,65,'Question · 10 token IDs')
d.path('M230 115V155');d.path('M670 115V155')
d.box(45,155,370,90,'Convolutions + pooling\nFlatten → 300-d vector')
d.box(485,155,370,90,'Trainable word embeddings\n10 × 300')
d.path('M230 245V285');d.box(45,285,370,70,'Repeat at 10 positions')
d.path('M230 355V385H450V420');d.path('M670 245V385H450',False)
d.box(210,420,480,65,'Concatenate at each question position')
d.path('M450 485V525')
d.box(210,525,480,90,'Bidirectional LSTMs + attention\nFinal forward / backward states')
d.path('M450 615V660')
d.box(210,660,480,90,'State-initialized decoder\n5 placeholder input tokens')
d.path('M450 750V795')
d.box(210,795,480,70,'5 answer-vocabulary distributions')
d.save('vqa','author-model.svg')
