"""Rebuild the original post-normalization encoder–decoder computation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from legacy_svg import Diagram

d=Diagram(1050,'The 2017 Transformer encoder and decoder','An encoder turns input tokens into memory. The decoder reads shifted output tokens with a causal mask, attends to encoder memory, and predicts the next token. Residual connections followed by layer normalization surround every attention and feed-forward sublayer. Each stack repeats its block six times in the original model.','https://arxiv.org/html/1706.03762v5#S3.SS1')
d.text(230,48,'Encoder');d.text(675,48,'Decoder')
for x,label in [(50,'Input tokens'),(495,'Shifted output tokens')]:
    d.box(x,90,360,60,label);d.path(f'M{x+180} 150V195')
    d.box(x,195,360,70,'Embedding + position')
    d.path(f'M{x+180} 265V276',arrow=False)
    d.path(f'M{x+180} 314V325')
d.text(230,304,'Repeat encoder block × 6',fill='#bfbfbf')
d.text(675,304,'Repeat decoder block × 6',fill='#bfbfbf')
d.box(50,325,360,90,'Multi-head self-attention\nResidual + layer norm')
d.path('M230 415V465')
d.box(50,465,360,90,'Position-wise feed-forward\nResidual + layer norm')
d.path('M230 555V645');d.box(50,645,360,70,'Encoder memory')
d.box(495,325,360,90,'Masked self-attention\nResidual + layer norm')
d.path('M675 415V465')
d.box(495,465,360,90,'Encoder–decoder attention\nResidual + layer norm')
d.path('M410 680H452V510H495')
d.text(230,765,'Memory supplies keys\nand values to the decoder.',fill='#bfbfbf')
d.path('M675 555V605')
d.box(495,605,360,90,'Position-wise feed-forward\nResidual + layer norm')
d.path('M675 695V805');d.box(495,805,360,70,'Linear + softmax')
d.path('M675 875V925');d.box(495,925,360,70,'Next-token probabilities')
d.text(230,854,'Each decoder position sees\nonly the known output prefix.',fill='#bfbfbf')
d.save('transformer','encoder-decoder.svg')
