# Technical diagram sources

The generators below create native SVG diagrams with an embedded Lato font.
They describe algorithms and architecture; they do not synthesize experimental
measurements. Run them from any directory with Python 3. The shared drawing
primitives are in `legacy_svg.py`, and the font and its license are in `fonts/`.

| Generator | Source |
| --- | --- |
| `human-edit/build_figure.py` | [SALT, EMNLP 2023](https://aclanthology.org/2023.emnlp-main.158/) and [October 2023 manuscript](https://arxiv.org/html/2310.05857v2) |
| `unsupervised-segmentation/build_figures.py` | [Kanezaki, ICASSP 2018](https://kanezaki.github.io/pytorch-unsupervised-segmentation/ICASSP2018_kanezaki.pdf); [Tsai et al., CVPR 2018](https://arxiv.org/abs/1802.10349) |
| `vqa/build_figures.py` | Author's [image encoder](https://gist.github.com/spraphul/dcb28162e6d2db5460da351d267017ba), [question encoder](https://gist.github.com/spraphul/0aa84b5c86c51d99172d6746735339c2), [decoder](https://gist.github.com/spraphul/fb253c1f76393da77e7486f46e4a2bd2) and [model assembly](https://gist.github.com/spraphul/9740fa702d3aa12f26051e73b6c16a40) |
| `multi-head-self-attention/build_figures.py` | [Vaswani et al., 2017, sections 3.2 and 3.5](https://arxiv.org/html/1706.03762v5) |
| `transformer/build_figures.py` | [Vaswani et al., 2017, section 3.1](https://arxiv.org/html/1706.03762v5) |
| `page-rank/build_figures.py` | Original post's six-node graph; [Brin and Page, 1998](https://snap.stanford.edu/class/cs224w-readings/Brin98Anatomy.pdf) |
| `handwriting/build_figures.py` | [Bishop, 1994](https://publications.aston.ac.uk/id/eprint/373/1/NCRG_94_004.pdf); [Graves, 2013](https://arxiv.org/abs/1308.0850) |
| `bidaf/build_figures.py` | [Seo et al., ICLR 2017](https://arxiv.org/html/1611.01603v6) |

For example:

```sh
python3 figure_sources/bidaf/build_figures.py
python3 figure_sources/bidaf/attention_reference.py
```

The first command writes `img/technical/bidaf/attention-flow.svg`. The second
requires NumPy and checks the uniform-attention solution and exclusion of padded
tokens. The PageRank generator computes the displayed ranks and writes
`page-rank/example-ranks.json`. The two-link handwriting example is constructed
analytically from unit-length links, not fitted to measurements.

`handwriting/model_reference.py` contains the illustrative TensorFlow/Keras
model and likelihood implementation. It requires TensorFlow to run. No trained
checkpoint or training dataset is included, and it does not reproduce the
historical two-epoch plot by itself.

Three empirical images are preserved byte-for-byte because their underlying
arrays are not supplied: the segmentation comparison, the handwriting trial,
and the published BiDAF attention visualization. Each corresponding directory
contains `preserved-evidence.json`, recording the original URL, local path and
SHA-256 digest. Those assets are original evidence, not reconstructed plots.
