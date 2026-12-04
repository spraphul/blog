---
title : Multi-Head Self Attention in NLP
---

A recurrent network processes a sequence through a chain of hidden states. That ordering gives it a natural account of sequence history, but also makes each state depend on an earlier computation. The Transformer in [Vaswani et al.'s *Attention Is All You Need*](https://arxiv.org/html/1706.03762v5) replaces recurrence with attention and position-wise feed-forward layers. During training, positions within a sequence can be processed in parallel. The central operation is a learned weighted combination of other positions.

## Queries, keys, and values

Let $$X\in\mathbb{R}^{n\times d_{\mathrm{model}}}$$ contain one representation per input position. A self-attention head forms three projections:

$$
Q=XW^Q,\qquad K=XW^K,\qquad V=XW^V.
$$

A query describes what one position is looking for, a key is used to score a candidate position, and a value supplies the information to combine. These are learned numerical representations; a head is not assigned a particular grammatical role in advance. The scores are normalized across the available keys:

$$
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.
$$

Each row of the softmax matrix sums to one, and its weighted combination of value vectors becomes the output at the corresponding query position. The scaling factor matters because dot products tend to grow with the key dimension. Dividing by $$\sqrt{d_k}$$ limits that growth before the softmax. When queries, keys, and values all originate from the same sequence, the operation is self-attention. In encoder–decoder attention, the decoder supplies queries while the encoder supplies keys and values.

## Several learned views of the same sequence

Multi-head attention repeats this computation with separate learned projection matrices. Each head can mix all coordinates of the input embedding. It is therefore misleading to describe the method as simply cutting the original word vector into fixed chunks: implementations may reshape projected tensors into heads, but the learned projection comes first.

<figure>
  <img src="{{ '/img/technical/multi-head-self-attention/learned-heads.svg' | relative_url }}" width="900" height="800" loading="lazy" alt="The input sequence enters separate learned query, key and value projections for two illustrated heads. Each head computes scaled dot-product attention. Their outputs are concatenated and passed through a learned output projection." />
  <figcaption>Computation reconstructed from Sections 3.2.1–3.2.2 of Vaswani et al. The drawing illustrates two of the h heads; it is an architecture schematic, not an observed attention map.</figcaption>
</figure>

The full operation is

$$
\begin{aligned}
\mathrm{head}_i&=\operatorname{Attention}
(XW_i^Q,XW_i^K,XW_i^V),\\
\operatorname{MultiHead}(X)&=
\operatorname{Concat}(\mathrm{head}_1,\ldots,\mathrm{head}_h)W^O.
\end{aligned}
$$

The final projection $$W^O$$ mixes the concatenated outputs. The original base Transformer uses eight heads with key and value dimension 64 for a model dimension of 512. Different heads can learn different patterns of interaction, but their usefulness has to be established by the trained model and its evaluation. A drawing of two plausible attention patterns alone would not demonstrate an improvement.

## Giving the model position information

Self-attention on its own does not identify the order of the input positions. If the rows of the input are permuted, the corresponding unmasked output rows are permuted too. The Transformer therefore adds positional encodings to token embeddings before the encoder and decoder stacks. The original sinusoidal construction is

$$
\begin{aligned}
PE_{(pos,2i)}&=\sin\left(\frac{pos}{10000^{2i/d_{\mathrm{model}}}}\right),\\
PE_{(pos,2i+1)}&=\cos\left(\frac{pos}{10000^{2i/d_{\mathrm{model}}}}\right).
\end{aligned}
$$

Different dimensions use different frequencies. The bounded values are convenient, but the important structure is the set of frequencies and their relationship across positions. The paper motivates this choice partly through the ability to express a fixed positional offset as a linear transformation of the sinusoidal coordinates; it also evaluates learned positional embeddings. [Section 3.5 gives the construction.](https://arxiv.org/html/1706.03762v5#S3.SS5)

Attention supplies interactions between positions, while the positional signal makes order available to those interactions. Together with feed-forward layers, residual connections, and normalization, this gives the Transformer its sequence-processing architecture. The gain in parallelism concerns training on known sequences. Autoregressive generation still produces a new output token after the preceding output has been generated.
