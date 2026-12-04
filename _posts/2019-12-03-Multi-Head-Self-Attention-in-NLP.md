---
title : Multi-Head Self Attention in NLP
---

Consider the word “bank” in “she sat on the river bank.” An embedding lookup gives “bank” a vector, but that lookup alone cannot incorporate “river.” A contextual representation needs a way to collect information from the surrounding words. Self-attention gives every position a direct, learned way to do that collection.

The operation has a simple core: score the available positions, turn those scores into weights, and combine the information stored at those positions. The interesting details are how the scores are learned, why the information used for scoring differs from the information being collected, and how several heads perform this operation together. This post works through those details before putting them back into the Transformer from [*Attention Is All You Need*](https://arxiv.org/html/1706.03762v5).

## A contextual vector for every position

Let $$X\in\mathbb{R}^{n\times D}$$ contain $$n$$ token representations, each with $$D=d_{\mathrm{model}}$$ features. We will leave out the batch dimension initially. An attention layer returns a new representation for every position, so it preserves the sequence length. It does not produce just one summary vector for the entire sentence.

At position $$i$$, the layer computes a weighted mixture of value vectors:

$$
z_i=\sum_{j=1}^{n}a_{ij}v_j.
$$

The first index identifies the position receiving information; the second identifies the position supplying it. Thus $$a_{ij}$$ answers how much position $$i$$ draws from position $$j$$. Different receiving positions generally use different weights. The representation at “bank” and the representation at “river” need not collect the same mixture, even though both can read the same sentence.

The weights depend on the input. Unlike a fixed averaging filter, attention can change what it gathers when the surrounding tokens change. Learning a useful weighting rule is part of training the whole model on its task.

## Queries, keys, and values

A self-attention head forms three projections:

$$
Q=XW^Q,\qquad K=XW^K,\qquad V=XW^V.
$$

A query describes what a position is looking for. A key describes a candidate position in coordinates suitable for comparison with that query. A value supplies the information to combine after the comparison. With $$W^Q,W^K\in\mathbb{R}^{D\times d_k}$$ and $$W^V\in\mathbb{R}^{D\times d_v}$$, the projected tensors have shapes $$(n,d_k)$$, $$(n,d_k)$$, and $$(n,d_v)$$.

Separate projections let the model learn different representations for selection and content. A position might be useful because of one feature, while contributing another feature to the result. There is also no requirement that the relation be symmetric: $$q_i^\top k_j$$ can differ from $$q_j^\top k_i$$ because queries and keys use different transformations. These vectors are learned through the training objective; no grammatical role is assigned to them in advance.

The matrix product $$QK^\top$$ computes all pairwise query/key scores. Its shape is $$(n,n)$$ because each of the $$n$$ queries is compared with each of the $$n$$ keys. Scaling and normalizing those scores gives

$$
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.
$$

Softmax is applied separately to each row, across the key dimension. Writing the scaled score as $$s_{ij}$$ makes the normalization explicit:

$$
a_{ij}=\frac{\exp(s_{ij})}{\sum_{r=1}^{n}\exp(s_{ir})}.
$$

Before any attention dropout, the entries in a row are nonnegative and sum to one. Multiplying this $$(n,n)$$ weight matrix by the $$(n,d_v)$$ value matrix gives an $$(n,d_v)$$ result. Softmax is essential here: raw dot products can be negative or have arbitrary scale, while the normalized weights define a controlled mixture of the values.

## One attention row, with actual numbers

Take one query and three key/value pairs. These are deliberately small, chosen numbers so that the arithmetic is visible:

$$
q=[1,0],\qquad
K=\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix},\qquad
V=\begin{bmatrix}2&0\\0&2\\2&2\end{bmatrix}.
$$

The dot products are $$qK^\top=[1,0,1]$$. Since $$d_k=2$$, the scaled scores are approximately $$[0.7071,0,0.7071]$$. Their exponentials are $$[2.0281,1,2.0281]$$, with sum 5.0562. Dividing by that sum produces weights of approximately $$[0.4011,0.1978,0.4011]$$.

The output is therefore

$$
\begin{aligned}
z&\approx0.4011[2,0]+0.1978[0,2]+0.4011[2,2]\\
&\approx[1.6044,1.1978].
\end{aligned}
$$

The third value contributes to both coordinates. Although the second key had a zero dot product, its value still receives positive weight: softmax exponentiates zero to one. A score of zero means neither exclusion nor zero probability. To prohibit access to a position, we need a mask.

This example also separates weights from outputs. The attention weights have three entries because there are three candidate positions. The output has two entries because each value has two features. A plot of attention weights shows the routing coefficients; the actual representation also depends on the value vectors and the transformations that follow them.

## Why divide by the square root?

A dot product adds $$d_k$$ coordinate-wise products. Under the illustrative assumption that query and key coordinates are independent, zero-mean variables with unit variance, the dot product has variance $$d_k$$. Its typical magnitude therefore grows like $$\sqrt{d_k}$$. Dividing by that quantity keeps the variance of the score around one under those assumptions. This is the argument given in [Section 3.2.1 of the paper](https://arxiv.org/html/1706.03762v5#S3.SS2.SSS1).

The practical concern is the softmax. For scores $$[1,0,1]$$, the weights are roughly $$[0.422,0.155,0.422]$$. Multiplying those scores by ten changes the weights to roughly $$[0.500,0.000023,0.500]$$. The second candidate has effectively disappeared, and derivatives involving that small probability become small too. Scaling addresses dimension-driven growth before softmax. Learned representations need not satisfy the simplifying variance assumptions exactly, and the layer can still learn sharp attention when that helps its objective.

## Masks change which information is available

In an encoder, a valid input position can normally attend to every valid source position. In a causal decoder, position $$i$$ may attend only to positions $$j\leq i$$. Add a mask with zero at permitted entries and negative infinity at blocked entries to the scores before softmax:

$$
A=\operatorname{softmax}\left(QK^\top/\sqrt{d_k}+M\right).
$$

For the first position in our three-position example, a causal mask changes the score row to $$[0.7071,-\infty,-\infty]$$. The weights become exactly $$[1,0,0]$$, and the output is $$[2,0]$$. Masking changes the normalization: all probability is redistributed among allowed positions. Zeroing selected probabilities after softmax without renormalizing would produce a different computation.

A padding mask excludes artificial tokens used to make a batch rectangular. It serves a different purpose from the causal mask and may be needed alongside it. Every real query should retain at least one valid key. In a straightforward softmax implementation, a row containing only negative infinities leads to undefined normalization.

Here is a small NumPy implementation that exposes those steps. `allowed=True` means that a query/key pair may participate. It intentionally supports one unbatched head so that the matrix operations remain easy to inspect.

```python
import numpy as np

def attention(q, k, v, allowed=None):
    scores = (q @ k.T) / np.sqrt(q.shape[-1])
    if allowed is not None:
        allowed = np.asarray(allowed, dtype=bool)
        if allowed.shape != scores.shape:
            raise ValueError("Mask must match query-by-key scores")
        if not allowed.any(axis=-1).all():
            raise ValueError("Every query needs at least one valid key")
        scores = np.where(allowed, scores, -np.inf)
    scores = scores - scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights = weights / weights.sum(axis=-1, keepdims=True)
    return weights @ v, weights

q = np.array([[1., 0.], [0., 1.], [1., 1.]])
k = q.copy()
v = np.array([[2., 0.], [0., 2.], [2., 2.]])

out, weights = attention(q, k, v)
causal = np.tril(np.ones((3, 3), dtype=bool))
causal_out, causal_weights = attention(q, k, v, causal)

np.testing.assert_allclose(weights.sum(axis=-1), 1.)
np.testing.assert_allclose(out[0], [1.604448, 1.197776], atol=1e-6)
np.testing.assert_allclose(causal_weights[0], [1., 0., 0.])
np.testing.assert_allclose(causal_out[0], [2., 0.])
```

Subtracting each row's maximum keeps exponentials from overflowing. It preserves the probabilities because the same factor is canceled from the numerator and denominator of every entry in that row. `axis=-1` makes the normalization run over keys. Using the wrong axis is a subtle bug: the resulting tensor can have the expected shape while representing a different operation.

## Several learned views of the same sequence

One head uses one attention distribution per query to combine all its value features. Suppose a position needs information from two different parts of a sentence. A single weighted mixture may blend those sources in a way that makes their separate contributions hard to preserve. Multiple heads provide several independently learned mixtures, which the next projection can combine.

Each head has its own query, key, and value projections. Every projection can use all coordinates of the input representation. Implementations often pack these projections into larger matrices and reshape their outputs, but that reshape happens after the learned projection. It does not assign a fixed slice of the original embedding to each head.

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

The concatenation preserves each head's output in a different group of coordinates. The output projection $$W^O\in\mathbb{R}^{hd_v\times D}$$ then mixes those coordinates and returns the model width needed for the residual connection. The original base Transformer uses $$h=8$$ and $$d_k=d_v=64$$ for $$D=512$$. Splitting the projected width across heads keeps the total width at 512 instead of making eight separate 512-wide outputs. The construction appears in [Section 3.2.2](https://arxiv.org/html/1706.03762v5#S3.SS2.SSS2).

Adding the batch dimension makes the usual implementation layout clear:

| Quantity | Shape for self-attention |
|---|---|
| Input representations | $$(B,n,D)$$ |
| Packed query projection, before splitting | $$(B,n,hd_k)$$ |
| Queries and keys, after splitting and transposing | $$(B,h,n,d_k)$$ |
| Values | $$(B,h,n,d_v)$$ |
| Scores and attention weights | $$(B,h,n,n)$$ |
| Per-head output | $$(B,h,n,d_v)$$ |
| Concatenated output, after transposing back | $$(B,n,hd_v)$$ |
| Final projected output | $$(B,n,D)$$ |

The matrix multiplication acts on the last two dimensions, independently for every batch item and head. Merging the heads requires returning the sequence dimension ahead of the head dimension before reshaping. Otherwise, a reshape can silently mix coordinates belonging to different positions.

For example, PyTorch provides the projections and head operations in [`nn.MultiheadAttention`](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html):

```python
import torch
from torch import nn

x = torch.randn(2, 3, 8)  # Two sequences, three positions, eight features.
mha = nn.MultiheadAttention(8, 2, dropout=0.0, batch_first=True)
blocked = torch.ones(3, 3, dtype=torch.bool).triu(diagonal=1)
out, weights = mha(
    x, x, x, attn_mask=blocked,
    need_weights=True, average_attn_weights=False,
)
# out: (2, 3, 8); weights: (2, 2, 3, 3)
```

Passing `x` three times supplies the source for the query, key, and value projections; the module learns those projections internally. `average_attn_weights=False` keeps the head dimension visible. These randomly initialized weights illustrate the interface, not learned linguistic behavior. Setting `need_weights=False` avoids requesting attention maps when only the output is needed.

Watch the Boolean convention: `True` means blocked in `nn.MultiheadAttention`, whereas it means allowed in the NumPy helper above and in PyTorch's lower-level [`scaled_dot_product_attention`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html). That lower-level function expects already projected queries, keys, and values. It also takes an explicit dropout probability; pass zero during evaluation when calling it directly.

## Giving the model position information

Self-attention without a mask or positional signal is permutation equivariant: if we reorder the input rows, its output rows reorder the same way. To see why, let $$P$$ be a permutation matrix. The new projections are $$PQ$$, $$PK$$, and $$PV$$. Their score matrix is $$P(QK^\top)P^\top$$, so its rows and columns are reordered consistently. Row-wise softmax preserves that reordering, and multiplying by $$PV$$ gives the correspondingly reordered output.

This property is useful for sets, but language needs order. The original Transformer adds a positional encoding to each token embedding before entering the stack:

$$
\begin{aligned}
PE_{(pos,2i)}&=\sin\left(\frac{pos}{10000^{2i/d_{\mathrm{model}}}}\right),\\
PE_{(pos,2i+1)}&=\cos\left(\frac{pos}{10000^{2i/d_{\mathrm{model}}}}\right).
\end{aligned}
$$

Each sine/cosine pair changes at its own frequency. Moving by a fixed number of positions corresponds to a fixed rotation within each pair, which makes relative offsets accessible through linear relationships. Addition keeps the representation width unchanged, and the later query/key projections can respond jointly to token content and position. [Section 3.5 gives the original construction and motivation.](https://arxiv.org/html/1706.03762v5#S3.SS5)

## Where this operation fits, and what it costs

“Self” refers to the origin of the inputs: queries, keys, and values come from the same sequence. In encoder–decoder cross-attention, the decoder supplies queries and the encoder supplies keys and values. With target length $$T$$ and source length $$S$$, the weight tensor becomes $$(B,h,T,S)$$. The arithmetic is unchanged; each target position now gathers information from source positions.

Attention gives positions a direct path to one another, and all score rows can be computed together when the sequence is known. This replaces the sequential dependency between recurrent hidden states during training. Autoregressive generation still needs to choose a token before the next prefix is available. Caching earlier keys and values reduces repeated work during generation, but does not remove that dependency.

Dense attention also has a cost. Its score and weighted-value products require work proportional to $$n^2D$$ when total head width is fixed at $$D$$; the learned projections add work proportional to $$nD^2$$. An explicitly stored attention tensor for one sequence, eight heads, and 1024 positions contains $$8\times1024^2$$ numbers. At four bytes each, that tensor alone occupies 32 MiB. Doubling the length quadruples it to 128 MiB, before accounting for other activations or gradients. Efficient kernels can avoid materializing the full matrix, but the pairwise computation explains why long sequences deserve special attention.

Inside a Transformer block, the attention output returns to the residual stream and is followed by a position-wise feed-forward transformation. Attention decides how information moves between positions; the feed-forward network transforms the collected features at each position. Following both operations, together with normalization and masking, gives the complete architecture described in [Breaking into Transformers]({% post_url 2020-02-10-transformer %}).
