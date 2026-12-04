---
title : Breaking into Transformers 
---

The Transformer diagram is easier to follow when there is a sentence moving through it. Suppose the input is “I like tea” and the desired output is “J'aime le thé.” The model has to represent the English sentence, decide which French token comes first, and keep making decisions until the translation is finished. Some decisions depend on the source sentence; others depend on what the model has already written. The two halves of the architecture give these dependencies somewhere to live.

The encoder produces one contextual vector for every input position. The decoder reads those vectors together with the output prefix and predicts the next token. This is the encoder–decoder Transformer introduced in [Vaswani et al.'s *Attention Is All You Need*](https://arxiv.org/html/1706.03762v5). I will follow that original architecture, including its post-normalization blocks, and connect the diagram to the tensors that an implementation actually receives.

The useful question at each stage is: **what information can this position use, and what shape does its representation have?** Once those two things stay visible, the architecture becomes a sequence of fairly small operations.

<figure>
  <img src="{{ '/img/technical/transformer/encoder-decoder.svg' | relative_url }}" width="900" height="1050" loading="lazy" alt="The original Transformer has a six-block encoder and a six-block decoder. Encoder self-attention and feed-forward layers produce memory. Masked decoder self-attention reads shifted outputs, cross-attention reads encoder memory, and a linear softmax head predicts the next token. Each sublayer is followed by a residual addition and layer normalization." />
  <figcaption>The original 2017 computation, redrawn from Figure 1 and Section 3 of Vaswani et al. Encoder memory supplies keys and values to the cross-attention sublayer in every decoder block. The repeated blocks exclude the input embeddings and output prediction head.</figcaption>
</figure>

## The prediction problem comes first

Let the input tokens be $$x_1,\ldots,x_S$$ and the output tokens be $$y_1,\ldots,y_T$$. The model assigns the output a probability by multiplying its next-token probabilities:

$$
p(y_1,\ldots,y_T\mid x)
=\prod_{t=1}^{T}p(y_t\mid y_1,\ldots,y_{t-1},x).
$$

This factorization explains much of the diagram. Every prediction may depend on the entire input $$x$$, but only on earlier output tokens. The encoder can therefore read the source in both directions. The decoder needs a restriction on which target positions it can read. An end-of-sequence token is one of the targets, so predicting when to stop is part of the same problem.

For readability, imagine that each word in our example is one token. A real tokenizer can divide words into smaller pieces; the network works on token IDs either way. Source and target lengths need not match, and a generated token need not correspond to exactly one source token. These facts are why it is useful to keep a whole sequence of encoder vectors available to the decoder.

I will write tensors with the batch dimension first. If a batch contains $$B$$ examples padded to source length $$S$$, the source IDs have shape $$(B,S)$$. Embedding lookup changes that to $$(B,S,D)$$, where $$D=d_{\mathrm{model}}$$ is the representation width. In the original base configuration, $$D=512$$. The sequence dimension survives the entire encoder stack: the encoder does not collapse the sentence into a single vector.

## Tokens need content and position

An embedding table has one learned row per vocabulary item. Looking up the ID for “tea” retrieves its row. At this point, “tea” has the same embedding wherever it appears. Context arrives later through attention, and position has to be supplied separately.

Consider “the dog chased the cat” and “the cat chased the dog.” The inventory of tokens is identical, but their roles differ. Unmasked self-attention without positional information responds to a permutation by permuting its output rows. It has no built-in recurrence that tells it which token came first. Adding a positional vector gives the subsequent projections access to order while preserving width $$D$$.

The original input representation is

$$
X_{pos}=\sqrt{D}\,E[x_{pos}]+PE_{pos}.
$$

The embedding is scaled before the positional vector is added, and dropout is applied to their sum during training. The sinusoidal positional encoding uses a different frequency for each pair of coordinates:

$$
\begin{aligned}
PE_{(pos,2i)}&=\sin\left(pos/10000^{2i/D}\right),\\
PE_{(pos,2i+1)}&=\cos\left(pos/10000^{2i/D}\right).
\end{aligned}
$$

At position zero, each sine coordinate is zero and each cosine coordinate is one. As position increases, some pairs change quickly and others slowly. Together they provide a position-dependent pattern at several scales. A fixed offset rotates each sine/cosine pair by a fixed angle, which gives a linear relationship between the encodings at two positions separated by that offset. The construction is described in [Section 3.5 of the paper](https://arxiv.org/html/1706.03762v5#S3.SS5). Being able to calculate an encoding at a longer position does not, by itself, establish that a trained model will handle longer sentences well.

## One encoder block, followed carefully

The first sublayer lets each source position gather information from the source sequence. From its input $$X$$, one attention head computes queries $$Q=XW^Q$$, keys $$K=XW^K$$, and values $$V=XW^V$$. A query selects information, a key supplies a representation against which to score that selection, and a value contains the information that gets combined.

$$
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.
$$

Here $$d_k$$ is the width of a query or key vector. Dot products tend to grow in magnitude as that width increases; dividing by its square root keeps the scores from becoming excessively large under the usual unit-variance intuition. Softmax exponentiates each row's scores and divides by their sum, producing nonnegative weights that add to one across key positions. A row of weights answers: for this query position, how should information from the available source positions be mixed? Multiplication by $$V$$ performs that mixture. The output still has one row per query position. A representation at “like” can therefore incorporate information from “I” and “tea” without moving along a recurrent chain.

For the base configuration, eight heads each use key and value width 64. Their outputs are concatenated to width 512 and mixed by an output projection. Each head has its own learned projections, so it can form its own compatibility scores and value representation. The heads are learned views of the same input. My [attention walkthrough]({% post_url 2019-12-03-Multi-Head-Self-Attention-in-NLP %}) works through these scores numerically.

The attention output then enters a residual addition and layer normalization. Including the original residual dropout, the two sublayers of an encoder block are

$$
\begin{aligned}
U&=\operatorname{LayerNorm}\left(X+
\operatorname{Dropout}(\operatorname{MultiHead}(X,X,X))\right),\\
Z&=\operatorname{LayerNorm}\left(U+
\operatorname{Dropout}(\operatorname{FFN}(U))\right).
\end{aligned}
$$

The residual path carries the existing representation forward while the sublayer adds an update. Keeping the same width makes that addition possible. Layer normalization computes statistics across the features of each individual position, then applies learned scale and bias parameters. It does not normalize by pooling together the source positions or different examples in the batch.

The order here is **add, then normalize**. This is the post-norm arrangement in [the original encoder and decoder stacks](https://arxiv.org/html/1706.03762v5#S3.SS1). A pre-norm implementation moves normalization before the attention or feed-forward operation, so checking where normalization occurs is essential when comparing code with this diagram.

The feed-forward network is

$$
\operatorname{FFN}(u)=\max(0,uW_1+b_1)W_2+b_2.
$$

In the base model, $$W_1$$ maps 512 features to 2048 and $$W_2$$ maps them back to 512. ReLU introduces a nonlinearity between the two projections. Without a nonlinear operation, the two affine transformations could be combined into one. The wider intermediate representation gives the network more coordinates in which to transform the features gathered by attention.

The same feed-forward parameters are applied to every position in a block. Consequently, this sublayer mixes features within a position; attention supplies the communication between positions. Stacking blocks alternates those two kinds of computation. The six encoder blocks have the same structure but separate parameters. After the last block, the memory tensor $$M$$ has shape $$(B,S,512)$$, with each row now depending on the source context.

## Why the target must be shifted and masked

During training, both the source sentence and the correct target sentence are available. For the toy translation, the decoder input and the desired predictions line up as follows:

| Position | Decoder input | Target to predict | Visible decoder inputs |
|---|---|---|---|
| 0 | `<bos>` | J'aime | `<bos>` |
| 1 | J'aime | le | `<bos>`, J'aime |
| 2 | le | thé | `<bos>`, J'aime, le |
| 3 | thé | `<eos>` | `<bos>`, J'aime, le, thé |

This is teacher forcing: the prefix supplied during training comes from the reference translation. Shifting places the previous token at the position that predicts the next one. The causal mask enforces the visible-prefix column of the table. Both are needed. Without shifting, a position could directly read the token it is meant to predict. Without masking, it could read that token at the next input position.

For four positions, the additive mask is

$$
C=\begin{bmatrix}
0&-\infty&-\infty&-\infty\\
0&0&-\infty&-\infty\\
0&0&0&-\infty\\
0&0&0&0
\end{bmatrix}.
$$

It is added to the scaled attention scores before softmax. An entry of negative infinity produces zero probability at that key position. The diagonal is allowed because the token at the current decoder input position is already part of the prefix. The target being predicted is one step ahead.

Even with this restriction, training can compute every row in parallel. All input embeddings are already known, and a matrix mask specifies the allowed connections. At deeper layers, earlier positions still cannot carry information from future positions because the same causal restriction is applied in every decoder block. Thus the whole stack respects the next-token factorization.

Padding requires a separate mask. Padding tokens make different-length examples fit into a rectangular batch; they are not sentence content. A key-padding mask prevents other positions from attending to those artificial keys. The loss must also ignore padded target labels. Masking padding as keys does not automatically remove the outputs at padded query positions.

## Cross-attention connects the two sequences

After masked self-attention, each decoder position has a representation of its available target prefix. Cross-attention uses that representation to read the encoder memory:

$$
Q=HW^Q,\qquad K=MW^K,\qquad V=MW^V.
$$

Here $$H$$ denotes the decoder representation entering this sublayer. For one head, queries have shape $$(B,T,64)$$, while keys and values have shape $$(B,S,64)$$. The attention matrix therefore has shape $$(B,T,S)$$. There is a distribution over source positions for every target position, even when $$T\ne S$$.

At the position predicting “thé,” the decoder can combine its French prefix with information from the English sentence. The attention distribution is learned through the translation objective; it need not be a one-to-one word alignment. Source padding is excluded, but there is no triangular restriction over valid source tokens because the whole source is available before generation starts.

Each decoder block follows masked self-attention with cross-attention and then the feed-forward network. Each of these three sublayers has its own residual addition and normalization. Every decoder block reads the final encoder memory, using its own projection parameters. Six decoder blocks produce a tensor of shape $$(B,T,512)$$.

## From decoder vectors to a training loss

A vocabulary projection converts each final decoder vector into one logit per target vocabulary item:

$$
\ell_t=h_tW_{\mathrm{vocab}}+b,
\qquad
p(y_t=v\mid y_{<t},x)
=\frac{\exp(\ell_{t,v})}{\sum_u\exp(\ell_{t,u})}.
$$

If the target vocabulary has $$V_{\mathrm{tgt}}$$ items, the logits have shape $$(B,T,V_{\mathrm{tgt}})$$. A basic loss is the average negative log-probability assigned to the correct non-padding targets:

$$
\mathcal{L}
=-\frac{1}{N}\sum_{(b,t)\,\mathrm{valid}}
\log p(y_{b,t}\mid y_{b,<t},x_b).
$$

Here $$N$$ counts all non-padding target positions across the batch. For example, assigning probability 0.25 to a correct token contributes $$-\log(0.25)\approx1.386$$ to this loss; assigning 0.8 contributes about 0.223. Lowering the loss encourages the correct token's probability to increase. Gradients pass back through the vocabulary projection, decoder, cross-attention, and encoder, including the query/key/value projections that determine where information is gathered.

This plain cross-entropy objective is a useful starting point for an implementation. The paper's training recipe additionally uses label smoothing, residual dropout, and an Adam learning-rate schedule with warmup. Those choices belong to [the training procedure](https://arxiv.org/html/1706.03762v5#S5), alongside the architecture, when reproducing the original experiment.

## Wiring the tensors in PyTorch

The following sketch makes the boundary around `nn.Transformer` explicit. The module takes embedded sequences and returns decoder features; tokenization, positional encoding, the vocabulary projection, and the loss sit around it. Its [official documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.Transformer.html) specifies the batch layout, post-norm option, and mask arguments used here.

```python
import math
import torch
from torch import nn
from torch.nn import functional as F

D, VOCAB, PAD = 512, 100, 0
embedding = nn.Embedding(VOCAB, D, padding_idx=PAD)
input_dropout = nn.Dropout(0.1)
transformer = nn.Transformer(
    d_model=D, nhead=8,
    num_encoder_layers=6, num_decoder_layers=6,
    dim_feedforward=2048, dropout=0.1,
    activation="relu", batch_first=True, norm_first=False,
)
# Remove the extra final norms supplied by this convenience module.
# Each post-norm block already normalizes its own output.
transformer.encoder.norm = None
transformer.decoder.norm = None
head = nn.Linear(D, VOCAB, bias=False)
head.weight = embedding.weight  # A shared source/target vocabulary.

def embed(ids):
    x = embedding(ids) * math.sqrt(D)
    position = torch.arange(ids.size(1), device=x.device)[:, None]
    frequency = torch.exp(
        torch.arange(0, D, 2, device=x.device, dtype=x.dtype)
        * (-math.log(10000.0) / D)
    )
    pe = x.new_zeros(ids.size(1), D)
    pe[:, 0::2] = torch.sin(position * frequency)
    pe[:, 1::2] = torch.cos(position * frequency)
    return input_dropout(x + pe[None, :, :])

# Illustrative IDs: 0 is padding, 1 is <bos>, 2 is <eos>.
src_ids = torch.tensor([[4, 5, 6, 2, 0]])
target = torch.tensor([[1, 7, 8, 9, 2, 0]])
tgt_ids, labels = target[:, :-1], target[:, 1:]
T = tgt_ids.size(1)
blocked = torch.ones(T, T, dtype=torch.bool).triu(diagonal=1)
src_padding = src_ids.eq(PAD)

hidden = transformer(
    embed(src_ids), embed(tgt_ids),
    tgt_mask=blocked,
    src_key_padding_mask=src_padding,
    tgt_key_padding_mask=tgt_ids.eq(PAD),
    memory_key_padding_mask=src_padding,
)
logits = head(hidden)  # (batch, target length, vocabulary)
loss = F.cross_entropy(
    logits.reshape(-1, VOCAB), labels.reshape(-1),
    ignore_index=PAD,
)
```

The shared embedding and output weights assume a shared vocabulary, as in the paper's weight-sharing setup. The tiny IDs are only there to expose the data flow. A training program would wrap these components in a module, build batches from a tokenizer, register its parameters with an optimizer, and repeatedly update them using the loss. This sketch uses plain cross-entropy and does not reproduce the paper's training run.

A few details prevent common implementation errors. `batch_first=True` matches the shapes used throughout this article. `norm_first=False` preserves the post-norm order inside each block. The two explicit assignments remove PyTorch's additional final stack normalizations so the stack matches the diagram. In this API, a Boolean mask entry of `True` means blocked, so the strictly upper triangle excludes future target positions. The source padding mask appears twice because both encoder self-attention and decoder cross-attention read source keys. Finally, `cross_entropy` takes raw logits, so no explicit softmax is applied before the loss.

## What changes when generating a translation?

At inference, the reference target is unavailable. Encode the source once, initialize the target prefix with `<bos>`, and run the decoder on that prefix. Use the last decoder position's logits to select a token, append it, and repeat until `<eos>` or a length limit. Greedy decoding chooses the largest logit at each step. Beam search maintains several partial translations and compares their accumulated scores. These are decoding decisions around the same conditional probabilities.

The training forward pass can evaluate all known prefixes together; generation must wait for each selected token before constructing the next prefix. A correct but simple implementation reruns the decoder over the entire growing prefix. A more efficient implementation caches each layer's past self-attention keys and values. Causality means those past states do not change when a new token is appended. Encoder memory, and its cross-attention projections for each decoder layer, can also be reused. The basic `nn.Transformer` interface above does not expose a key/value cache.

Dropout should be disabled for generation by putting the containing model in evaluation mode, and gradients can be disabled as well. More fundamentally, the prefix now contains the model's own choices. An early mistake can change the context for later predictions, even though training supplied correct prefixes.

The same attention machinery also supports other arrangements. An encoder-only model keeps the bidirectional source-processing stack. A standard decoder-only language model uses causal self-attention over one sequence and omits the separate encoder and its cross-attention. In the encoder–decoder model followed here, the distinction remains useful all the way through: source representations are prepared once, while target representations are built under a causal constraint and repeatedly consult that source memory.
