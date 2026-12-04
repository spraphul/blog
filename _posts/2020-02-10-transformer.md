---
title : Breaking into Transformers 
---

The Transformer separates two jobs: representing the input sequence and generating an output sequence from it. The encoder builds a contextual representation for every input position. The decoder uses those representations together with the output prefix to predict the next token. This is the encoder–decoder architecture introduced in [*Attention Is All You Need*](https://arxiv.org/html/1706.03762v5), rather than the decoder-only arrangement often used for language modeling.

<figure>
  <img src="{{ '/img/technical/transformer/encoder-decoder.svg' | relative_url }}" width="900" height="1050" loading="lazy" alt="The original Transformer has a six-block encoder and a six-block decoder. Encoder self-attention and feed-forward layers produce memory. Masked decoder self-attention reads shifted outputs, cross-attention reads encoder memory, and a linear softmax head predicts the next token. Each sublayer is followed by a residual addition and layer normalization." />
  <figcaption>The original 2017 computation, redrawn from Figure 1 and Section 3 of Vaswani et al. Encoder memory supplies keys and values to the cross-attention sublayer in every decoder block. The repeated blocks exclude the input embeddings and output prediction head.</figcaption>
</figure>

## Following an input through the encoder

Token embeddings are combined with positional encodings so that the representation carries both content and position. Within each encoder block, multi-head self-attention lets every input position combine information from the input sequence. A position-wise feed-forward network then transforms each position independently, using the same parameters across positions.

The original architecture wraps each sublayer in a residual connection followed by layer normalization:

$$
\operatorname{LayerNorm}\left(x+\operatorname{Sublayer}(x)\right).
$$

This order matters when reading the diagram: normalization follows the residual addition. The paper uses six encoder blocks and six decoder blocks, with model width 512 in the base configuration. Those are the paper's choices, not requirements imposed by attention itself.

## Reading the input while generating an output

The decoder receives the output sequence shifted by one position. At training time, that shifted sequence comes from the target text. A causal mask prevents the self-attention computation for a prediction from inspecting later positions. Together, shifting and masking ensure that a position is trained to predict a token from its preceding output context.

A second attention sublayer connects the decoder to the encoder. Its queries come from the decoder representation, while its keys and values come from the final encoder representation. This allows the next-token prediction to depend on the full input as well as the known output prefix. A feed-forward sublayer completes the decoder block, and the final linear layer and softmax turn the decoder output into a distribution over the vocabulary.

At inference time, the model begins with a start symbol, predicts a token, appends it to the prefix, and repeats. Attention makes the training computation over known positions parallelizable; it does not make an unknown output sequence available all at once. Keeping that distinction in mind makes both the causal mask and the shifted inputs easier to understand.
