---
title : Generating Handwritten Sequences Using LSTMs and Mixed Density Networks
---

A handwriting generator must choose a plausible continuation of a pen trajectory. Predicting only the average next position is often insufficient: at a junction, several directions may be valid, and their average may correspond to none of them. Alex Graves's [Generating Sequences With Recurrent Neural Networks](https://arxiv.org/abs/1308.0850) addresses this problem by combining a recurrent network with a mixture density output. The recurrent state represents the history; the output distribution represents several possible next movements.

Here I consider unconditional generation: the model learns patterns in stroke sequences and produces new trajectories without being told which text to write. This is distinct from the paper's text-conditioned handwriting synthesis. My small implementation explores the distributional idea, rather than reproducing the full experimental system.

### Why predict a distribution?

A stroke sequence can be stored as triples $$x_t=(b_t,\Delta x_t,\Delta y_t)$$. The two offsets describe movement relative to the preceding point, while $$b_t=1$$ marks a pen lift after that point. This is the storage order used here; the meaning of the three fields matters more than their arrangement. Drawing the sequence requires accumulating the offsets and breaking the line at pen lifts.

The reason to use a mixture is multimodality, not an assumption that ordinary neural networks require time-invariant data. Squared-error regression estimates a conditional mean. When two quite different outcomes are plausible, that mean can lie between them. A familiar geometric example is an arm with two links: the same endpoint may be reached with the elbow above or below the line to the target.

![Two unit-link arms reach the same endpoint through elbows at coordinates (0.6, 0.8) and (0.6, -0.8).]({{ '/img/technical/handwriting/two-solutions.svg' | relative_url }})

*An analytic illustration of a multimodal inverse problem, motivated by [Bishop's mixture density network report](https://publications.aston.ac.uk/id/eprint/373/1/NCRG_94_004.pdf). The two configurations are constructed geometrically; this is not a learned prediction or experimental result.*

A mixture density network lets a neural network predict the parameters of a conditional probability distribution. For handwriting, Graves uses a mixture of correlated bivariate Gaussians for the displacement and a Bernoulli distribution for the pen-up event. The recurrent network changes these parameters as the stroke history develops.

### From recurrent state to the next stroke

An LSTM maintains a cell state through additive updates controlled by gates. In a standard version without peephole connections, the input, forget and output gates are sigmoid functions of the current input and previous hidden state. If $$g_t$$ is a candidate cell update, its core state equations are

$$
c_t=f_t\odot c_{t-1}+i_t\odot g_t,
\qquad
h_t=o_t\odot\tanh(c_t).
$$

Graves's system uses a more detailed recurrent architecture; the two ordinary Keras LSTM layers below are a simplified implementation. They preserve temporal causality: a prediction at position $$t$$ may depend on preceding strokes, but not on a final state computed from the rest of the training sequence.

![A recurrent history produces Gaussian-mixture parameters and a pen-up probability, from which the next stroke is sampled and fed back.]({{ '/img/technical/handwriting/recurrent-mixture.svg' | relative_url }})

*The sampling loop follows the distributional construction in Graves's paper. Training evaluates the observed next stroke under the predicted distribution; generation samples a new stroke.*

For $$M$$ mixture components, the output contains $$6M+1$$ real numbers: one pen-up logit and, for every component, a mixture logit, two means, two log standard deviations and a correlation parameter. The transformations impose the required constraints:

$$
\pi_j=\operatorname{softmax}(a)_j,\qquad
\sigma_{x,j}=\exp(s_{x,j}),\qquad
\sigma_{y,j}=\exp(s_{y,j}),\qquad
\rho_j=\tanh(r_j),\qquad
e=\operatorname{sigmoid}(u).
$$

The means $$\mu_{x,j}$$ and $$\mu_{y,j}$$ remain unrestricted. Applying a sigmoid to them would confine the predicted offsets to positive values below one and prevent the model from representing ordinary movements in both directions. Standard deviations must be positive; correlations must lie between −1 and 1. The mixture weights are nonnegative and sum to one.

With the recurrent history implicit in these parameters, the next-stroke density is

$$
\begin{aligned}
p(b,\Delta x,\Delta y)
={}&e^b(1-e)^{1-b}\\
&\times\sum_{j=1}^{M}\pi_j
\mathcal N_2\!\left(
\begin{bmatrix}\Delta x\\\Delta y\end{bmatrix};
\boldsymbol\mu_j,\boldsymbol\Sigma_j
\right),
\end{aligned}
$$

where

$$
\boldsymbol\Sigma_j=
\begin{bmatrix}
\sigma_{x,j}^{2} & \rho_j\sigma_{x,j}\sigma_{y,j}\\
\rho_j\sigma_{x,j}\sigma_{y,j} & \sigma_{y,j}^{2}
\end{bmatrix}.
$$

The training objective is the negative logarithm of this density, summed over observed next strokes. Taking the logarithm after summing the mixture densities is essential: each observed displacement can be explained by any component. Selecting one component before computing the loss would optimize a different objective.

### A compact implementation

The model below predicts parameters at every time step. Two components retain the size of my original example. Larger mixtures offer more flexibility, but their usefulness depends on data, optimization and evaluation.

~~~python
import tensorflow as tf

def build_model(nmix=2):
    inputs = tf.keras.Input(shape=(None, 3))
    hidden = tf.keras.layers.LSTM(400, return_sequences=True)(inputs)
    hidden = tf.keras.layers.LSTM(400, return_sequences=True)(hidden)
    raw = tf.keras.layers.Dense(6 * nmix + 1)(hidden)
    return tf.keras.Model(inputs, raw)
~~~

The loss must preserve both batch and time dimensions. Indexing the predictions with <code>pred[0]</code> silently discards every example except the first. The following calculation instead returns one loss per example and time step, allowing padded positions to be excluded with sample weights or an explicit mask.

~~~python
import math

def mixture_loss(nmix=2):
    def loss(y_true, raw):
        # Targets: [pen_up, dx, dy]. Leading axes are batch and time.
        e_logit = raw[..., 0]
        pi, mux, muy, logsx, logsy, corr = tf.split(
            raw[..., 1:], 6, axis=-1)
        logsx = tf.clip_by_value(logsx, -7., 7.)
        logsy = tf.clip_by_value(logsy, -7., 7.)
        rho = tf.clip_by_value(tf.tanh(corr), -.999, .999)

        zx = (y_true[..., 1:2] - mux) * tf.exp(-logsx)
        zy = (y_true[..., 2:3] - muy) * tf.exp(-logsy)
        one_minus_rho2 = 1. - tf.square(rho)
        z = tf.square(zx) + tf.square(zy) - 2. * rho * zx * zy
        log_normal = (
            -math.log(2. * math.pi) - logsx - logsy
            - .5 * tf.math.log(one_minus_rho2)
            - z / (2. * one_minus_rho2)
        )
        log_xy = tf.reduce_logsumexp(
            tf.nn.log_softmax(pi, axis=-1) + log_normal, axis=-1)
        pen_loss = tf.nn.sigmoid_cross_entropy_with_logits(
            labels=y_true[..., 0], logits=e_logit)
        return -log_xy + pen_loss
    return loss
~~~

This form computes the mixture in log space to avoid underflow. The clipping limits are numerical safeguards chosen for this illustrative implementation, not mathematical requirements of the model. They should be reconsidered alongside the scale of the training offsets. Inputs and targets must be shifted by one stroke: the network reads the sequence up to a point and is scored on the following point. Padding must contribute neither displacement loss nor pen-up loss.

During generation, first draw a component index from the categorical distribution $$\pi$$, then draw a displacement from that component's bivariate Gaussian and a pen-up flag from its Bernoulli distribution. Feed the sampled triple into the next recurrent step. Always choosing the largest mixture weight removes one source of variation and is not equivalent to sampling the learned distribution.

### The small training run

In the original experiment, I trained for two epochs on a small collection of variable-length stroke sequences. The sample below comes from that early trial. The code above is a reference implementation of the model structure, rather than a reproduction of that saved run.

<figure class="recorded-result">
<img src="{{ '/img/technical/handwriting/historical-two-epoch.png' | relative_url }}" alt="Stroke sample after two training epochs" loading="lazy" />
<figcaption>Stroke sample from the original two-epoch training run.</figcaption>
</figure>

The sample is still rough and fragmented. To judge whether further training helps, I would compare held-out sequence likelihood and inspect generated samples at several checkpoints. Changing the amount of data or the number of mixture components would need the same comparison. The experiment's main lesson is the modeling choice: a recurrent state can describe the past while a probability distribution leaves room for several plausible futures.
