---
title: Diffusion Models
---

A diffusion model learns to generate data by reversing a gradual corruption process. During training, a known noising rule turns clean examples into noisy ones. A neural network learns a denoising prediction at different noise levels. During generation, the model starts from a random sample and follows learned reverse transitions toward the data distribution.

![Forward Gaussian corruption and learned reverse denoising connect data and noise]({{ "/img/technical/diffusion-models/forward-reverse.svg" | relative_url }})

Keeping training and sampling separate helps make the method easier to follow. In training, the clean example and the sampled noise are available, so they provide a target. In generation, there is no original clean image waiting to be recovered. The reverse process constructs a new sample from what the model has learned.

## Forward diffusion

For a variance schedule $$0<\beta_t<1$$, the forward Markov transition is

$$
q(x_t\mid x_{t-1})=\mathcal N\!\left(x_t;\sqrt{1-\beta_t}\,x_{t-1},\beta_t I\right).
$$

Define $$\alpha_t=1-\beta_t$$ and its cumulative product

$$
\bar\alpha_t=\prod_{s=1}^{t}\alpha_s,\qquad \bar\alpha_0=1.
$$

Then any timestep can be sampled directly:

$$
q(x_t\mid x_0)=\mathcal N\!\left(x_t;\sqrt{\bar\alpha_t}\,x_0,(1-\bar\alpha_t)I\right),
$$

$$
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,
\qquad\epsilon\sim\mathcal N(0,I).
$$

This identity lets training choose a timestep without simulating every preceding transition. The coefficient multiplying the clean example is $$\sqrt{\bar\alpha_t}$$; as it becomes small, the noisy sample approaches a standard Gaussian under the chosen schedule. A finite schedule gives an approximation to that endpoint. [Ho, Jain, and Abbeel, Equations 2–4](https://arxiv.org/abs/2006.11239).

## What the schedule controls

The schedule determines how quickly information about the clean example is attenuated. A linear schedule changes the per-step variance $$\beta_t$$ linearly. The cosine schedule in *Improved Denoising Diffusion Probabilistic Models* instead specifies the cumulative quantity $$\bar\alpha_t$$ using a normalized squared-cosine function, then derives the individual $$\beta_t$$ values from it. Calling it a cosine schedule does not mean that $$\beta_t$$ itself is simply a cosine wave. [Nichol and Dhariwal, Section 3.2](https://arxiv.org/pdf/2102.09672).

These definitions also distinguish a single step from the full trajectory. The value $$\alpha_t$$ belongs to one transition; $$\bar\alpha_t$$ accumulates their effects up to time $$t$$. The closed-form expression for $$x_t$$ uses the cumulative value because it describes corruption relative to the original $$x_0$$.

## Learning the reverse transition

The model represents a reverse conditional distribution

$$
p_\theta(x_{t-1}\mid x_t)=\mathcal N\!\left(x_{t-1};\mu_\theta(x_t,t),\Sigma_\theta(x_t,t)\right).
$$

In the noise-prediction parameterization, a network $$\epsilon_\theta(x_t,t)$$ predicts the noise used to construct the training sample. A common simplified loss is

$$
\mathcal L_{\mathrm{simple}}=\mathbb E_{t,x_0,\epsilon}
\left[\left\|\epsilon-\epsilon_\theta(x_t,t)\right\|^2\right].
$$

The original DDPM sampling mean can be written as

$$
\mu_\theta(x_t,t)=\frac{1}{\sqrt{\alpha_t}}
\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t)\right).
$$

Sampling then uses $$x_{t-1}=\mu_\theta(x_t,t)+\sigma_t z$$, with $$z\sim\mathcal N(0,I)$$ before the final step and $$z=0$$ at the final step. [Ho et al., Algorithm 2](https://arxiv.org/abs/2006.11239). The baseline fixes the reverse variance according to a schedule; later work also learns it. [Nichol and Dhariwal, Section 3.1](https://arxiv.org/pdf/2102.09672).

A useful related estimate is

$$
\widehat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t,t)}{\sqrt{\bar\alpha_t}}.
$$

This estimates the clean sample at a particular timestep. Repeatedly applying that expression is not, by itself, the DDPM reverse sampler: the transition mean, variance, and timestep update determine how sampling proceeds.

## Time and text conditioning

The denoiser needs the timestep because the same noisy input can have a different interpretation at different noise levels. A time embedding supplies that information to the network. For conditional generation, the network also receives information about the desired output, such as a representation of a text prompt.

![Text and time embeddings condition a denoiser receiving a noisy latent]({{ "/img/technical/diffusion-models/text-conditioning.svg" | relative_url }})

Latent diffusion gives a concrete example. An autoencoder maps images into a latent space, diffusion operates on those latents, and the decoder returns the final latent to pixel space. Text representations can enter through cross-attention in the denoising network. This separates the compressed image representation from the information used to condition generation. [Rombach et al., Sections 3.1–3.3](https://arxiv.org/abs/2112.10752).

## Comparing the learning mechanisms

![Source-built comparison of GAN, VAE, and diffusion training mechanisms]({{ "/img/technical/diffusion-models/generative-families.svg" | relative_url }})

A GAN learns through an adversarial objective involving a generator and discriminator. A VAE optimizes a variational bound using an encoder, a latent distribution, and a decoder. A diffusion model trains denoising predictions across noise levels and generates through a reverse process. The diagram compares these mechanisms, rather than ranking their outputs. [GAN](https://arxiv.org/abs/1406.2661), [VAE](https://arxiv.org/abs/1312.6114), [DDPM](https://arxiv.org/abs/2006.11239).

Diffusion's repeated network evaluations create a sampling-cost tradeoff. Sample quality, diversity, and runtime depend on the model, data, objective, and sampler, so they are better compared in a specified experiment than treated as universal properties of an entire model family. The improved-DDPM paper examines such tradeoffs explicitly, including reverse-variance learning and reduced sampling steps. [Nichol and Dhariwal](https://arxiv.org/pdf/2102.09672).

## A Swiss-roll demonstration

For the original demonstration in this post, I used the code in [the toy-diffusion Swiss-roll notebook](https://github.com/albarji/toy-diffusion/blob/master/swissRoll.ipynb) to train a small model on a two-dimensional projection of a Swiss-roll dataset. The notebook adds noise with a cosine schedule and trains a network with a mean-squared noise-prediction loss. The example makes the direction of generation visible in a small space: start with a noise distribution, then apply learned reverse steps toward a curved data distribution.

The animation below records the original demonstration with 40 diffusion steps. It is a qualitative view of that run, rather than a numerical comparison with another method.

<figure class="recorded-result">
<img src="{{ site.baseurl }}/img/technical/diffusion-models/swissroll-original.gif" alt="Original Swiss-roll diffusion demonstration across forty reverse steps" loading="lazy" />
<figcaption>Forty reverse diffusion steps in the original Swiss-roll demonstration.</figcaption>
</figure>

The example brings the two sides of diffusion together. The forward rule supplies controlled training targets at different noise levels, and the learned reverse process supplies a way to generate. Once those pieces are clear, extensions such as text conditioning, latent-space modeling, and alternative schedules can be understood as changes to a specific part of the procedure.

## References

- [Original explanatory video](https://www.youtube.com/watch?v=a4Yfz2FxXiY)
- [Improved Denoising Diffusion Probabilistic Models](https://arxiv.org/pdf/2102.09672)
- [Swiss-roll implementation](https://github.com/albarji/toy-diffusion/blob/master/swissRoll.ipynb)
