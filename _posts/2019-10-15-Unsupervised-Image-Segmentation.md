---
title : Unsupervised Image Segmentation
---

Segmentation assigns a label to each pixel, turning an image into regions that can be compared or interpreted. Those labels need not always mean the same thing. A cluster label might group pixels with similar appearance without identifying the object they belong to. A semantic label, such as road or building, has a meaning established by supervision. This distinction matters when asking whether a method is “unsupervised”: learning regions within one unlabelled image is a different problem from transferring a semantic model to an unlabelled collection.

Ordinary supervised semantic segmentation uses dense pixel annotations. Bounding boxes alone do not provide that supervision, since they describe an object's extent without assigning every enclosed pixel to its class. Producing dense annotations is expensive, which motivates both methods considered here. The first constructs its own provisional labels; the second makes use of labels from another domain.

### Learning a partition within one image

In [Kanezaki's 2018 method](https://kanezaki.github.io/pytorch-unsupervised-segmentation/ICASSP2018_kanezaki.pdf), a convolutional network produces a feature vector at each pixel. A classifier maps these features to channel responses, and an argmax assigns a provisional cluster identity. The network and its provisional labels are then improved together. This is a self-training loop, rather than a separate k-means procedure applied to fixed CNN features.

The difficulty is that a network can easily agree with its own arbitrary predictions. The method therefore imposes structure on the labels. Superpixels, computed before training, group nearby pixels with similar appearance; the most frequent provisional label within each superpixel becomes the target for its pixels. Batch normalization of the response channels encourages the network to use multiple labels instead of assigning everything to one cluster. The resulting partition is shaped by both learned appearance and local continuity.

![An unlabelled image produces provisional network labels, which are refined within fixed superpixels and used to update the network.]({{ '/img/technical/unsupervised-segmentation/self-training.svg' | relative_url }})

*Method 1. Reconstructed from Kanezaki's algorithm. The dashed route supplies fixed superpixel regions; the feedback loop updates network parameters from the refined labels.*

For pixel $$i$$, let $$p_{\theta,i,k}$$ be the network's probability for cluster $$k$$ and let $$\hat c_i$$ be its current refined label. During a parameter update, the labels are held fixed and the network minimizes

$$
\mathcal L_{\mathrm{cluster}}(\theta)
=-\sum_i \log p_{\theta,i,\hat c_i}.
$$

The next forward pass can produce a different set of provisional labels, so label refinement and optimization alternate. Cluster numbers have no inherent semantic meaning: cluster 2 does not consistently mean road across unrelated images. Nor does continuity guarantee that two separate instances receive different labels. A visually plausible partition and a semantic segmentation solve related but distinct tasks.

### Transferring labels across domains

The second approach starts with labelled source images and unlabelled target images. A model trained on synthetic driving scenes, for example, already has supervision for road, vehicle and building, but lighting, texture and camera differences can make its predictions unreliable on real footage. The target task is to retain those categories while reducing the domain gap.

The architecture shown in the original version of this post comes from [Tsai et al.'s 2018 work on adapting structured output space](https://openaccess.thecvf.com/content_cvpr_2018/papers/Tsai_Learning_to_Adapt_CVPR_2018_paper.pdf). Its discriminator operates on predicted segmentation maps. It does not simply classify the raw input photograph as synthetic or real. Output maps preserve useful spatial relationships between classes even when the appearance of the two domains differs.

![Labelled source images and unlabelled target images share a segmentation network; a discriminator compares their predicted class-probability maps.]({{ '/img/technical/unsupervised-segmentation/output-space-adaptation.svg' | relative_url }})

*Method 2. A single output-adaptation stage is shown for clarity. The paper also applies adaptation at multiple levels. Each prediction map has one class-probability vector per pixel.*

The segmenter $$G$$ receives ordinary cross-entropy supervision on source images. The discriminator $$D$$ learns to distinguish source and target prediction maps. In a separate update, the segmenter learns to make target predictions that the discriminator recognizes as source-like. If $$D(P)$$ denotes the probability that a predicted map $$P$$ comes from the source, the two objectives can be written schematically as

$$
\begin{aligned}
\mathcal L_D
&=-\mathbb E_s\log D(G(x_s))
  -\mathbb E_t\log\!\left(1-D(G(x_t))\right),\\
\mathcal L_G
&=\mathcal L_{\mathrm{seg}}(G(x_s),y_s)
  -\lambda\,\mathbb E_t\log D(G(x_t)).
\end{aligned}
$$

These expressions suppress the discriminator's spatial indices; its output-space loss is accumulated over its locations. They also make the update roles explicit. The discriminator minimizes its own classification error while the segmenter minimizes source segmentation loss and target adversarial loss. Training does not maximize the discriminator's parameters against its own objective. Matching output distributions provides a useful constraint, but it cannot by itself establish that every target pixel has the correct semantic label.

### The original experiment

For the experiment described in this post, I used GTA images as the labelled source and IIT Kanpur surveillance images as the unlabelled target. That is the setup of this implementation, not the dataset pairing reported in Tsai et al.'s paper. The historical comparison below places the input image on the left, Method 1 in the middle and Method 2 on the right.

<figure class="recorded-result">
<img src="{{ '/img/technical/unsupervised-segmentation/historical-comparison.png' | relative_url }}" alt="Street scenes and the two segmentation methods" loading="lazy" />
<figcaption>Original experiment. Left: input images. Middle: unsupervised cluster assignments. Right: domain-adapted semantic predictions.</figcaption>
</figure>

The middle column illustrates a partition of appearance; the right column uses a semantic label space inherited from source supervision. Their colors therefore should not be interpreted as matching class identities. The comparison is qualitative. It illustrates the difference between discovering regions and transferring known categories into a new visual domain. Measuring the size of an improvement would require ground-truth target labels and a common evaluation metric.
