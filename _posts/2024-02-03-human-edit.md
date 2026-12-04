---
title: Aligning LLMs using Human Edits
---

A person editing a generated summary supplies more information than a preference between two answers. The finished text tells us what they wanted to say, while the difference from the draft tells us where the model fell short. A deletion may remove an unsupported claim. An insertion may restore an important detail. Much of the surrounding text can remain useful. If we train only on the finished summary, we keep the desired answer but discard the record of the correction.

This is the motivation for Sequence Alignment (un)Likelihood Training, or SALT, introduced by Zonghai Yao, Benjamin Schloss, and Sai Selvaraj in the EMNLP 2023 paper [*Improving Summarization with Human Edits*](https://aclanthology.org/2023.emnlp-main.158/). The paper studies summarization, including clinical notes edited during an existing documentation workflow. Its central idea is to align a model's draft with the edited version, then use the alignment to decide which token probabilities to increase and which to decrease. The method makes the editing process itself part of the supervision, rather than treating the finished text as the only useful result.

The distinction matters when comparing SALT with preference learning. In a conventional RLHF pipeline, human comparisons train a reward model, and reinforcement learning updates the language model against that reward. [Direct Preference Optimization](https://arxiv.org/abs/2305.18290v2) uses a direct objective over preferred and rejected responses, avoiding a separately trained reward model. An edited summary and its original draft can supply such a pair. SALT uses additional information available in that pair: the locations of the changes. Its motivation is strongest when an editor has repaired a few parts of an otherwise acceptable answer.

## Reading the correction

Let $$U$$ be the input to a summarization model, $$S_{AI}$$ its generated draft, and $$S_E$$ the edited summary. In the paper, $$U$$ is a cluster of utterances from a conversation. The editor can keep, insert, delete, or replace text. These operations provide different training signals. Text retained in $$S_E$$ remains a positive target; inserted text supplies a new positive target; text removed from $$S_{AI}$$ supplies candidates for a negative signal. A replacement produces both a removed token on the draft side and an added token on the edited side.

The paper illustrates the alignment with a draft, “patient takes one aspirin daily,” changed to “patient doesn't want to take aspirin.” Written at the word level, the correspondence is:

| Draft | Edited summary | Operation |
| --- | --- | --- |
| patient | patient | Keep |
| — | doesn't want to | Insert |
| takes | take | Replace |
| one | — | Delete |
| aspirin | aspirin | Keep |
| daily | — | Delete |

<figure>
  <img src="{{ '/img/technical/human-edit-alignment.svg' | relative_url }}" width="900" height="900" loading="lazy" alt="SALT aligns the draft with the human edit. The draft mask zero, one, one, zero, one selects takes, one, and daily for unlikelihood. Likelihood trains all tokens in the edited summary. Each objective uses its own sequence prefix." />
  <figcaption>This schematic shows how the alignment supplies two kinds of targets: every edited-summary token receives likelihood training, while deleted or replaced draft tokens receive unlikelihood training. Words stand in for model tokens in this example. Redrawn from the method in <a href="https://arxiv.org/html/2310.05857v2#S4.SS1">Yao et al. (2023), Section 4.1</a>.</figcaption>
</figure>

The shared words preserve the subject and medication, while the edited phrase changes the statement being made about them. Treating the entire draft as equally undesirable would miss that distinction. For the draft words in their original order, the changed-position mask is $$[0,1,1,0,1]$$: the old verb, quantity, and frequency were changed or removed. The implementation aligns model tokens, which need not correspond one-for-one to the words shown here. The authors use the Needleman–Wunsch sequence-alignment algorithm because their editing interface did not record the sequence of keystrokes. [Section 4.1 describes the alignment and masks.](https://arxiv.org/html/2310.05857v2#S4.SS1)

An alignment identifies a textual change; it does not explain why the editor made it. Someone might delete a phrase because it is false, redundant, misplaced, or simply outside the desired scope. Similarly, leaving a phrase untouched is only an implicit acceptance signal. The method uses those signals as supervision, so its usefulness depends on how faithfully the editing process reflects the output we want the model to produce.

## Learning what to keep and what to avoid

The two elementary losses have opposite effects. For a token sequence $$z$$, the ordinary likelihood loss is

$$
\ell_{\mathrm{like}}(z,t)
= -\log p_{\theta}(z_t \mid z_{<t}, U).
$$

Minimizing this loss raises the probability of the observed token given its preceding context. The unlikelihood loss is

$$
\ell_{\mathrm{unlike}}(z,t)
= -\log\left(1-p_{\theta}(z_t \mid z_{<t}, U)\right).
$$

Minimizing it lowers that token's probability in that context. The direction is easy to check: assigning probability $$0.9$$ to a token gives a likelihood loss of about $$0.105$$ and an unlikelihood loss of about $$2.303$$. The first objective rewards that confident prediction; the second penalizes it. In the paper's notation these are $$L_r$$ and $$L_p$$, respectively. Keeping their roles explicit avoids confusing the two. [See Equations 3–4 in the paper.](https://aclanthology.org/2023.emnlp-main.158.pdf#page=4)

To express the main likelihood-plus-unlikelihood idea clearly, write $$S_{AI}=(x_1,\ldots,x_m)$$ and $$S_E=(y_1,\ldots,y_n)$$. Let $$d_t$$ be one when draft token $$x_t$$ was deleted or replaced, and zero otherwise. A schematic objective is

$$
\begin{aligned}
\mathcal{L}
={}&\sum_{t=1}^{n} a_t\,
\ell_{\mathrm{like}}(S_E,t)\\
&+\lambda\sum_{t=1}^{m} d_t\,
\ell_{\mathrm{unlike}}(S_{AI},t),
\end{aligned}
$$

where the nonnegative weights $$a_t$$ control the emphasis on edited-summary tokens and $$\lambda\geq0$$ controls the negative signal. This is a simplified expression of the $$\mathrm{SALT}_{l+u}$$ training idea described in the [paper's experimental definitions](https://arxiv.org/html/2310.05857v2#S6), rather than a transcription of every weighted variant. The first term learns the completed summary, including both retained and inserted text. The second explicitly discourages the draft tokens selected by the edit alignment. Changing $$a_t$$ can give inserted or replaced text a different weight from text the editor retained.

Each term uses the prefix of its own sequence: the edited prefix for likelihood and the draft prefix for unlikelihood. That detail is important. The objective discourages a particular token occurrence in a particular context; it does not ban the word from the model's vocabulary. In the example, removing “daily” supplies a negative target at its original position, while retaining “aspirin” preserves it as a positive target in the edited summary. The alignment supplies more selective supervision than a list of words that happen to be absent from the final text.

Likelihood training alone already changes competing token probabilities through normalization. The additional value of unlikelihood is that it singles out an observed unwanted continuation and applies pressure to it directly, using the model's own draft as evidence about the mistake. The paper compares likelihood-only training, unlikelihood-only training, changed-token weighting, and their combination. These variants test whether the draft contributes information beyond the corrected answer itself.

## Learning from existing references

Human-edited drafts can be scarce even when a task already has many input–reference pairs. SALT's imitation edits reuse those references. Run the existing model on an input to obtain $$S_{AI}$$, pair that output with the independently written reference $$S_I$$, and align them as though the reference were a revision. This creates candidate positive and negative targets without commissioning another round of editing. The reference is still human-written; “imitation” refers to the assumed editing relationship between the two summaries.

That relationship is weaker than a real edit. Two independently written summaries may express the same information with different wording or order. Their disagreement can therefore mark an acceptable paraphrase as something to discourage. The paper acknowledges the larger differences between imitation and actual edits and applies post-processing to the imitation alignments before training. Its results support using existing references as an additional source of supervision, while leaving the quality of those inferred corrections as a substantive modeling choice. [Sections 4.2 and 6.2 explain the construction and its limitations.](https://arxiv.org/html/2310.05857v2#S6.SS2)

Imitation edits also give the replay mechanism a purpose. Fine-tuning on a new editing workflow can improve that workflow's outputs while reducing performance on the model's earlier data distribution. SALT does not remove this adaptation problem by itself. In ordinary replay, training mixes new examples with examples sampled from the original dataset, usually applying likelihood loss to the old references. Replay-based SALT, or RSALT, instead pairs old references with model-generated drafts and can apply both likelihood and unlikelihood to those pairs. The combined training signal covers new human corrections and old imitation corrections.

This distinction keeps the retention mechanism separate from the edit-learning objective. Replay controls which past examples remain present during adaptation; SALT controls how each draft–target pair contributes to the loss. The paper reports that adding replay substantially reduces the deterioration on the original clinical dataset. That result should be read as evidence about the tested mixture and evaluation measures, rather than a guarantee that any replay schedule prevents forgetting. [Table 3 and Section 6.3 report the relevant comparison.](https://arxiv.org/html/2310.05857v2#S6.SS3)

## What the comparison with DPO establishes

The direct comparison uses the edited summary as DPO's preferred response and the original draft as its rejected response. DPO scores the pair through a difference in complete-sequence log probabilities relative to a reference model. SALT explicitly identifies the changed positions. This is a meaningful difference in supervision, but describing DPO as blindly penalizing every shared word is too strong: its gradients depend on both sequences and their contexts, and identical prefix contributions can cancel. The more precise point is that ordinary DPO has no edit mask telling it which parts of the rejected response were repaired.

In the paper's GPT-2 experiment on CCUser, $$\mathrm{SALT}_{l+u}$$ exceeds both tested DPO settings on the reported ROUGE, METEOR, and reward-accuracy measures. Reward accuracy is $$0.591$$ for $$\mathrm{SALT}_{l+u}$$, compared with $$0.484$$ and $$0.532$$ for DPO at $$\beta=0.1$$ and $$\beta=0.5$$. Both DPO settings improve reward accuracy over the likelihood-only baseline, but they do not beat that baseline on every overlap metric. Reward accuracy here measures how often the implicit reward ranks the edited response above the draft; it is not the fraction of summaries that are factually or clinically correct. [Table 7 gives the complete results and evaluation setup.](https://arxiv.org/html/2310.05857v2#S7)

The scope of that result matters. The DPO comparison uses a 117-million-parameter GPT-2 model, and the paper's main human-edit experiments use T5-small. These experiments do not establish that SALT generally outperforms preference optimization for larger language models, other tasks, or other forms of feedback. They do provide evidence that localized corrections contain useful information that can be lost when reduced to a single preference between complete answers.

The practical implication is to preserve the draft alongside the final text when collecting edits, then evaluate what those changes actually mean in the workflow. A training set of final answers can teach a model what acceptable output looks like. A training set that also retains the corrections can show where the current model repeatedly goes wrong. SALT offers a concrete objective for using that distinction, with the alignment quality, the meaning of deletions, and retention of earlier capabilities remaining central parts of the problem.
