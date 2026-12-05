---
layout: post
title: "What If AI Is Not the One Falling Short?"
date: 2026-11-12 12:00:00 -08:00
categories: [ai, essays]
description: "Why the same models can lead people to very different conclusions, and what happens when the best ways of working with them become reproducible."
---

We keep debating whether AI is intelligent enough to replace us. I keep wondering whether we have learned how to work with the intelligence we already have. Across the software industry, people with access to essentially the same models reach radically different conclusions. Some think we are close to automating most of software engineering. Others see unreliable tools that still need constant supervision. Both can point to experiences that seem to justify their position.

Initially, I assumed the difference was mostly technical expertise. Better engineers would know how to extract more value from a model and recognize when its output was wrong. But that explanation began to feel incomplete. I have seen people struggle because they had not worked out what they were trying to build. They could describe a feature, but not its constraints or what would count as success. When the model misunderstood them, they had no clear way to move the conversation forward. I have also seen people begin with an uncertain idea, examine it through conversation, challenge the model's assumptions, revise their own, and gradually arrive at something useful.

The model matters enormously. So do the tools, the task and the evidence available to judge the result. But the way a person combines those pieces deserves more attention than it usually receives. A disappointing interaction may reveal a model limitation, or it may reveal a problem in how the work was framed. We often move too quickly from one experience to a claim about what AI can or cannot do.

That distinction becomes more consequential when a productive way of working stops depending on the person who discovered it. An engineer's habits can become a repeatable workflow. A repeatable workflow can become a product. The question then reaches beyond personal productivity: what happens when people learn to turn existing model capabilities into reliable systems, and teach those systems to need less of their help?

## Learning to think with a model

“Prompt engineering” is too small a phrase for the skill I have in mind. It brings to mind a clever instruction or a template that gets a better answer. Effective collaboration extends through the whole task. It involves deciding what to ask, supplying relevant context, identifying what remains uncertain, choosing a useful next step, and checking whether the result actually works. A good opening prompt helps, but it cannot settle questions the person has not yet recognized.

An experienced engineer does not always begin with a complete solution. They may use the model to explore the problem before specifying how it should be solved. They explain what they know, ask for alternatives, introduce constraints as those become clear, and test the assumptions behind a proposed design. Sometimes the right move is a precise instruction. Sometimes it is an open question that leaves room for an approach they had not considered. Knowing when to do which is part of the work.

Consider a hypothetical request to automate a reporting workflow. “Build a reporting agent” leaves almost everything important unresolved. Where does the data come from? Which transformations are allowed? Who can see the report? What should happen when records disagree? How will we know that the numbers are correct? A productive conversation brings those questions into view, then connects each decision to something inspectable: a schema, an example report, a test, a permission rule or an observed failure. The conversation becomes a way to develop the specification while checking it against reality.

When the model fails, this approach gives us somewhere to look. Perhaps it never received the relevant constraint. Perhaps the task was too broad for the available context. Perhaps the tool returned an ambiguous result. Or perhaps the model had the right information and still reasoned incorrectly. These diagnoses lead to different changes. Repeating the request more forcefully, swapping models, or declaring the whole exercise impossible can miss the useful distinction.

Natural language makes the interface accessible, but it leaves the need for clear thinking intact. It also changes where expertise is useful. Knowing how a system should behave helps someone evaluate a proposal, notice an omitted case and decide whether a passing test establishes enough. At the same time, a person who is accustomed to having the answer can constrain the model too early or dismiss unfamiliar approaches. Someone more willing to experiment may discover a useful route that the first person never tries.

I suspect the strongest collaborators combine enough knowledge to recognize what matters, the ability to reason through a problem in conversation, and the willingness to discover that their first interpretation was wrong. That is a hypothesis about an emerging skill, not an established psychological law. It does suggest a better question for learning: beyond whether someone can write a good prompt, can they guide an uncertain task toward a result they can defend?

## What the productivity studies actually tell us

The research is interesting partly because it resists a single, satisfying headline. In a controlled experiment reported by [Peng and colleagues](https://arxiv.org/abs/2302.06590), developers with access to GitHub Copilot completed a JavaScript HTTP-server task 55.8% faster than the control group. The result concerns a particular programming task and assistance setup. It is strong evidence that assistance helped in that setting, rather than a percentage we can apply to an entire profession.

A [2025 randomized study by METR](https://metr.org/blog/2025-07-10-early-2025-ai-experienced-os-dev-study/) found a slowdown in a different setting. Experienced open-source developers working in repositories they knew well took 19% longer when allowed to use the study's AI tools. Even after the experiment, they believed the tools had made them faster. The work included the standards of an established repository, where producing plausible code is only part of completing an acceptable change.

These studies involved different people, tasks, tools and environments. Their contrast does not establish that communication skill caused the difference. It does show why “AI makes developers faster” is an incomplete statement. We need to know what work was attempted, what quality was required, how assistance was used and which costs were counted. The time spent producing an answer and the time spent checking, repairing and integrating it belong to the same job.

The perception gap is especially worth taking seriously. An interaction can feel productive because the screen is full of useful-looking activity. That feeling is not a measurement of time saved or work completed. If I believe I have discovered a better way to use AI, the claim should survive a comparison that includes review and correction. Otherwise, I may have learned to enjoy the process more without becoming more effective at the task.

For me, this makes the human–AI system the useful unit of analysis. A model has capabilities, but a working arrangement determines which of them become dependable outcomes. A failed attempt does not tell us the best result obtainable with that model. A carefully selected success does not tell us what happens across ordinary requests. Both observations become more informative when we retain the surrounding conditions and investigate where the work actually improved or broke down.

## The distance between automating a task and a profession

The claim that AI can automate 90% of software engineering is provocative because it sounds precise while leaving its denominator unclear. Ninety percent of typed code, time spent on one task, recurring activities in one role, or the responsibilities of an entire profession are very different propositions. I do not think the evidence establishes that current models can reliably automate 90% of software engineering as a whole. I do think some organizations may be leaving substantial capability unused.

Imagine an engineer who knows how to articulate ambiguous requirements, assemble the relevant context, explore a design and create an environment where an agent can test its work. That person may automate much more of a well-understood workflow than a colleague who delegates only isolated coding questions. The opportunity could include investigation, implementation, debugging, tests, documentation and revision. How much can be delegated depends on the particular work and on how convincingly its outcome can be checked.

The dependencies between those activities are where the difficulty grows. A generated test can agree with an incorrect implementation because both rest on the same misunderstanding. A successful local change can violate an unstated assumption elsewhere. A task can be technically complete and still solve the wrong business problem. Automating more steps therefore requires a better account of correctness across the workflow, including opportunities for someone to question the original objective.

Engineering also includes coordination, security, operational responsibility and decisions about what deserves to be built. A role is a bundle of these activities, not just a sequence of requests to write code. If a person automates a large share of their repetitive work, that does not imply the same share of jobs disappears. It may change what fills the rest of their day, how much work the organization attempts, or which responsibilities become the main constraint.

This is why I find the possibility of unused capability more useful than arguing over one percentage. We can investigate it: take a real workflow, state what completion requires, compare ways of organizing the work and count the human effort that remains. Improvements in context, tools and verification may matter before another model arrives. Genuine model limits will still appear, but they will appear inside a clearer account of the task.

## When a personal method becomes infrastructure

Suppose an engineer develops a highly effective way of doing this. At first, the advantage is personal. They know which questions to ask, when to divide a task, which context to supply and how to recognize that an answer is heading in the wrong direction. Watching the result may be impressive, but another person cannot necessarily reproduce it. Much of the method still lives in the engineer's judgment.

Then they begin making that judgment explicit. Architectural knowledge becomes a specification. A debugging habit becomes a diagnostic workflow. Review criteria become checks that run on every change. A useful sequence of questions becomes part of an agent's instructions, and its workspace gives it access to the evidence needed to answer them. Some decisions still require a person, but others become repeatable enough to package.

This transition interests me more than a spectacular one-off demonstration. An organization can use a method widely only when it has enough stability, documentation and feedback to survive ordinary variation. It must cope with missing information, recover from errors and make failures visible. The engineer who builds those properties has created something more transferable than a collection of successful conversations.

The economic significance changes when another person can use the workflow without reproducing all of its creator's expertise. A method that once multiplied one person's output can begin multiplying a team's capacity. It can be embedded in a service or made available as a product. The knowledge has not vanished; some of it has moved into the surrounding software and the way the model is used.

That may be where an important wave of automation comes from. A new model release is easy to see and compare. The quieter work of turning existing capabilities into dependable procedures is distributed across organizations and individual practitioners. Its effects may accumulate before the broader debate agrees on what the underlying models are capable of doing.

## Who gains when work becomes cheaper?

There is an uncomfortable possibility here. The engineer who discovers an effective method may become more valuable, while some of the work that method automates becomes cheaper to obtain. Those changes can happen together. A person's skill has increased the amount they can accomplish, but the price of producing a comparable outcome may fall as the method spreads.

Who captures the gain is a separate question. A company might reward the people developing these methods, invest in their tools, and use the resulting capacity to pursue more ambitious projects. It might also need less labor for recurring work. Cheaper development can create demand for products that were previously uneconomical, but the people benefiting from that demand need not be the same people whose existing tasks lose value. Greater productivity alone does not tell us how the benefits will be distributed.

One response is to protect the method as proprietary knowledge. That can provide an advantage, especially when it contains genuine domain understanding and hard-won operational detail. Yet a technique built around the awkwardness of a particular tool may have a short life. A capability that takes elaborate coordination today could become a standard feature of tomorrow's product. It is risky to confuse a temporary workaround with a lasting source of value.

Another response is to attempt larger problems. If a task that once consumed months becomes manageable in days, the opportunity is not exhausted by completing the same task faster. An engineer might explore a problem previously beyond their resources, build a service for a neglected audience, or start a business with a much smaller team. That possibility is exciting precisely because the constraint on who can build something useful may shift.

Software, however, is only part of building a business. Customers, distribution, trust, capital and sustained execution still matter. Lower development costs can also bring more competitors. I see the opportunity as a broader set of things a person can attempt, rather than a promise that every capable AI user becomes a successful founder. The durable question is which problem they understand well enough to solve and which result someone else actually values.

## The professional identity problem

This discussion is easy to keep abstract until we imagine the person living through it. Someone spends fifteen years mastering a profession, develops judgment through difficult work, and builds an identity around being useful in that role. Then a new workflow performs a substantial portion of familiar work with much less human effort. Their intelligence and experience have not disappeared, but the economic setting in which those qualities matter may be changing.

Curiosity is one possible response. The person experiments, learns the tools and searches for opportunities that their experience helps them recognize. Resistance is another. They notice every failure, emphasize the parts that remain difficult and defend the importance of their existing expertise. Both responses can be connected to a desire to remain relevant. Neither is a complete description of what a thoughtful professional will do.

I do not want to dismiss skepticism as fear. Experienced engineers often recognize risks that an enthusiastic demonstration conceals. They know what happens after deployment, what a user will misunderstand and which apparent success is expensive to maintain. That judgment is valuable. At the same time, it is worth asking whether our assessment of a technology sometimes reflects what we need to believe about the future value of our own work.

The same question applies to enthusiasts. Someone whose identity depends on being ahead of the curve may overlook evidence that their preferred workflow is slower or less reliable. The useful discipline is to let observed outcomes revise the story we tell about ourselves. That can be difficult when the story concerns not just a tool, but our competence, standing and livelihood.

## A collaboration skill that may itself be automated

A further tension appears when we automate the coordination. Today, a strong practitioner may be valuable because they identify missing requirements, question a design and notice when evidence does not support a conclusion. Some of those patterns can be expressed as procedures. An agent can ask for clarification, another can examine an implementation, and a separate checking process can compare the result with the requirements. The person who once coordinated every exchange may become less involved.

That prospect makes oversight a practical design problem. In [*AI Agents Push Humans Out of the Loop*](https://arxiv.org/abs/2608.23642), Mitchell, Ghosh and Passi argue that increasing autonomy can undermine both the opportunities and the human skills needed for effective supervision. Their position paper calls for designs and organizational practices that support critical judgment and resist skill atrophy. Its concern is deeper than whether an approval button remains somewhere in the interface.

A person can be formally responsible for a decision while lacking the time or understanding needed to assess it. If the workflow presents only a polished conclusion, the reviewer may struggle to reconstruct what happened. If they rarely investigate a failure themselves, they may get less practice at recognizing one. Preserving useful oversight means making evidence available, maintaining clear intervention points and giving people enough involvement to exercise their judgment.

There is no inevitability that every automated workflow produces this outcome. The tension is that the people most capable of working with AI may also be the people best placed to build systems that require less continuous human coordination. Their expertise helps make the process repeatable. Once it is repeatable, some of the activities through which that expertise was developed may be delegated. The skill can be valuable during a transition and still become partly automated through its own success.

## The adaptation gap

When discussions turn to AI disruption, they often assume that a dramatic improvement in model intelligence must come first. I am concerned about a different sequence: practical methods improve, those methods spread, and organizations change how work is done before there is much agreement about the significance of what has happened. People may still be arguing about whether AI can perform a profession while particular workflows are already becoming cheaper and more automated.

This is a possibility, not a forecast of inevitable unemployment. New products, businesses and responsibilities may emerge. Some work may expand because it becomes affordable. But aggregate opportunity does not guarantee an easy transition for each person. The skills needed in the new work may differ, the opportunities may appear elsewhere, and the people affected may have little time or support to adapt.

Learning to work effectively with AI is therefore both an opportunity for individuals and a challenge for organizations. People need room to experiment and evidence about what actually helps. Organizations need to understand where productivity gains come from, who is carrying the remaining responsibility and how expertise will be maintained as more work is delegated. A better tool does not answer those questions on its own.

I still do not know whether the most ambitious automation claims will prove correct. What I increasingly suspect is that the gap between a model's potential and the dependable outcomes people obtain from it deserves serious attention. Improving that connection could produce major changes without waiting for a wholly different kind of model. And once useful ways of working become reproducible, the advantage may no longer belong only to the people who first discovered them.

That leaves me with two questions I would like us to take together. How much more could we accomplish by learning to work with existing AI systems well? And how do we prepare for the consequences when those methods become available to everyone? The pace at which we answer the first may turn out to be much faster than the pace at which we answer the second.

## References and further reading

- Peng et al. (2023), [The Impact of AI on Developer Productivity: Evidence from GitHub Copilot](https://arxiv.org/abs/2302.06590).
- Becker et al. (2025), [Measuring the Impact of Early-2025 AI on Experienced Open-Source Developer Productivity](https://metr.org/blog/2025-07-10-early-2025-ai-experienced-os-dev-study/).
- Dell'Acqua et al. (2023), [Navigating the Jagged Technological Frontier](https://www.hbs.edu/faculty/Pages/item.aspx?num=64700), on knowledge-worker productivity and quality.
- Anthropic (2025), [Introducing the Anthropic Economic Index](https://www.anthropic.com/research/the-anthropic-economic-index), on observed uses of AI across occupational tasks.
- Mitchell, Ghosh and Passi (2026), [AI Agents Push Humans Out of the Loop](https://arxiv.org/abs/2608.23642).

*Originally published on [LinkedIn](https://www.linkedin.com/pulse/what-ai-one-falling-short-praphul-singh-f43zc/) on November 12, 2026. Adapted for this blog.*
