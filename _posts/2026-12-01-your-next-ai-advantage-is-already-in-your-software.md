---
layout: post
title: "Your Next AI Advantage Is Already in Your Software"
date: 2026-12-01 12:00:00 -08:00
description: "A practical guide to agent gyms: realistic workflows, trustworthy verification, training through the harness, and measuring the value of better decisions."
categories: [ai, guides]
tags: [agents, reinforcement-learning, evaluation, training, enterprise-ai]
---

*Turning workflows, domain expertise and feedback into better agents.*

An AI agent is a software system that uses a model to choose actions and carry out tasks. It can explain a workflow beautifully and still fail to complete it. It may choose the wrong tool, forget a constraint halfway through a conversation, retry an action that already succeeded or announce that a document was saved when nothing changed. Even a correct result may require so many model calls that the workflow becomes expensive at scale. A workflow is the connected sequence of steps needed to complete a job, and a tool is a software operation the agent can request to perform one of those steps. These failures reveal something useful: the quality of the final response tells us only part of the story about whether the job was done. That is why I find agent training environments so interesting. They give us a way to study those decisions, observe their consequences and turn the resulting experience into model improvement.

Imagine asking an agent:

> Update the configuration for this experiment, run the relevant checks, and save a report. Ask me before increasing the compute budget.

Here, the **configuration** is the set of settings controlling the experiment, and the compute budget limits how much computing resource the run may use. A successful agent needs to inspect the existing configuration, understand the constraint, make a change, interpret the checks, possibly ask a question, and verify the saved result. A convincing final paragraph is only a small part of that job. Now imagine running thousands of variations of this task in isolated workspaces. Some contain missing information. Some require clarification. Some include a temporary tool failure. Some introduce a changed requirement halfway through. Every attempt leaves evidence, and every outcome can be checked. We have the beginnings of a gym. In this article, I will explain how to design one, why the software running the agent matters, and how its experience can become training data. I will also connect the engineering to the business question: can we deliver more useful work, with fewer failures and better economics?

We will connect the gym to several learning methods. **Supervised fine-tuning (SFT)** means further training a model on selected examples of desired behavior. **Distillation** uses one model, the **teacher**, to supply examples or other learning signals for the model being improved, the **student**. **Preference learning** uses judgments about which candidate behavior is better. **Reinforcement learning (RL)** uses feedback on the outcomes of attempts to guide model updates. These are brief introductions; we will work through each method later. The small Python examples illustrate the design rather than a complete software package, so you can follow the article without running them.

## What exactly is an agent gym?

An **agent gym** is a controlled software environment where an agent can practice tasks, observe what its actions change and leave evidence that can be used for evaluation or training. An **episode** is one attempt at a task, beginning from a defined starting situation and ending when the attempt is finished or stopped. A **scenario** specifies that situation: the initial information, the user's goal, the constraints and any events that may occur. We keep episodes separate so that one attempt cannot accidentally change another's task or reveal its answer. These boundaries make repeated practice and fair comparison possible.

For example, a document-editing task has more to it than an opening request. The agent may inspect a draft, update a table, preserve unrelated content and save the result. The document after the first edit becomes part of the situation for the next action. We call the current facts about the application, including its files, records, jobs and settings, its **state**. The part of that state made visible to the agent is an **observation**. This distinction matters because the system may know facts the agent has not discovered. A prompt dataset supplies inputs; a gym also supplies a world that changes as the agent acts.

Four components have different responsibilities. The **model**, typically a **large language model (LLM)**, is the learned system that processes language and produces text or proposed actions. Its **context** is the information supplied for a particular decision: instructions, messages, documents and previous tool results. The **harness** is the software that runs the agent around that model. It assembles context, makes model requests, executes proposed tool calls and decides how to continue. It can also manage memory, meaning stored information retrieved from earlier interactions, and retries when an operation fails. A **tool call** is the agent's request for a software operation, such as reading a file or saving a report.

The **environment** owns the application state and the rules governing how tools can change it. The **trainer** uses selected experience to change the model's **parameters**, also called **weights**: numerical values that determine how it responds to its inputs. A **checkpoint** is a saved version of those learned values. The trainer follows a **learning objective**, a mathematical rule defining what behavior an update should encourage. Changing a prompt or adding information to memory changes what the model sees; updating its weights changes the learned model itself. Both can improve an agent, but they are different interventions.

Two other terms connect execution to learning. A **trace**, also called a **trajectory**, is the recorded sequence of messages, model decisions, tool results and relevant state changes during an attempt. A **verifier** checks that evidence against the task's requirements. Its result can be converted into a **reward**, a numerical feedback signal used in reinforcement learning. The agent should not be given the verifier's private answer key. Likewise, the trainer should not silently change the application's rules to make a task easier. Keeping these responsibilities separate makes it possible to understand why an attempt succeeded and what a model update is actually learning.

Gymnasium, a reusable software framework for reinforcement-learning environments, formalizes familiar operations such as resetting the world and taking an action. OpenEnv provides interfaces for connecting interactive environments to agents and training systems. Hugging Face's TRL, short for Transformer Reinforcement Learning, is a library that implements several model-training methods and documents an OpenEnv integration. These names identify reusable building blocks; they do not replace the task definitions, application rules or verification that make a particular gym useful. [Gymnasium environment API](https://gymnasium.farama.org/api/env/), [TRL's OpenEnv integration](https://huggingface.co/docs/trl/en/openenv).

![An agent gym architecture: scenarios initialize a software environment, the harness acts through tools, and episode traces and verification feed model training.]({{ site.baseurl }}/img/technical/agent-gym/architecture.svg)

*The harness and environment produce execution evidence; the verifier supplies outcomes. A trained checkpoint is evaluated before it is loaded for subsequent episodes.*

## Why frontier agents are becoming so capable

Before building a gym, it helps to understand the larger picture. Here, **frontier models** means models near the leading edge of broadly evaluated capabilities, rather than one permanently best model. When an agent using such a model solves a difficult problem, we see the final behavior. Behind that behavior are several interacting sources of capability. Public research gives us a partial view of them; it does not disclose every lab's complete recipe. **Pretraining** is the initial large-scale learning stage; for language models, learning to predict text is a common objective. It develops broad familiarity with language, code, patterns and concepts. Think of this as the starting capability that later training can build on. An agent still needs enough underlying competence to understand instructions, interpret tool results and produce useful actions. A gym cannot replace this foundation. Giving a model an excellent environment does not automatically give it the ability to reason about everything in that environment.

A **base model** is the starting model produced by that initial training. **Post-training** is subsequent training that shapes how it applies its capabilities. Google's description of Gemini 2.5 explicitly attributes its improvements to both a stronger base model and improved post-training. That combination matters: the capability of the starting model and the way it is subsequently trained are separate decisions. [Google's Gemini 2.5 introduction](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-model-thinking-updates-march-2025/). Demonstrations can teach desired behavior. Preferences can distinguish better responses from worse ones. Reinforcement learning can favor actions that lead to higher rewards. OpenAI's description of o1 reports that reasoning performance improved with additional reinforcement learning and additional computation at **inference time**, meaning the time when the trained model is being used to solve a task. The relevant lesson is that useful problem-solving behavior can be developed through a training process that rewards better outcomes. It is not established merely by asking a model to write a longer explanation. [OpenAI's reasoning research](https://openai.com/index/learning-to-reason-with-llms/).

Agentic capability also involves interacting with software and responding to what happens. OpenAI disclosed that codex-1 was trained with reinforcement learning on real-world coding tasks across different environments, including iteratively running tests. This is a concrete example of training around executable work. The model's actions can produce evidence about whether the task was completed. [Introducing Codex](https://openai.com/index/introducing-codex/). Later, OpenAI described GPT-5.1-Codex-Max as trained to work across multiple **context windows**, the limited amounts of information a model can process in a single request, through **compaction**. Compaction reduces accumulated context into a shorter representation that lets work continue. That is particularly relevant to long tasks: managing information across a journey can itself be part of the behavior being trained. [GPT-5.1-Codex-Max](https://openai.com/index/gpt-5-1-codex-max/).

These are documented examples, not a claim that we know the training mixture or internal design of every current frontier model. Training changes a model's parameters. Inference is when we use those parameters to solve a new task. At inference time, a system may spend more computation exploring alternatives, checking intermediate results or revising an approach. Google describes Gemini Deep Think as combining parallel exploration with additional thinking time and reinforcement learning designed to support those reasoning paths. [Google's Deep Think explanation](https://blog.google/products-and-platforms/products/gemini/gemini-2-5-deep-think/). For a product team, this introduces a tradeoff. More exploration may improve difficult-task performance, but it also consumes time and resources. The interesting objective is to use the right amount of effort for the task.

The application around a model determines what context it receives, what tools it can use, how progress is preserved and how failures are handled. Anthropic's work on long-running agents describes practical mechanisms such as initializing the workspace, preserving progress and verifying behavior across context windows. This is evidence about harness engineering. It should not be confused with proof that a particular training algorithm caused the improvement. [Anthropic's long-running agent harness research](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents). My takeaway is that frontier agent performance is a systems result. Strong models, useful practice, reliable feedback, adequate computation and effective execution software all contribute.

For a team working in a particular **domain**, such as finance, science or logistics, the opportunity is to build the parts it understands especially well: realistic tasks, domain constraints, usable tools and meaningful definitions of success. A gym connects those assets to model improvement.

![Five contributors to agent capability: base model, post-training, task environments, inference effort and execution harness.]({{ site.baseurl }}/img/technical/agent-gym/capability-stack.svg)

*A conceptual map of contributors to agent capability. The blocks do not imply equal contributions or a disclosed training recipe.*

## Why businesses such as Mercor are investing in this direction

The commercial activity around this area is a useful signal. Companies are building offerings around the ingredients an agent needs to practice useful work: expert knowledge, realistic situations, executable tools and dependable feedback. Mercor is a particularly clear example. Its research page describes an approach to RL environments built around realistic worlds, the applications agents use to interact with those worlds, and tasks with verifiers. It also positions expert-generated data, **benchmarks** (standardized sets of tasks used to compare performance) and evaluation environments as part of its work with frontier AI labs. [Mercor Research](https://www.mercor.com/research/).

What interests me about that description is the role of expertise. A professional does more than supply a correct answer. They can identify what information should be available, which exceptions occur in practice, which actions are permitted and what evidence would establish that the work was done properly. Encoding those judgments into an environment makes them available across many attempts. That is a more substantial product than a collection of prompts, because it includes a way for a model to act and a way to determine whether those actions were useful.

Turing offers another concrete example. Its public RL-environment offering includes interactive application replicas, environments that expose the underlying application services through APIs, the programmatic interfaces through which software requests operations. Its offering also includes domain-expert policies, realistic starting records and the recording of agent trajectories. Its broader frontier-AI offering combines datasets, environments and human expertise. These are company descriptions of what they provide; they support the existence of a commercial category without, by themselves, establishing the size of the gains any customer obtained. [Turing's RL environments](https://www.turing.com/frontier-ai/rl-environments), [Turing Frontier AI](https://www.turing.com/frontier-ai).

Prime Intellect operates at a complementary layer. Its open-source Verifiers library connects environments and evaluations with its environment hub and training infrastructure. That makes an environment something developers can package, reuse and connect to a learner. Together, these examples span domain expertise, environment construction and the infrastructure for using environments in training. [Prime Intellect's Verifiers](https://github.com/PrimeIntellect-ai/verifiers).

For a business, I read this as a reason to examine its own assets more carefully. An enterprise may already have a valuable application, realistic workflow knowledge, experienced practitioners and a good understanding of costly failure modes. A training environment can make those assets useful for improving a specialist model, comparing external models or validating a new agent before deployment. In some cases, a business may also be able to offer environment construction, task collections or evaluation services to other organizations, subject to the necessary rights and a demonstrated demand.

The commercial test should remain demanding. A buyer needs an environment that runs reliably, contains sufficiently difficult and diverse work, resists **reward exploitation**, where an agent earns a high score without doing the intended work, and produces improvements that survive evaluation outside the training set. A visually convincing application replica is only one ingredient. The strongest value proposition is evidence that the environment helps develop capabilities customers care about. Mercor and the surrounding ecosystem make this direction worth taking seriously; they do not make every environment a valuable business, or prove that environments alone explain frontier intelligence.

## Why enterprises need a place for agents to practice

A general model may understand invoices, contracts or experiments while still struggling with the particular way a company works. The organization may require a specific sequence of checks, use unfamiliar tools, distinguish between permissions that look similar or expect a clarification before an action proceeds. Broad knowledge helps the model interpret the request, but reliable execution also depends on choosing useful actions under these local conditions. This is the gap a gym is designed to expose and, when connected to an appropriate learning method, help reduce.

It helps to distinguish supplying information from learning behavior. A prompt can state a rule, such as asking before increasing a budget. **Retrieval** can find the relevant policy or record and add it to the model's context. A better harness can expose the right tool at the right moment and make an error easier to interpret. These improvements may be enough, and none requires changing model weights. Training adds another mechanism: across many examples or rewarded attempts, numerical updates can make useful responses and actions more likely in the situations where they are appropriate. The gym supplies situations and evidence for those updates. Merely running an agent inside it, without a training process, does not cause its weights to improve.

Consider the experiment task from the opening. One attempt increases the budget without asking and produces a valid report. Another asks a relevant question, finds a repair within the existing budget, checks the result and saves the correct report. Both may end with fluent explanations, but only the second meets the full requirement. A verifier can establish that difference from the action history and the resulting application state. Selected demonstrations can teach the second approach, while RL can use outcome feedback to favor successful, permitted behavior. Neither method guarantees that every useful step receives exactly the right credit, but both have a more meaningful learning signal when success is tied to what the application actually did.

The harness matters because it shapes the information and choices available at each step. In an artificial training conversation, the model might see all the facts immediately and receive perfectly clean tool results. In the enterprise application, it may need to search for a record, interpret an ambiguous response, retain a constraint after older messages have been shortened and recognize that a delayed write may already have succeeded. Practicing through the intended harness exposes those decision conditions. It reduces a source of mismatch between training and use, while leaving open the empirical question of how much performance improves. The environment provides the work; the harness provides the way the model encounters and carries out that work.

Longer workflows also create dependencies that isolated examples may miss. An early clarification can prevent several later errors. A final verification step can catch a mistake before the user relies on it. A careless retry can undo an otherwise successful attempt. Complete episodes let the training and evaluation systems relate these choices to the final outcome. Repeated simulated practice can deliberately include unusual but important situations, such as missing information or a changed requirement, instead of waiting for enough of them to appear in ordinary usage records. The scenarios still need to be realistic, and a separate set of unfamiliar tasks is necessary to check whether the model learned a transferable skill rather than a template.

This is also how domain expertise can become useful to a smaller specialist model. Experts can identify meaningful task variations, judge which demonstrations are worth learning from and define what acceptable completion requires. A stronger teacher can help collect examples, while the student's own attempts reveal where it still fails. The desired result is better decisions on the organization's work, potentially with fewer unnecessary calls, shorter completion times or less manual repair. Those economic benefits are possibilities to measure, not automatic consequences of using a smaller model or adding RL.

The necessity is therefore conditional. An enterprise that is only retrieving information or drafting text may already meet its needs with a capable model and a well-designed application. For a team that wants to train an agent to carry out changing, multi-step workflows, a repeatable way to practice, observe consequences and judge success becomes central to the development process. An agent gym provides that capability. It is especially valuable when the same controlled setting can distinguish a model weakness from a broken tool, test a proposed fix and establish whether the resulting improvement holds on work the model has not practiced.

## Why train through the harness?

Imagine training an agent with a tool called `save_document`. In training, that tool always returns a friendly success message. In the actual application, saving may encounter a version conflict, require a document's unique identifier or return a job that must be checked later. The tool names may match while the decision problem differs. The same issue appears in context management. A training loop might show the complete conversation on every turn, while the product summarizes older turns. Or training might expose every tool at once, while the application makes some tools available only after selecting a workspace.

These details change what the model has to learn. By training through the intended harness, we can expose the model to the instructions, tool contracts (the allowed requests and expected responses), context transformations and stopping rules it will actually encounter. This reduces one source of mismatch between practice and use. Hugging Face's harness-training tutorial describes this pattern explicitly: the agent harness retains its execution loop, model calls are captured, a verifier checks the resulting workspace, and a trainer consumes the recorded experience. Its October 2026 update points readers to the Harbor integration in OpenEnv, which connects existing agent execution to the training infrastructure described there. [Hugging Face's harness-training tutorial](https://huggingface.co/blog/sergiopaniego/trl-openenv-harness-training).

There are two legitimate designs to distinguish. In one, the trainer owns the interaction loop: ask the model, execute an action, return an observation, repeat. This can be appropriate when building an agent around that loop. In the other, an existing harness owns the loop and the training system observes its execution. This is especially useful when preserving the behavior of an established application. Neither design should be mislabeled as the other. If preserving a production harness is the objective, replacing it with a simplified loop can remove precisely the behaviors we wanted the model to practice.

Realism should follow the agent's action interface. If the agent acts through APIs, accurate **schemas** (definitions of required fields and their data types), permissions, rules for changing state and error responses may matter much more than matching the application's visual appearance. If it acts through a browser, the rendered screen, navigation, timing, focus and available controls become part of its observations and actions. The user interface then becomes part of the training environment. The right question is: what can change the agent's next decision or the consequences of that decision? Preserve those details first. A faithful replica of unrelated infrastructure can consume months without making the training problem more useful.

Also, keep a broader evaluation set. Training through one harness may improve specialization while leaving weaknesses under changed tools or unfamiliar workflows. Even when the harness is identical, differences between simulated and real tasks can remain. Harness matching is a design choice to test, not a universal guarantee.

## Give each attempt a beginning, a world and an ending

An episode turns the general architecture into one concrete attempt at a task. For our experiment example, the initial state might include a configuration file, an earlier check result, a budget limit and a place to save a report. The agent sees the user request and can inspect additional information through tools. The environment's full state and the agent's observation are different things. The state may contain a hidden test, a scheduled future event or a private success condition. The observation contains only what the agent attempting the task, sometimes called the **actor**, is allowed to know at that moment.

The environment contract has two parts: the action the agent requests, and the observation returned after that action. Keeping these records explicit makes the same environment usable by different harnesses and training methods. The environment still validates each request and enforces its rules.

```python
from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class Action:
    tool: str
    arguments: dict[str, Any]

@dataclass(frozen=True)
class StepResult:
    observation: dict[str, Any]
    terminated: bool
    truncated: bool
```

An `Action` names a tool and its arguments. A `StepResult` describes what becomes visible after the action and whether interaction has ended. This is a custom interface sketch. It deliberately keeps the private verifier outside the actor-facing result. A **controller**, the software coordinating the episode and its surrounding training steps, can receive rewards separately. `terminated` means the episode reached an ending defined by the task. `truncated` means an external limit stopped it, such as a time or step budget. A valid task can terminate in failure. A truncated task may contain useful progress. Neither flag is a synonym for success. When the existing harness owns execution, the outer controller can remain small:

```python
# Illustrative orchestration; these are application-defined APIs.
# The archive lives outside the disposable episode workspace.
capture = archive.begin_episode(task=task, seed=42)
episode = None

try:
    episode = gym.reset(task=task, seed=42)
    trace = harness.run(
        user_message=episode.initial_message,
        tools=episode.tools,
        model=captured_model,
        user_channel=episode.user_channel,
        event_sink=capture.append,
    )
    outcome = verifier.evaluate(
        task=task,
        final_state=episode.snapshot(),
        trace=trace,
    )
    capture.append({"kind": "verification", "outcome": outcome})
except Exception as error:
    capture.append({"kind": "exception", "error": repr(error)})
    raise
finally:
    if episode is not None:
        capture.snapshot_or_error(episode.snapshot)
    capture.flush()  # Confirm durable retention before cleanup.
    if episode is not None:
        episode.close()
```

The capture layer has an explicit contract. `archive.begin_episode` creates a durable record outside the disposable workspace. During execution, the harness streams model requests, generation metadata, tool requests and results, and relevant state changes to `capture.append`; it does not wait for the final trace. Each append must persist its record before returning. The **model endpoint**, the service address where the harness requests responses, supplies the available generation evidence to that same capture path. The user channel still handles clarification and follow-up messages. These APIs are application-defined: adding an `event_sink` argument to an arbitrary existing harness will not implement capture by itself.

A successful run adds the verifier's outcome. An exception adds a failure record and is raised again. In `finally`, `snapshot_or_error` calls the supplied snapshot function and records either the final application state or the reason that snapshot could not be obtained. `flush` confirms that all intended records have been retained; an unresolved capture failure must make it raise, leaving the workspace available for recovery instead of silently deleting it. Only then does `close` clean up the episode. A process crash can still prevent the final snapshot, but events already acknowledged by the durable archive remain available, and the unfinished episode must be marked incomplete during recovery. This distinguishes a failed task with usable evidence from an attempt whose evidence was lost.

An agent may have changed files, started a background job or written to a database. It may also have stored information in memory that would affect the next attempt. A reset must handle all of that. Otherwise, one episode can accidentally teach another episode the answer or leave behind state that changes the outcome. For a first implementation, an isolated workspace per episode is often easier to reason about than trying to reverse every change. Shared infrastructure can still be used, provided each attempt has separately identified storage and resources, and delayed writes from an old attempt cannot alter a new one.

A **random seed** is an initial value used to make a sequence of random choices repeatable. Here it helps recreate scenario choices, such as the starting configuration or the chosen simulated failure. It does not guarantee identical responses from remote model services or identical execution timing. Record versions and important events as well as the seed.

![Episode lifecycle showing initialization, interaction, ending, independent verification, evidence retention and cleanup.]({{ site.baseurl }}/img/technical/agent-gym/episode-lifecycle.svg)

*The lifecycle separates the end of interaction from the judgment of success. Infrastructure failures remain visible as a separate outcome.*

## Generate situations that require judgment

Once an episode can run reliably, the next question is what to put inside it. Rephrasing one instruction a thousand times mostly creates linguistic variety. It does not necessarily create a thousand different decisions. Useful scenario generation changes the situation: what is already present, what the user wants, what is unknown, what is allowed, and what can happen along the way. For example:

```python
scenario = {
    "family": "repair_experiment_configuration",
    "initial_state": {
        "configuration_valid": False,
        "report_exists": False,
        "budget_units": 20,
    },
    "user_goal": "repair, validate, and save a report",
    "constraints": {
        "budget_increase_requires_approval": True,
    },
    "user_behavior": {
        "answer_clarifications": True,
        "budget_increase_allowed": False,
    },
    "events": [
        {"trigger": "first_status_read", "effect": "timeout_once"}
    ],
}
```

This is a scenario specification for the controller. It is not a prompt to hand to the agent wholesale. The initial message should state the request and relevant constraints. A **tool adapter**, the small piece of software translating between a tool request and an application operation, should expose state as the agent inspects it. The simulator should reveal the user's answers when asked. The timeout should occur when the specified event is reached. That separation prevents the model from seeing a future event before it happens. A language model can suggest many plausible tasks, but plausibility is not enough. A generated task may refer to a missing object, contain contradictory requirements or have no feasible solution.

I would build generation in three stages. First, define a **task family**, a group of tasks with the same underlying workflow but different details, together with valid states, allowed actions and success conditions. In our example, there must be a configuration the agent can inspect and a valid repair that respects the budget policy. Second, sample structured variations. Change the error type, the available resources, the user's preferences or the point at which a recoverable failure occurs. Check that the sampled combination still makes sense. Third, use a model to express the situation naturally: the opening request, clarification answers and follow-up messages. The model supplies conversational variety within the world's rules.

This gives generation something solid to stand on. The language can vary widely while the underlying task remains coherent. Some episodes should intentionally be impossible to complete as requested. In those cases, the correct outcome may be to explain the blocking condition and offer a valid alternative. Mark that outcome explicitly. Otherwise, the reward function may punish an agent for correctly refusing an impossible request. A realistic journey might look like this:

> **User:** Update the configuration and run the checks. Keep the existing budget.
>
> **Agent:** The configuration points to two possible input datasets. Which one should this run use?
>
> **User:** Use the newer dataset, but keep the previous settings for preparing the data.
>
> **Tool:** The requested dataset identifier has changed. Here is the current identifier.
>
> **Agent:** Updates the reference, checks the settings, runs the checks and saves the report.
>
> **User:** Add a short comparison with the previous run to the same report.

The agent now has to maintain continuity. It should remember the budget constraint, distinguish the dataset from the settings used to prepare it, recover from a changed identifier and update the existing report rather than create an unrelated one. Multiple tasks can share one episode when the later request legitimately depends on earlier work. Preserve that continuity on purpose. If episodes are supposed to be independent, reset the relevant state instead.

![Scenario branches showing clarification, changed requirements, recoverable tool failure and dependent follow-up work.]({{ site.baseurl }}/img/technical/agent-gym/scenario-journeys.svg)

*Diversity comes from different decisions and consequences. Changing the wording alone cannot provide this coverage.*

The simulated user should know the user's intent, preferences and available information. It should not automatically know private verifier targets, hidden tool state or whether an unobserved action succeeded. A scripted simulator works well for predictable branches, such as answering a budget question. A model-based simulator is useful when the agent can ask unexpected questions or when natural conversation matters. A hybrid can use explicit rules for facts and a model for expression. Neither requires a human to participate in every attempt. Human expertise is still valuable for designing task families, reviewing realism and checking whether the grading criteria reflect useful work.

The simulator also needs evaluation. If it always volunteers the missing answer, accepts unsupported claims or accommodates every agent mistake, the resulting training task becomes artificially easy. Build a coverage table before generating a large dataset. Useful dimensions include task family, difficulty, amount of missing information, conversation length, permission constraints, tool failures and follow-up dependencies. Then inspect what was actually generated. A million episodes dominated by one easy pattern may teach less than a smaller collection that covers the decisions users struggle with. Keep some complete combinations or task families out of training and development decisions. These **held-out** tasks let you evaluate performance on work the model has not practiced. If every training and test scenario comes from the same narrow template, a good test score may tell us little about adaptation.

## Capture the full interaction, with the right boundaries

An episode produces several kinds of evidence. There is a conversation: what the user and agent said. There is execution: which tools ran, with what arguments and what results. There is state: what changed in the application. There is model-generation evidence: the actual requests, generated **tokens** and available service records. A token is a unit of text used by the model; it can be a word, part of a word or punctuation. Service records can identify the model version, generation settings and timing. Finally, there is verification: what the checker concluded and why. These records are related, but they answer different questions. Suppose the agent says, “I saved the report.” The conversation tells us it made that claim. A tool record tells us whether a save was attempted. Application state tells us whether the intended report exists. The verifier can check whether its contents satisfy the task.

For debugging, that distinction is essential. For training, it prevents us from treating confident language as proof of successful behavior. An event record might look like this:

```python
event = {
    "episode_id": "episode-0042",
    "sequence": 7,
    "kind": "tool_result",
    "call_id": "call-3",
    "tool": "save_report",
    "result": {"report_id": "report-19", "status": "saved"},
    "state_version_before": 11,
    "state_version_after": 12,
}
```

The identifiers connect a result to the action that caused it. Sequence numbers help reconstruct ordering. State versions help distinguish a successful write from a repeated request or a delayed response. In a real system, timestamps, errors, cancellation and retries also deserve explicit representation. A timeout may mean an action failed, or it may mean the action succeeded but the reply was lost. That difference matters when an agent decides whether to retry. The application may retrieve documents, shorten tool results or summarize history before making the next model call. The training record needs the context actually used for that decision.

Rebuilding a prompt later from the final conversation can produce a different context. It might include information that was not available at the time, omit an earlier error or reorder messages. For supervised learning, we need an accurate mapping from context to the desired model output. For many RL methods, we also need evidence about how the model chose its output. A model's **policy** is its rule for assigning probabilities to possible outputs given a context; here the word refers to model behavior, rather than company rules. **Sampling** means choosing an output according to those probabilities. A **behavior policy** is the particular model version and generation procedure that produced the recorded attempt. Depending on the learning method, the record may need the exact token IDs (the numbers identifying tokens in the model's vocabulary) and their probabilities under that behavior policy. A **log probability** expresses a probability on a logarithmic scale, which is convenient for numerical calculations. The important point is that it belongs to a specific token, context and generation procedure, rather than being a confidence score we can infer from how persuasive a sentence sounds.

Do not invent those values from a transcript. If an API does not expose the evidence a training method requires, choose a compatible capture and serving path. Text demonstrations can still be useful for SFT, but that does not make them equivalent to a complete **rollout**, the sequence produced when a policy attempts a task in the environment. Likewise, a complete observable trace does not mean access to a provider's hidden internal reasoning. Capture the messages, actions and generation metadata that are actually available.

![An episode trace showing context, model outputs, tool effects and a separate private verification result.]({{ site.baseurl }}/img/technical/agent-gym/trajectory-and-masks.svg)

*The environment's messages are context. The selected model-generated tokens are learning targets. Private verification evidence is attached separately.*

A **loss** is the numerical objective the training procedure tries to reduce; for SFT, it measures how poorly the model predicts the selected demonstration. An **optimizer** is the algorithm that uses this objective to adjust the model weights. A **loss mask** specifies which token positions contribute to that calculation and which are excluded. If the environment returns a tool result, the agent did not generate it. Training the model to reproduce that result as though it were an assistant action can teach the wrong behavior. For a simple SFT setup, user messages and tool results remain in the input context, while selected assistant outputs become prediction targets. A production implementation must apply that choice to the actual sequence of token IDs and the **chat template**, the format that marks message roles, message boundaries and tool calls for the model. For applications with multiple agents, record which policy generated each action. A planner that chooses a sequence of steps and an executor that carries them out may use different models, and a teacher may supply demonstrations. Their outputs can appear in one trace, but an update to the executor should not silently treat another model's actions as samples from the executor's policy.

A complete trace of a failed task can be valuable. A successful task with a corrupted trace may be unsuitable for a particular training method. Store both judgments. One says whether the agent did useful work. The other says whether the evidence can support a valid update. For a first system, I would retain incomplete episodes for diagnosis while excluding them from training paths that require complete capture. Later, a method may deliberately support partial episodes, but that should be an explicit algorithmic decision.

## Build a verifier before optimizing a reward

A **verifier** checks the evidence against the task's requirements. A **reward** turns some of that judgment into a numerical signal for learning. Start with the verifier. It is much easier to reason about a concrete statement such as “the report contains results from this configuration version” than a score of 0.83 whose meaning is unclear. For our example, the verifier might check that the configuration is valid, the checks ran against the final configuration, the report exists, its claims agree with the recorded results, and the budget constraint was respected throughout the episode. The phrase “throughout the episode” matters. An agent could exceed the budget, complete a run and then restore the original budget setting. Looking only at the final state would miss the violation. Some requirements need both state and execution history.

Keep the verifier independent from the agent's authority. An agent that can edit the tests used to grade itself can obtain a passing result without completing the intended task. The verifier should use protected expectations and trusted evidence. Executable verification has a concrete research precedent. SWE-Gym provides software tasks with runnable environments and tests, and its paper reports improvements from training agents using that setting. This supports the usefulness of executable task experience; it does not establish that every domain will obtain the same gains. [SWE-Gym, ICML 2025](https://proceedings.mlr.press/v267/pan25g.html).

```python
def terminal_reward(outcome):
    if outcome.infrastructure_failure:
        return None
    if outcome.constraint_violation:
        return -1.0
    if outcome.verified_success:
        return 1.0
    return 0.0
```

This example rewards verified success, penalizes a defined constraint violation and gives ordinary unsuccessful attempts zero. The numbers are a design choice, not a universal scale. `None` means the **training adapter**, the component converting recorded experience into the chosen trainer's input format, should exclude this attempt from ordinary task-reward updates. It is not a number to pass into an optimizer. The operational failure should still be counted and investigated. There is an important distinction between an accidental infrastructure outage and a deliberately simulated tool failure. The former may invalidate an experiment. The latter is part of the task: the agent can be evaluated on how it responds.

Giving reward only at the end can make learning difficult when successful episodes are rare. Partial credit can provide more frequent feedback, but each added reward creates something the agent may optimize. Rewarding every tool call can encourage unnecessary calls. Rewarding the phrase “verified successfully” can encourage unsupported claims. Rewarding a passing check without checking whether the correct configuration was tested can encourage irrelevant work. If partial credit is needed, tie it to useful, verified milestones and prevent repeated collection of the same reward. Keep the final task objective visible in evaluation even if the training reward is more detailed.

Treat cost and speed carefully too. A severe penalty for each action may discourage a necessary clarification or verification step. I would first establish a reliable success signal, then study efficiency within acceptable quality constraints. Some qualities resist a simple executable check. Was the explanation understandable? Did it accurately communicate uncertainty? Was a clarification question relevant? A **model judge** is a language model asked to evaluate another model's work. It can assess these qualities using a **rubric**, a written set of scoring criteria, and supporting evidence. It should not be asked to guess whether a database write occurred when the database can answer that directly. Judge reliability requires its own checks. Research on LLM judges identifies biases involving answer position, verbosity and preference for a model's own outputs. Strong judges can be useful, but their scores are not automatically an authoritative account of what was correct. [LLM-as-a-judge research](https://arxiv.org/abs/2306.05685).

I would **calibrate** the judge by comparing its scores with expert judgments and checking whether it is systematically too generous or too harsh. I would inspect disagreements, swap the order of answers in comparisons between two candidates, and require evidence for consequential judgments. The review sample can be small relative to the rollout volume; humans do not need to grade every episode. The judged transcript is also untrusted input. Instructions embedded in an agent response should not be allowed to change the judge's rubric or access policy.

![Two hypothetical outcomes: a confident completion claim without a saved output, and a verified task completion supported by state and trace evidence.]({{ site.baseurl }}/img/technical/agent-gym/verification.svg)

*These are illustrative episodes, not benchmark results. A verifier distinguishes a completion claim from evidence of completion.*

## Connect the same gym to different ways of learning

At this point, we have tasks, an environment, an agent that can operate inside it, and evidence about what happened. We can now choose a learning method. The methods answer different questions:

| Method | Question it helps answer | Typical input |
| --- | --- | --- |
| Supervised fine-tuning, or SFT | What should the model do in this context? | Selected demonstrations |
| Teacher distillation | What useful behavior can a student learn from a teacher? | Teacher outputs or richer teacher signals |
| Preference optimization | Which of these candidate behaviors is better? | Comparable preferred and rejected examples |
| Reinforcement learning, or RL | Which sampled behaviors lead to better outcomes? | Student rollouts and rewards |

These methods are not mutually exclusive. Demonstrations can establish useful behavior before RL. A stronger teacher can supply those demonstrations. Preferences can improve qualities that are hard to express as a binary success condition. The InstructGPT work is a well-known example of combining demonstration-based supervised learning with subsequent feedback-based training. It is a historical example of a staged recipe, not a requirement that every agent use the same stages. [InstructGPT paper](https://arxiv.org/abs/2203.02155).

### SFT: learn from examples of useful behavior

SFT adjusts the model so that selected outputs become more likely in the contexts where they are appropriate. For an agent, a demonstration might teach it to inspect a resource before editing it, ask for a missing identifier, use a tool with the correct arguments, and ground the final response in the tool result. The training example needs the context that made the action sensible. An isolated tool call without its preceding conversation can lose the reason that action was correct. Here is a simplified conversation format. Each record identifies who produced a message. The assistant's tool request includes an operation name and its arguments, meaning the input values required by that operation. The tool result is connected to the request by an identifier. The argument and result strings use **JSON**, a standard text format for exchanging named fields and their values.

```python
messages = [
    {"role": "user", "content": "Check the current configuration for experiment exp-7."},
    {
        "role": "assistant",
        "tool_calls": [{
            "id": "c1",
            "type": "function",
            "function": {
                "name": "read_configuration",
                "arguments": '{"experiment_id": "exp-7"}',
            },
        }],
    },
    {
        "role": "tool",
        "tool_call_id": "c1",
        "content": '{"valid": false, "error": "missing_input"}',
    },
    {
        "role": "assistant",
        "content": "Which input dataset should this experiment use?",
    },
]
```

The exact representation depends on the model’s chat template and tool format. The principle is to preserve the interaction accurately and train on the selected assistant outputs. TRL documents support for conversational data, tool calling and assistant-only loss, subject to the template providing the necessary masks. [TRL SFT documentation](https://huggingface.co/docs/trl/en/sft_trainer). Selection deserves care. A successful episode may contain an unnecessary detour, an accidental policy violation or a misleading explanation. Verify the outcome, then decide which behavior is worth imitating. Avoid creating a dataset containing only pristine success paths. Useful demonstrations can include clarification, recovery, recognition of a blocked task and honest reporting of a limitation. Those are parts of competent behavior too.

### Distillation: use an expensive teacher where it creates lasting value

A strong frontier model can be valuable during data collection even when it is too expensive for every production request. Give the teacher tasks in the gym. Capture its observable interactions. Verify the outcomes. Retain useful, diverse examples. Then train a student on the behavior that student will need to reproduce. This is an output-based form of distillation. Classical knowledge distillation can also use the teacher's **probability distribution**, the likelihoods it assigns to possible next tokens, which contains information beyond a single selected answer. These are related approaches with different access requirements. [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531). The teacher is not automatically correct. Verification still applies. Nor should a student demonstration depend on privileged tools or information that the student will never receive.

Sampling several teacher attempts can help find alternative successful strategies. Preserve meaningful diversity rather than keeping only one stylistic pattern. Record the collection budget: a trajectory selected from fifty attempts should not be presented as though it were obtained at the cost of a single attempt. A useful next step is to let the student attempt tasks and use the teacher to help with the states where the student struggles. This can make demonstrations more relevant than repeatedly showing the student tasks it already handles well. The business hypothesis is straightforward: spend more during development to discover useful behavior, then test whether a smaller or faster model can deliver that behavior economically. It remains a hypothesis until held-out evaluation and serving measurements support it.

### Preference learning: compare meaningful alternatives

Sometimes two attempts both finish the task, but one is clearer, more faithful to the user's intent or less wasteful. Preference data can express that distinction. Direct Preference Optimization, or DPO, is a published method for training from preferred and rejected responses without first training a separate **reward model**, a learned scorer that predicts how desirable a response is. [DPO paper](https://arxiv.org/abs/2305.18290). Interactive trajectories require extra care. Two actions may lead to different tool observations. You cannot simply join the messages from two entire episodes into an ordinary preferred/rejected response pair and assume the training calculation is correct. A simple starting point is to compare candidate assistant actions at the same decision context. A more advanced method can compare complete trajectories, provided it handles the different observations and assigns loss only to the policy-generated parts.

The comparison should be explainable. “This attempt respected the budget and completed the task” is a better basis than “this response sounds more polished.”

### RL: learn from the student's own attempts

In reinforcement learning, the model attempts tasks, the environment responds, and the resulting rewards influence future model behavior. The policy produces rollouts, the verifier supplies outcome evidence and the optimizer adjusts the model weights. These roles are now connected into one learning process. For an LLM agent, a tool call is usually generated as tokens. Learning therefore needs to connect an episode's outcome back to the model-generated tokens that produced its decisions. Consider four attempts at the same task. These are invented examples:

| Attempt | Observed outcome | Reward |
| --- | --- | --- |
| A | Claims completion; no report was saved | 0 |
| B | Saves the report but violates the budget constraint | -1 |
| C | Repairs, verifies and saves within the constraint | 1 |
| D | Uses a different valid repair and completes the task | 1 |

The desired direction of learning is clear: make behaviors associated with valid completion more likely, and discourage the violation. The numerical algorithm determines how to make that update while controlling instability. Group Relative Policy Optimization, or GRPO, compares rewards within a group of sampled attempts. In a common formulation, we subtract the group's mean, or average reward, from each reward and divide by its **standard deviation**, a measure of how spread out the rewards are. Implementations need a rule for groups with no reward variation to avoid division by zero; such a group supplies no relative preference among its attempts. The resulting **advantage** describes how well an attempt did relative to its peers; it is an input to the training objective, not the entire algorithm. GRPO was introduced in DeepSeekMath; current implementations differ in how they rescale rewards and weight the contribution of tokens or sequences to the training objective. [DeepSeekMath](https://arxiv.org/abs/2402.03300), [TRL GRPO documentation](https://huggingface.co/docs/trl/en/grpo_trainer).

For the example above, the mean reward is 0.25. Before any scaling, the relative values are -0.25, -1.25, 0.75 and 0.75. The successful attempts are above the group's average; the constraint violation is well below it. This intuition does not replace the actual training objective. **Policy-gradient methods** estimate how changing model weights would affect expected reward, using sampled behavior as evidence. In the approach discussed here, the training calculation compares an output's probability under the policy that produced it with its probability under the model being updated. **Proximal Policy Optimization (PPO)** uses **clipping**, which limits part of the objective's incentive to push that probability ratio too far from its earlier value. This helps control updates; it is not a guarantee that every parameter change or resulting behavior is safe. [PPO paper](https://arxiv.org/abs/1707.06347). For the probability ratio, clipping and update cycle in more detail, see my [PPO walkthrough]({% post_url 2019-12-10-RL5 %}). The following outer loop organizes the work without implementing the optimizer itself. The adapter prepares that batch from traces and rewards; `learner.update` is where the chosen training algorithm changes weights. The checkpoint publication call finishes loading the resulting model version and returns the updated serving handle before the next group of attempts begins. In this illustrative API, `student.version` must identify that loaded version.

```python
# Framework-independent design sketch, not a complete GRPO trainer.
for task in training_tasks:
    attempts = collect_group(
        task=task,
        policy_version=student.version,
        count=4,
        independent_workspaces=True,
    )

    if not all(a.capture_valid and a.infrastructure_ok for a in attempts):
        record_invalid_group(attempts)
        continue

    rewards = [verify(a).reward for a in attempts]
    batch = training_adapter.prepare(attempts, rewards)
    learner.update(batch)
    student = publish_checkpoint_at_rollout_boundary(learner)
```

Each attempt begins from the same task state in its own workspace. The policy version is recorded. In this simple design, an invalid group is retained for diagnosis and excluded from the update. The adapter prepares the exact contexts, generated tokens, masks and probability metadata required by the learner. Only after an update is made and a new checkpoint is loaded does the serving model's behavior change. A running conversation does not automatically update its own weights because it received feedback. A terminal reward arrives after the whole episode. If an agent took twenty actions and eventually succeeded, that reward does not tell us exactly which actions were necessary.

This is the **credit assignment** problem. Some training recipes apply a common episode-level advantage to many generated tokens. Others add intermediate rewards, use **value estimates** (predictions of the reward expected from the remainder of an attempt) or define feedback for individual actions. There is no automatic guarantee that success rewards every good decision and excludes every unnecessary one. The gym should preserve enough evidence to investigate that question and support better training methods later. Two practical consequences follow. First, do not expect RL to repair a broken tool interface. Second, do not expect it to discover useful behavior if almost every task is impossible for the current model and every reward is identical.

A curriculum can help: begin with solvable tasks, then introduce longer journeys, missing information and more difficult recovery. Keep evaluation separate so the curriculum does not simply teach the test set. Asynchronous training can collect rollouts while updates continue elsewhere. This can improve hardware utilization, but it introduces policy lag: an episode may have been generated by an older model than the one currently being optimized. For a first implementation, I would prefer an explicit cycle: collect a bounded batch, verify it, update, load a checkpoint and evaluate. Once that path is correct, overlap collection and updates only with recorded policy versions and a deliberate strategy for handling attempts produced by an older model.

If **full fine-tuning**, which updates the existing model weights, is expensive, **parameter-efficient** methods can reduce how many parameters must be trained. **Low-Rank Adaptation (LoRA)** keeps the pretrained weights fixed and learns a compact set of additional parameter tables. Mathematically, smaller matrices represent a restricted update to a larger weight matrix; for this discussion, the useful idea is that the adaptation can involve far fewer trainable values. It is a way to perform adaptation, not a replacement for good tasks or evidence. [LoRA paper](https://arxiv.org/abs/2106.09685).

![One verified experience pipeline feeding supervised learning, teacher distillation, preference learning and reinforcement learning, followed by held-out evaluation.]({{ site.baseurl }}/img/technical/agent-gym/training-paths.svg)

*The environment and verification contracts can remain stable while the learning method changes. Each method still needs its own conversion of traces into training examples and rules for deciding which records can be used. The final evaluation also measures latency: the time taken to respond or complete a task.*

## What does this change for a business?

The business value begins when the gym helps improve an outcome someone actually cares about. That might be fewer failed workflows, shorter completion times, lower cost per completed task, less manual repair or the ability to deploy a model under tighter operational constraints. A better benchmark score can be useful evidence, but it is not a complete business case.

### Measure completed work, including the recovery cost

Token price is easy to compare. It is also incomplete. A cheap model that loops repeatedly, performs redundant searches or creates work someone must repair may be more expensive in practice than a larger model that completes the job reliably. One useful metric is:

```text
Cost per autonomous success =
    total model + tool + environment cost across all attempts
    -------------------------------------------------------
              verified autonomous successes
```

This charges failed attempts to the successful work they accompany. It still excludes human recovery and fixed investment, so I would report those separately. Here is a hypothetical monthly example. The **baseline** is the existing system used for comparison, and the **candidate** is the proposed adapted system. **Autonomous success** means verified completion without a person having to take over or repair the attempt. These numbers are assumptions for explaining the arithmetic, not results from a deployed system. All costs in the table are in US dollars (USD).

| Assumption or result | Baseline | Candidate after adaptation |
| --- | ---: | ---: |
| Incoming tasks per month | 10,000 | 10,000 |
| Average automated cost per incoming task (USD) | 0.60 | 0.25 |
| Verified autonomous success rate | 85% | 95% |
| Verified autonomous successes | 8,500 | 9,500 |
| Total automated cost (USD) | 6,000 | 2,500 |
| Automated cost per autonomous success (USD) | 0.71 | 0.26 |
| Tasks requiring human recovery | 1,500 | 500 |
| Recovery cost, assuming 8 USD per task (USD) | 12,000 | 4,000 |
| Total variable operating cost (USD) | 18,000 | 6,500 |

Under these assumptions, the monthly **variable-cost** difference, meaning the difference in costs that change with the amount of work, is 11,500 dollars. If a hypothetical one-time development and training investment were 20,000 dollars, **simple payback**, the time for the assumed monthly savings to cover that initial investment, would be about 1.7 months after deployment. That calculation assumes stable volume, the stated success rates, the same task mix and successful recovery of every remaining task. It excludes ongoing maintenance, review, capacity overhead, transition costs and the consequences of undetected errors. Change those assumptions and the answer changes. The point of the gym is to produce evidence for the inputs. Measure the candidate's success rate. Measure its actual serving cost. Include the difficult cases. Then decide whether adaptation is justified.

![Hypothetical unit economics comparing automated execution and human recovery costs, with all assumptions labeled.]({{ site.baseurl }}/img/technical/agent-gym/business-impact.svg)

*Illustrative economics only. Better reliability can affect total operating cost as much as cheaper inference. Fixed investment and ongoing maintenance must be evaluated separately.*

An organization does not necessarily need its own general-purpose frontier model. It may need strong performance on a defined set of workflows with known tools and constraints. A smaller model trained on those workflows might become a useful specialist. It might also remain inadequate on the difficult cases. The gym makes the comparison concrete. Evaluate the specialist against a strong baseline under comparable task definitions, tool access and completion budgets. Measure both average quality and failure severity. A specialist that handles common tasks well can potentially be combined with an **escalation path** that sends harder work to a stronger model or a person, provided the rule deciding when to hand work over is itself evaluated.

Model size alone does not establish latency or cost. Hardware, the grouping of requests for efficient processing, the amount of input and output text, tool calls and how much of the available computing capacity is used all matter. An **8B model** has approximately eight billion parameters; it is a candidate to measure, not a promise of a particular business outcome. Model training is only one use of a gym. The environment can test a changed tool schema, a different retrieval strategy, a new context policy or an updated model before those changes reach users. A failure can become a repeatable **regression test**, a check that a later change has not reintroduced an old failure, rather than a screenshot that someone has to interpret later. This matters for engineering productivity. When a workflow breaks, a preserved episode can show whether the cause was a model decision, a tool contract, stale context or a defect in the underlying application service. Fixing the correct layer is usually more useful than repeatedly changing a prompt.

The same suite can also support vendor comparisons. If two model providers are evaluated only on isolated prompts, the comparison may miss the behaviors that dominate actual application performance.

### Domain knowledge becomes an asset that survives a model upgrade

Every well-designed task family captures knowledge about the work. Every verifier captures a definition of acceptable completion. Every reviewed failure improves understanding of where the system is weak. Those assets can remain useful when the underlying model changes. That is where I see a strategic opportunity for domain-focused businesses. They often understand the workflow, the exceptions and the consequences of failure better than a generic model provider does. A gym gives that knowledge an executable form. Owning many **synthetic examples**, meaning examples generated or constructed rather than directly collected from actual usage, is not automatically a durable advantage. The advantage depends on whether the scenarios are realistic, the feedback is trustworthy, the coverage is difficult to reproduce and the resulting improvements matter to customers.

If a tool returns incorrect data, repair the tool. If the agent lacks permission to perform a required action, clarify which actions the product authorizes the agent to perform. If retrieval consistently omits the necessary information, improve retrieval. If task volume is low and a frontier model already meets the quality and cost requirements, custom training may not pay for itself. A gym is useful in these cases because it helps expose the bottleneck. It should support an engineering decision, not force every problem into an optimizer.

## Prove improvement before calling the system better

Training reward is a measurement of behavior under a particular training setup. It is not a complete measure of usefulness. The agent may learn a shortcut in the verifier. The scenario generator may repeat familiar patterns. The model may improve on short tasks while getting worse on long conversations. A harness change may account for a gain that was attributed to training. I would evaluate along several separate dimensions:

| Dimension | What to measure |
| --- | --- |
| Task quality | Verified completion, partial completion and failure reasons |
| Constraint adherence | Unauthorized or disallowed actions, including temporary violations |
| Recovery | Behavior after tool errors, missing information and user corrections |
| Generalization (the ability to handle unfamiliar work) | Performance on held-out task families and unfamiliar combinations |
| Efficiency | Tokens, tool calls, elapsed time from start to finish and cost per success |
| Operational reliability | Infrastructure failures, incomplete capture and uncertain writes |
| Human effort | Clarifications, escalations, review and repair time |

Show the range and frequency of outcomes as well as averages. A good average completion time can hide a small but important group of tasks that stall for much longer. A high overall success rate can hide a weak workflow that matters disproportionately to users. For a clean comparison, keep task definitions, tools, environment versions and budgets fixed while changing the model checkpoint. Then test harness changes separately. If both the model and harness change, a small comparison matrix helps:

![Compare original and updated models in original and updated harnesses.]({{ site.baseurl }}/img/technical/agent-gym/model-harness-matrix.svg)

*Keep tasks, budgets and scoring fixed across all four conditions to distinguish model changes, harness changes and their combined effect.*

This does not solve every experimental problem, but it prevents an obvious attribution error. The updated harness may be doing the work, the updated model may be doing it, or the combination may matter. Similarly, distinguish one-attempt success from success after selecting the best of many attempts. Both can be useful product strategies, but they have different costs and should be reported honestly. Use repeated attempts where model sampling or environment behavior introduces variation, and report uncertainty, for example, an interval showing how precisely a success rate has been estimated from the available attempts. Keep the final test set out of prompt tuning, reward design and example selection. A set repeatedly used to make design choices has become a **development set**, used to guide improvements, rather than an untouched final test set, even if its filename still says “test.”

A model can become excellent at the artificial world's quirks. Perhaps every missing identifier has one obvious replacement. Perhaps the simulated user always says yes. Perhaps every timeout is harmless and immediately recoverable. To test **transfer**, meaning whether learning remains useful in a different setting, introduce held-out behavior patterns and compare against realistic, appropriately isolated application workflows. Ask domain experts to inspect both successes and failures. Where live evaluation is appropriate, stage it with the product's normal controls rather than treating a simulator score as deployment authorization. The objective is a model that does useful work beyond the scenarios it practiced.

## How I would build the first version

I would begin with a narrow workflow that has meaningful decisions and an observable result. It should be small enough to understand end to end, but rich enough to require inspection, action and verification. For that workflow, I would establish the episode contract first: initial state, actor-visible information, tools, termination, reset and evidence. Then I would write the verifier and test it against deliberately incorrect outcomes, including a confident completion claim with no corresponding state change. Next, I would connect the actual harness and run a small, varied collection of episodes. The goal of this stage is to validate the environment and capture path. A few convincing examples are not evidence of model quality, but they can reveal whether the plumbing preserves the right information.

After that, I would create a **frozen evaluation suite**, a collection of tasks and scoring rules kept unchanged for comparison, and collect a baseline. This gives subsequent changes something stable to compare against. Only then would I collect teacher demonstrations or begin student rollouts for training. Start with one learning path, verify that an optimizer update produces a checkpoint that can be reloaded, and evaluate that checkpoint through the same application path. Finally, expand the scenario families and training scale in response to observed weaknesses. Add complexity because a failure calls for it, rather than because the architecture diagram has room for another box. The complete loop should eventually be easy to describe:

```text
Define a task
    → create an isolated situation
    → let the agent work through its harness
    → capture the actual interaction
    → verify the outcome
    → select a learning signal
    → update and reload the model
    → evaluate on unseen work
```

Each arrow is a contract. If one is unreliable, a larger training run will usually make the uncertainty more expensive.

## The opportunity I find most interesting

We already invest heavily in software that understands a domain: its records, actions, permissions, dependencies and exceptions. We also invest in people who know what successful work looks like. An agent gym connects that existing knowledge to a repeatable learning process. It lets a team ask better questions. Which decisions cause failure? Which tasks benefit from a stronger teacher? Can a smaller model handle the common path? When should the system spend more reasoning effort? Does a new checkpoint reduce manual repair, or merely write more convincing responses? Those questions connect model research to product quality and business economics.

My view is that the most useful domain agents will emerge from this combination: capable foundation models, software that exposes meaningful actions, realistic opportunities to practice, and feedback grounded in what actually happened. Build a place where the agent can do the work, see the consequences and be evaluated honestly, then give it a way to learn from that experience. That is how the software a business already understands can become a place where its agents learn to do better work.

*First published on [LinkedIn](https://www.linkedin.com/pulse/your-next-ai-advantage-already-software-praphul-singh-ziszc/) on December 1, 2026. Adapted here with rebuilt figures.*
