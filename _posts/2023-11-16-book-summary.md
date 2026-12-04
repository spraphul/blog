---
title: Efficient Book Summarization using Large Language Models
---

A book rarely fits neatly into the amount of text we want to send to a language model in one request. Even when it fits, asking for a short summary of hundreds of pages leaves a difficult decision to the model: which details deserve to survive? The opening chapter might establish a character whose importance becomes clear much later. A technical book might introduce a definition once and rely on it throughout. Losing either detail can produce a summary that reads smoothly but misses the point.

There are two straightforward ways to reduce the input. We can read the book in pieces and keep updating a running summary, or select useful passages first and ask the model to write from those passages. I will work through both, then combine them at the chapter level. These are practical designs rather than a measured comparison. The choice depends on the length of the book, the kind of summary we want, and how much source material we can afford to retain.

## Carrying a summary from one page to the next

The first approach maintains a small piece of working memory. Start with an empty summary, read the first page, and summarize it. For the second page, give the model both the new page and the summary so far. Repeat until the end. At each step, the model has to decide what to keep from the earlier text and what the new page changes. This is often called a rolling or refinement approach; the code is just a loop.

![A running summary is combined with each new page, then rewritten for the next step]({{ site.baseurl }}/img/technical/book-summary/rolling-summary.svg)

The useful part of this design is that later passages can change how earlier events are described. Its weakness is that the model sees the previous summary instead of the previous pages. Once a detail disappears from that summary, it is unavailable to subsequent steps unless we retrieve the original passage. Increasing the summary length can delay this loss, but it cannot guarantee that the model keeps the right details. It also increases the cost of every later request.

Here is the core loop. `generate` is a function supplied by the model-serving code: it takes a prompt and an output-token limit and returns the generated text. The transport layer and the model's chat template belong in that function, so the summarization logic does not depend on a particular endpoint.

```python
def summarize_pages(pages, generate, summary_tokens=700):
    summary = ""
    for page_number, page_text in enumerate(pages, start=1):
        if not page_text.strip():
            continue
        prompt = f"""Update the running summary using the new page.
Preserve important events, definitions, arguments, and their relationships.
Correct an earlier interpretation if the new page changes it.
Do not introduce facts absent from these inputs.

Summary so far:
{summary or '[No earlier pages]'}

Page {page_number}:
{page_text}

Updated summary:"""
        summary = generate(prompt, max_new_tokens=summary_tokens)
    return summary
```

Before sending each request, the serving wrapper should count tokens with the model's tokenizer, including its chat template. The instructions, previous summary, current page, and reserved output must fit the context window together. A PDF page is a convenient unit for this example, but a poor universal chunk size: one page may contain a heading and a paragraph, while another contains a dense table. Splitting at paragraph boundaries under a token budget is usually more predictable. Scanned pages also need OCR before this loop can use them.

For a long book, I would keep page references alongside the working summary. That makes it possible to reopen a passage when a later chapter exposes an ambiguity. A summary can say what happened; a reference lets us check whether that account is supported. Without references, repeated rewriting makes it increasingly difficult to trace a plausible sentence back to the book.

## Selecting passages before asking the model to write

Extractive summarization selects sentences from the original document rather than generating replacements. An abstractive model can then turn that smaller collection into connected prose. This reduces the input to the generator, although it moves the hardest question upstream. If the extraction stage drops an important passage, the writing stage has no reliable way to recover it.

TextRank represents sentences as nodes in a graph and connects sentences according to their similarity. A sentence receives a higher score when it is connected to other highly ranked sentences. We select high-scoring sentences and restore their original order before presenting them to the reader or the generator. This favors sentences that are well connected to the rest of the text; a rare but decisive detail may still receive a low score. The original method uses lexical overlap for sentence similarity, while embedding-based variants can use semantic similarity. [Mihalcea and Tarau's paper](https://aclanthology.org/W04-3252/) explains the graph-ranking formulation.

Clustering offers another way to choose representative sentences. Embed each sentence, divide the embeddings into clusters, and select a sentence near each cluster's center. The intuition is to cover different groups of related content instead of spending the whole summary on one frequently repeated topic. The BERT-based extractor described by [Derek Miller](https://arxiv.org/abs/1906.04165) follows this approach. A sentence near a center is representative in embedding space, which is useful but does not necessarily make it the most important sentence in the book.

![Graph ranking selects central sentences; clustering selects representatives from groups of related sentences]({{ site.baseurl }}/img/technical/book-summary/extraction.svg)

The [bert-extractive-summarizer library](https://github.com/dmmiller612/bert-extractive-summarizer) exposes this through a small interface. The `ratio` argument controls the approximate proportion of sentences selected. It is not a token budget, and it does not say that the retained text contains that fraction of the book's information.

```python
from summarizer import Summarizer

extractor = Summarizer()
text = "\n\n".join(page_text for page_text in pages if page_text.strip())
selected_text = extractor(text, ratio=0.2)
```

After extraction, we still need to count tokens before sending `selected_text` to the generator. Twenty percent of a very large book may remain too long. The writing prompt should ask the model to connect the selected material without filling gaps from its own knowledge. If two selected passages seem disconnected, retaining their section labels or nearby sentences may help more than asking the model to make the prose sound coherent.

## Combining the methods by chapter

Applying one extractor to the entire book can allow a long, repetitive chapter to dominate the selection. A chapter-level pipeline gives each part of the book an explicit place in the summary. First split the source into chapters, retaining their titles and page ranges. Select passages within each chapter, write a chapter summary from those passages, and then combine the chapter summaries in order. The final combination can use the same rolling update described earlier.

![Chapters are processed separately through extraction and summarization, then their summaries are combined in source order]({{ site.baseurl }}/img/technical/book-summary/chapter-pipeline.svg)

This arrangement makes intermediate outputs inspectable. If the final summary misses a chapter's central argument, we can check whether the extractor omitted the relevant passage, the chapter summarizer misunderstood it, or the final merge discarded it. Those failures need different fixes. Adding more tokens to the final request will not recover a passage that was removed at the first stage.

I would keep a small structured record for each chapter: its title, source range, selected passages, summary, and any unresolved names or references. For fiction, character relationships and turning points deserve explicit attention. For a technical book, definitions, assumptions, and the conditions under which a result applies are often more valuable than a collection of memorable sentences. The extraction budget should follow what the summary is for, rather than giving every page the same compression ratio.

## Checking what survived

A readable output is only the beginning of the evaluation. Take a sample of factual statements from the summary and locate their supporting passages. Then check coverage in the other direction: choose important points from the book and see whether the summary preserves them. The first check catches unsupported claims; the second catches omissions. They answer different questions, so neither replaces the other.

For a practical comparison, I would run the rolling, extractive, and chapter-level approaches on the same books with the same final length budget. Alongside source support and coverage, record the total input and output tokens, request count, and elapsed time. The chapter pipeline may allow some parallel work, whereas a rolling summary depends on the preceding response. Those are useful engineering differences, but quality still has to be checked against the source. The goal is a shorter account that preserves the book's important relationships, not merely a fluent piece of text about the same subject.
