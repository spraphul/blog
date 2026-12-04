# Blog figure sources

The Python builders in this directory produce the editable SVG figures under
`img/technical/`. Each builder or companion source file identifies the paper,
algorithm, or article from which the figure was reconstructed. Conceptual
examples are distinguished from experimental results.

Run a builder from the repository root, for example:

```sh
python3 figure_sources/book-summary/build.py
python3 figure_sources/agent-dreaming/build.py
```

The builders use Python's standard library unless stated otherwise. Shared
rendering helpers live in this directory. Lato fonts are distributed under the
SIL Open Font License included in `fonts/OFL.txt`; the smaller subset is embedded
in the diagrams so labels render consistently.

Some historical posts retain original experiment images where the underlying
samples, trajectories, or model states are unavailable. Those images are
preserved as evidence rather than replaced with newly simulated outcomes.
Equations that previously appeared as screenshots are now typeset in the
articles with MathJax.
