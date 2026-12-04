"""Build an original, editable SALT schematic from the 2023 paper's method.

Source: https://arxiv.org/html/2310.05857v2#S4.SS1
The figure illustrates target selection, not an empirical result.
"""
from html import escape
import base64
from pathlib import Path
OUT = Path(__file__).resolve().parents[2] / 'img/technical/human-edit-alignment.svg'
parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="900" viewBox="0 0 900 900" role="img" aria-labelledby="salt-title salt-description">\n  <title id="salt-title">How SALT turns a human edit into training targets</title>\n  <desc id="salt-description">A model draft says patient takes one aspirin daily. The human edit says patient doesn\'t want to take aspirin. Sequence alignment marks takes, one, and daily as deleted or replaced draft tokens, giving the mask zero, one, one, zero, one. Likelihood raises the probability of all edited-summary tokens. Unlikelihood lowers the probability of the selected draft tokens. Each loss conditions on the same input and the prefix of its own sequence. This is a schematic, not an empirical result.</desc>\n  <metadata>Original vector schematic based on Yao, Schloss, and Selvaraj, Improving Summarization with Human Edits, EMNLP 2023, Section 4.1 and SALT l+u definitions in Section 6. https://arxiv.org/html/2310.05857v2</metadata>\n  <!-- Geometry and text are native SVG. No rasterized content or recolored source images. -->\n  <defs>\n    <marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto" markerUnits="strokeWidth"><path d="M1 1 L7 4 L1 7" fill="none" stroke="#c8c8c8" stroke-width="1.4" stroke-linejoin="round"/></marker>\n  </defs>\n  <g font-family="Lato, Arial, sans-serif" fill="#f4f4f4">']

def attrs(id_, role):
    return f'id="{id_}" data-role="{role}" data-editable="true"'

def text(id_, x, y, value, fill='#f4f4f4', anchor='start'):
    parts.append(f'''<text {attrs(id_, 'label')} x="{x}" y="{y}" font-size="24" fill="{fill}" text-anchor="{anchor}" font-weight="400">{escape(value)}</text>''')

def line(id_, x1, y1, x2, y2, fill='#555555', width=1.5):
    parts.append(f'''<line {attrs(id_, 'connector')} x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{fill}" stroke-width="{width}"/>''')

def path(id_, d, arrow=False):
    marker = ' marker-end="url(#arrow)"' if arrow else ''
    parts.append(f'''<path {attrs(id_, 'connector')} d="{d}" fill="none" stroke="#c8c8c8" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"{marker}/>''')
parts.append(f"""<rect {attrs('background', 'background')} width="900" height="900" fill="#101010"/>""")
text('heading', 42, 56, 'Learning from a human edit')
text('subtitle', 42, 94, 'SALT · likelihood + unlikelihood · schematic', '#bfbfbf')
line('top-rule', 42, 121, 858, 121)
text('draft-label', 42, 179, 'Draft', '#bfbfbf')
text('draft-sequence', 170, 179, 'patient takes one aspirin daily')
text('edit-label', 42, 231, 'Edit', '#bfbfbf')
text('edit-sequence', 170, 231, "patient doesn't want to take aspirin")
path('pair-to-align', 'M450 257 V291', True)
text('align-label', 450, 334, 'Align the draft and edit', anchor='middle')
words = ['patient', 'takes', 'one', 'aspirin', 'daily']
mask = [0, 1, 1, 0, 1]
text('token-row-label', 42, 411, 'Draft', '#bfbfbf')
text('mask-row-label', 42, 476, 'Mask', '#bfbfbf')
for idx, (word, selected) in enumerate(zip(words, mask)):
    left = 180 + idx * 132
    center = left + 60
    fill = '#dedede' if selected else '#181818'
    stroke = '#dedede' if selected else '#777777'
    foreground = '#101010' if selected else '#f4f4f4'
    parts.append(f'''<rect {attrs(f'token-{idx}-box', 'token')} x="{left}" y="376" width="120" height="52" rx="7" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>''')
    text(f'token-{idx}-label', center, 411, word, foreground, 'middle')
    line(f'token-{idx}-to-mask', center, 429, center, 447, '#888888')
    text(f'mask-{idx}', center, 476, str(selected), '#f4f4f4' if selected else '#bfbfbf', 'middle')
text('mask-legend', 450, 524, '1 = a deleted or replaced draft token', '#bfbfbf', 'middle')
path('align-branch', 'M450 548 V566')
path('likelihood-branch', 'M450 566 H237 V591', True)
path('unlikelihood-branch', 'M450 566 H663 V591', True)
line('loss-divider', 450, 615, 450, 810, '#484848')
text('likelihood-name', 237, 638, 'Likelihood', anchor='middle')
text('likelihood-formula', 237, 686, '−log p', anchor='middle')
text('likelihood-direction', 237, 730, 'Increase token probability', '#c8c8c8', 'middle')
text('likelihood-targets', 237, 773, 'All edited-summary tokens', anchor='middle')
text('likelihood-detail', 237, 807, 'Retained + inserted text', '#bfbfbf', 'middle')
text('unlikelihood-name', 663, 638, 'Unlikelihood', anchor='middle')
text('unlikelihood-formula', 663, 686, '−log (1 − p)', anchor='middle')
text('unlikelihood-direction', 663, 730, 'Decrease token probability', '#c8c8c8', 'middle')
text('unlikelihood-targets', 663, 773, 'Changed draft tokens only', anchor='middle')
text('unlikelihood-detail', 663, 807, 'takes · one · daily', '#bfbfbf', 'middle')
line('bottom-rule', 42, 838, 858, 838)
text('context-note', 450, 875, 'Same input U; each loss uses its own sequence prefix.', '#bfbfbf', 'middle')
font=base64.b64encode((Path(__file__).resolve().parents[1]/'fonts/Lato-subset.ttf').read_bytes()).decode()
parts.insert(1, '<style>@font-face{font-family:Lato;src:url(data:font/ttf;base64,'+font+') format("truetype");font-weight:400;font-style:normal;}</style>')
parts.extend(['</g>', '</svg>'])
OUT.write_text('\n'.join(parts) + '\n')
print(OUT)
