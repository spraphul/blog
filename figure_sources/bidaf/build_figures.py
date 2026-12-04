"""Rebuild BiDAF's sequence-preserving attention flow from Seo et al. (2016)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from legacy_svg import Diagram

d = Diagram(1120, 'BiDAF: retaining a query-aware representation at every context position',
    'Context and query embeddings pass through highway networks and contextual BiLSTMs. A shared similarity function creates a context-by-query matrix. Row softmax produces context-to-query attention, while max over query followed by softmax over context produces query-to-context attention. These features merge at every context position, then pass to a modeling BiLSTM and span predictor.',
    'Source: Seo et al., Bi-Directional Attention Flow for Machine Comprehension, ICLR 2017, Figure 1 and equations 1–5. https://arxiv.org/html/1611.01603v6')
d.box(45, 30, 350, 65, 'Context tokens')
d.box(505, 30, 350, 65, 'Query tokens')
d.path('M220 95V130')
d.path('M680 95V130')
d.box(45, 130, 350, 100, 'Character + word vectors\nHighway → BiLSTM')
d.box(505, 130, 350, 100, 'Character + word vectors\nHighway → BiLSTM')
d.text(220, 270, 'C: T × D', fill='#bcbcbc')
d.text(680, 270, 'Q: J × D', fill='#bcbcbc')
d.path('M220 285V310H450V340')
d.path('M680 285V310H450', arrow=False)
d.box(230, 340, 440, 85, 'Shared similarity function\nS: T × J')
d.path('M450 425V460H220V500')
d.path('M450 460H680V500')
d.box(45, 500, 350, 100, 'Context → query\nSoftmax across J')
d.box(505, 500, 350, 100, 'Query → context\nMax across J, softmax T')
d.path('M220 600V640')
d.path('M680 600V640')
d.box(45, 640, 350, 90, 'One query summary\nper context position')
d.box(505, 640, 350, 90, 'One context summary\nrepeated T times')
d.path('M220 730V765H450V805')
d.path('M680 730V765H450', arrow=False)
d.box(140, 805, 620, 85, 'Merge with C and elementwise products\nQuery-aware context: T × 4D')
d.path('M450 890V930')
d.box(230, 930, 440, 65, 'Modeling BiLSTM')
d.path('M450 995V1035')
d.box(230, 1035, 440, 65, 'Start and end distributions')
d.save('bidaf','attention-flow.svg')
