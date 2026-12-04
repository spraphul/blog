# Lato Regular, SIL Open Font License. Subset from the bundled official source font.
# https://github.com/google/fonts/tree/main/ofl/lato
from pathlib import Path
import argparse
import sys
import xml.etree.ElementTree as ET

parser=argparse.ArgumentParser()
parser.add_argument('--fonttools-path')
args=parser.parse_args()
if args.fonttools_path:
    sys.path.insert(0,args.fonttools_path)
from fontTools import subset
from fontTools.ttLib import TTFont

folder=Path(__file__).resolve().parent
root=folder.parents[1]
characters=set(chr(n) for n in range(32,127))
characters.update(chr(n) for n in range(0x391,0x3CA))
characters.update('²³¹×÷−–—′″√∑Σ∆Δ∏∫∞≈≠≤≥∼∝∈∉∅⊙⊗⊕∇ℓℒℝℕℰ→←↑↓↔⇒⇐⇄↗↘↙↖✓ᵀᵢⱼ’“”…·Â')
used=set()
for path in (root/'img/technical').rglob('*.svg'):
    try: doc=ET.parse(path)
    except ET.ParseError: continue
    for node in doc.iter():
        if node.tag.rsplit('}',1)[-1] in ('text','tspan'):
            used.update(''.join(node.itertext()))
characters.update(used)
font=TTFont(folder/'Lato-Regular.ttf')
supported=set(font.getBestCmap())
print('Visible glyphs absent from original Lato:', ''.join(sorted(c for c in used if ord(c) not in supported)))
options=subset.Options()
options.name_IDs=['*']
options.name_legacy=True
options.name_languages=['*']
subsetter=subset.Subsetter(options=options)
subsetter.populate(unicodes={ord(c) for c in characters}&supported)
subsetter.subset(font)
font.save(folder/'Lato-subset.ttf')
(folder/'subset-characters.txt').write_text(''.join(sorted(c for c in characters if ord(c) in supported)))
print('Lato-subset.ttf:',(folder/'Lato-subset.ttf').stat().st_size,'bytes')
