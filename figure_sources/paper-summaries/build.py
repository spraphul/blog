# Fang et al. (2024), LLaMA-Omni, Sections 2.1-2.6, Figure 2, Algorithm 1.
# https://arxiv.org/abs/2409.06666
# https://github.com/ictnlp/LLaMA-Omni
# The layout summarizes the source model; no audio, text answer or latency measurement is fabricated.
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gcn'))
from svg import Figure
f=Figure('LLaMA-Omni generates text and streaming speech',560,'Fang et al. 2024 Sections 2.1-2.6 and Algorithm 1. LLM text states condition upsampled CTC speech decoder states; unit vocoder emits chunks.')
f.box(30,105,120,90,['Speech','instruction'],size=18);f.arrow(150,150,185,150)
f.box(200,105,185,90,['Whisper-large-v3','Speech encoder'],size=18);f.arrow(385,150,420,150)
f.box(435,105,185,90,['Speech adaptor','Downsample + MLP'],size=17);f.arrow(620,150,655,150)
f.box(670,105,200,90,['Llama-3.1','8B-Instruct'],size=19)
f.arrow(770,195,770,240);f.box(670,255,200,75,['Text tokens'],size=20)
f.line(770,225,510,225);f.arrow(510,225,510,265)
f.box(410,280,200,75,['LLM hidden states'],size=19)
f.arrow(410,317,365,317);f.box(170,280,180,75,['Upsample'],size=20)
f.arrow(260,355,260,395);f.box(170,410,180,80,['Causal speech','decoder + CTC'],size=19)
f.arrow(350,450,395,450);f.box(410,410,200,80,['Collapse blanks','and repeated units'],size=18)
f.arrow(610,450,655,450);f.box(670,410,200,80,['Unit vocoder','Speech chunks'],size=19)
f.footer('Text generation continues while accumulated speech units are emitted in chunks.')
f.save('paper-summaries','llama-omni')
