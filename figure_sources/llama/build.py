# Source: the author's serve_llama.py and llama_chat.py listings in
# _posts/2023-10-26-llama.md. Ports, request path and session storage match that code.
# Model reference: https://huggingface.co/meta-llama/Llama-2-7b-chat-hf
# The diagram is a reconstruction of the code's data flow, not a fabricated chat transcript.
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gcn'))
from svg import Figure
f=Figure('LlamaChat: the interface and the model server',455,'Author-provided code in _posts/2023-10-26-llama.md: Streamlit port 8501, FastAPI port 5001, streamed response.')
f.rect(30,85,370,270,fill='#171717',stroke='#777');f.text(55,120,'Streamlit · localhost:8501',22)
f.box(55,155,140,70,['Chat input'],size=19);f.box(225,155,150,70,['Session history'],size=18)
f.arrow(195,190,220,190);f.box(55,260,320,65,['Build instruction + history prompt'],size=18)
f.arrow(300,225,300,255)
f.rect(535,85,335,270,fill='#171717',stroke='#777');f.text(560,120,'FastAPI · localhost:5001',21)
f.box(560,155,285,70,['Tokenize → Llama-2-7B-Chat'],size=18)
f.box(560,260,285,65,['Stream generated text'],size=19);f.arrow(702,225,702,255)
f.arrow(400,190,530,190);f.text(465,164,'POST query',16,anchor='middle')
f.arrow(535,290,405,290);f.text(467,325,'Text chunks',16,anchor='middle')
f.text(450,390,'/llama-7b/live_generate/',20,anchor='middle')
f.footer('The original demonstration video below shows the running application; no response is invented here.')
f.save('llama','application-flow')
