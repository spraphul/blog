"""Editable monochrome diagrams for the RL, LwF and language-model articles.

Standard-library only. Each article's generate.py records primary sources and
calls this module. Coordinates and analytic curves are explicit and reproducible.
"""
from pathlib import Path
from html import escape
import base64
import json
import math

ROOT = Path(__file__).resolve().parent.parent


class SVG:
    def __init__(self, height, title, description):
        self.height, self.n = height, 0
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{height}" viewBox="0 0 900 {height}" role="img" aria-labelledby="title desc">',
                      f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
                      '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 1 L 9 5 L 0 9" fill="none" stroke="#aaa" stroke-width="1.3"/></marker></defs>',
                      '<style>text{font-family:Lato,Arial,sans-serif;font-weight:400} .edge{fill:none;stroke:#aaa;stroke-width:1.6;marker-end:url(#arrow)}</style>',
                      f'<rect width="900" height="{height}" fill="#101010"/>']

    def text(self, x, y, lines, size=19, color='#eee', anchor='middle'):
        if isinstance(lines, str): lines = lines.split('\n')
        self.n += 1
        body = ''.join(f'<tspan x="{x}" dy="{0 if i == 0 else size * 1.4}">{escape(line)}</tspan>' for i, line in enumerate(lines))
        self.parts.append(f'<text id="label-{self.n}" data-role="label" data-editable="true" x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{body}</text>')

    def box(self, x, y, w, h, lines, sub=None):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="#191919" stroke="#777"/>')
        ls = lines.split('\n')
        self.text(x+w/2, y+h/2-((len(ls)-1)*27)/2+(0 if sub else 6), ls)
        if sub: self.text(x+w/2, y+h-15, sub, 15, '#aaa')

    def edge(self, points, dashed=False):
        d = 'M ' + ' L '.join(f'{x} {y}' for x,y in points)
        self.parts.append(f'<path d="{d}" class="edge"'+(' stroke-dasharray="6 5"' if dashed else '')+'/>')

    def line(self,x1,y1,x2,y2,stroke='#666',dash=False):
        self.parts.append(f'<path d="M{x1} {y1} L{x2} {y2}" fill="none" stroke="{stroke}" stroke-width="1"'+(' stroke-dasharray="5 5"' if dash else '')+'/>')

    def save(self,slug,name):
        font = ROOT/'figure_sources/fonts/Lato-subset.ttf'
        if font.exists():
            data=base64.b64encode(font.read_bytes()).decode()
            self.parts.insert(3, f'<style>@font-face{{font-family:Lato;src:url(data:font/ttf;base64,{data}) format("truetype");font-weight:400}}</style>')
        out=ROOT/'img/technical'/slug
        out.mkdir(parents=True,exist_ok=True)
        (out/f'{name}.svg').write_text('\n'.join(self.parts+['</svg>']))


def feedback(slug):
    s=SVG(310,'An agent learns through interaction','The policy chooses an action. The environment returns the next state and reward, which update the agent.')
    s.box(95,95,230,115,'Agent','policy and value estimates')
    s.box(575,95,230,115,'Environment','state transition and reward')
    s.edge([(325,125),(575,125)]); s.text(450,105,'action a(t)',18)
    s.edge([(575,185),(480,185),(480,255),(210,255),(210,210)])
    s.text(535,290,'next state s(t+1) and reward r(t+1)',18)
    s.save(slug,'interaction')


def mountain(slug):
    s=SVG(350,'MountainCar state and controls','Analytic terrain h(x) = 0.45 sin(3x) + 0.55. An illustrative car starts in the valley; the goal is at x = 0.5. This is not a training trajectory.')
    def xy(x): return (70+(x+1.2)/1.8*760,260-(.45*math.sin(3*x)+.55)*180)
    pts=[xy(-1.2+i*1.8/240) for i in range(241)]
    s.parts.append('<polyline points="'+' '.join(f'{x:.2f},{y:.2f}' for x,y in pts)+'" fill="none" stroke="#ccc" stroke-width="2"/>')
    x,y=xy(-.5); s.parts.append(f'<rect x="{x-19}" y="{y-24}" width="38" height="18" rx="3" fill="#ddd"/><circle cx="{x-12}" cy="{y-4}" r="5" fill="#aaa"/><circle cx="{x+12}" cy="{y-4}" r="5" fill="#aaa"/>')
    gx,gy=xy(.5); s.line(gx,gy,gx,gy-55,'#eee'); s.parts.append(f'<path d="M{gx} {gy-55} l28 10 l-28 10z" fill="#bbb"/>')
    s.text(600,42,'Goal: position ≥ 0.5',19)
    s.text(265,115,'state = (position, velocity)',18)
    s.text(450,310,'0: push left     ·     1: coast     ·     2: push right',19)
    s.save(slug,'mountain-car')


def grid(slug):
    s=SVG(400,'A custom grid environment','Illustrative five-by-five state with a thief, police and gold. Eight neighbouring moves and relative positions define the action and observation spaces; this diagram is not an experimental trace.')
    for i in range(6):
        s.line(65+i*52,50,65+i*52,310,'#505050');s.line(65,50+i*52,325,50+i*52,'#505050')
    for x,y,t in [(2,3,'T'),(0,1,'P'),(4,0,'G')]:
        s.parts.append(f'<circle cx="{91+x*52}" cy="{76+y*52}" r="18" fill="#303030" stroke="#ccc"/>');s.text(91+x*52,82+y*52,t,18)
    s.text(195,350,'One illustrative state',16,'#aaa')
    s.text(390,72,'Observation',20,anchor='start')
    s.text(390,105,['Thief − police coordinates','Thief − gold coordinates'],18,'#bbb',anchor='start')
    s.text(390,190,'Eight neighbouring actions',20,anchor='start')
    s.text(390,228,['Step: −1','Police collision: −100','Reach gold: +50'],18,'#bbb',anchor='start')
    s.text(450,386,'T = thief     P = police     G = gold',17,'#aaa')
    s.save(slug,'grid-state')


def dqn(slug):
    s=SVG(485,'Deep Q-learning with replay and a target network','Transitions enter replay. The online network predicts current action values. A delayed target network supplies the bootstrapped value for the next state.')
    s.box(35,50,210,90,'Environment','collect (s, a, r, s′, done)')
    s.box(345,50,210,90,'Replay buffer','sample transitions')
    s.edge([(245,95),(345,95)])
    s.box(100,220,260,105,'Online network Qθ','predict Qθ(s, a)')
    s.box(540,220,260,105,'Target network Qθ−','evaluate next-state values')
    s.edge([(420,140),(420,180),(230,180),(230,220)])
    s.edge([(480,140),(480,180),(670,180),(670,220)])
    s.edge([(360,265),(540,265)],True);s.text(450,243,'periodic copy',16)
    s.edge([(230,325),(230,385),(345,385)])
    s.edge([(670,325),(670,385),(555,385)])
    s.box(345,350,210,75,'TD error','prediction versus target')
    s.text(450,465,'Update online weights; keep target weights fixed between copies.',17,'#bbb')
    s.save(slug,'replay-target')


def actor_critic(slug):
    s=SVG(355,'Actor and critic share a representation','The actor outputs action probabilities; the critic estimates state value. A return-based advantage trains the actor and a regression loss trains the critic.')
    s.box(35,135,160,80,'State s(t)');s.box(270,135,230,80,'Shared features')
    s.box(610,55,245,90,'Actor πθ(a | s)','action distribution')
    s.box(610,225,245,90,'Critic Vφ(s)','scalar state value')
    s.edge([(195,175),(270,175)]);s.edge([(500,175),(550,175),(550,100),(610,100)]);s.edge([(550,175),(550,270),(610,270)])
    s.text(140,55,'Learn which action to take',17,'#aaa',anchor='start')
    s.text(140,315,'Learn how much return to expect',17,'#aaa',anchor='start')
    s.save(slug,'actor-critic')


def workers(slug):
    s=SVG(380,'Asynchronous advantage actor–critic','Independent environment workers collect short trajectories, calculate gradients and update shared parameters without a synchronous barrier. Each worker refreshes its local copy.')
    s.box(325,35,250,85,'Shared parameters','policy and value function')
    for i,x in enumerate([35,335,635]):
        s.box(x,235,230,100,f'Worker {i+1}','local model + environment')
        s.edge([(x+80,235),(x+80,175),(365+i*80,175),(365+i*80,120)])
        s.edge([(405+i*30,120),(405+i*30,145),(x+160,145),(x+160,235)],True)
    s.text(450,365,'Solid: local gradients     ·     Dashed: refreshed parameters',17,'#bbb')
    s.save(slug,'asynchronous-workers')


def clipping(slug):
    s=SVG(435,'The PPO clipped surrogate for positive and negative advantage','Exact analytic curves min(r A, clip(r, 0.8, 1.2) A), with A = 1 and A = −1. These are objective values, not measured training results.')
    for panel,A in enumerate([1,-1]):
        x0=65+panel*450;y0=330;w=325;h=245
        ymin,ymax=(0,2) if A>0 else (-2,0)
        def xy(r,v):return x0+w*r/2,y0-h*(v-ymin)/(ymax-ymin)
        s.text(x0+w/2,40,'Positive advantage A = 1' if A>0 else 'Negative advantage A = −1',19)
        s.line(x0,y0-h,x0,y0,'#888');s.line(x0,y0,x0+w,y0,'#888')
        for r in [0,.8,1.2,2]:
            x,_=xy(r,0);s.line(x,y0,x,y0+5,'#888');s.text(x,y0+26,str(r),15,'#aaa')
        for v in ([0,1,2] if A>0 else [-2,-1,0]):
            _,y=xy(0,v);s.text(x0-13,y+5,str(v),15,'#aaa','end')
        s.line(*xy(.8,ymin),*xy(.8,ymax),'#444',True);s.line(*xy(1.2,ymin),*xy(1.2,ymax),'#444',True)
        a,b=xy(0,0),xy(2,2*A)
        s.parts.append(f'<path d="M{a[0]} {a[1]} L{b[0]} {b[1]}" stroke="#777" stroke-width="2" stroke-dasharray="6 5" fill="none"/>')
        pts=[xy(r/100,min(r/100*A,min(1.2,max(.8,r/100))*A)) for r in range(201)]
        s.parts.append('<polyline points="'+' '.join(f'{x:.2f},{y:.2f}' for x,y in pts)+'" fill="none" stroke="#eee" stroke-width="3"/>')
        s.text(x0+w/2,385,'Probability ratio r',18,'#bbb')
    s.text(450,423,'Solid: clipped surrogate     ·     Dashed: unclipped rA     ·     ε = 0.2',17,'#aaa')
    s.save(slug,'clipped-surrogate')


def transfer(slug):
    s=SVG(390,'Feature extraction, fine-tuning and learning without forgetting','The methods differ in which parameters change and which supervision is retained. LwF trains shared features with both new labels and old model outputs on new images.')
    rows=[('Feature extraction','Frozen features','Train new head','New-task labels'),('Fine-tuning','Train shared features','Train new head','New-task labels'),('LwF','Train shared features','Old + new heads','Old outputs + new labels')]
    for i,(label,backbone,heads,target) in enumerate(rows):
        y=35+i*115
        s.text(35,y+20,label,19,anchor='start')
        s.box(240,y,245,75,backbone);s.box(555,y,295,75,heads)
        s.edge([(485,y+37),(555,y+37)]);s.text(705,y+100,target,16,'#aaa')
    s.save(slug,'transfer-strategies')


def lwf(slug):
    s=SVG(460,'Learning without Forgetting uses new images for two objectives','A frozen old model supplies old-task soft targets. The trainable network predicts old and new tasks from shared features, optimizing distillation and new-task classification together.')
    s.box(35,185,180,90,'New images','old images unavailable')
    s.box(315,45,240,85,'Frozen old model','record soft targets')
    s.box(315,280,240,85,'Trainable features','initialized from old model')
    s.box(650,210,210,80,'Old-task head');s.box(650,330,210,80,'New-task head')
    s.edge([(215,210),(265,210),(265,87),(315,87)])
    s.edge([(215,250),(265,250),(265,322),(315,322)])
    s.edge([(555,315),(600,315),(600,250),(650,250)])
    s.edge([(555,335),(600,335),(600,370),(650,370)])
    s.edge([(555,87),(755,87),(755,210)],True)
    s.text(730,160,'Distillation',17,'#bbb',anchor='end');s.text(755,433,'New-task labels',17,'#bbb')
    s.text(200,430,'Jointly update features and both heads.',16,'#aaa')
    s.save(slug,'distillation')


def lm_overview(slug):
    s=SVG(295,'From text to next-token predictions','Tokenization maps text to IDs. A causal transformer computes contextual representations and a vocabulary head outputs probabilities. Generation appends a selected token and repeats.')
    for x,w,title,sub in [(35,175,'Text → tokens','input IDs'),(295,270,'Causal transformer','attention + feed-forward layers'),(650,215,'Vocabulary head','next-token probabilities')]:s.box(x,70,w,100,title,sub)
    s.edge([(210,120),(295,120)]);s.edge([(565,120),(650,120)])
    s.edge([(760,170),(760,235),(120,235),(120,170)])
    s.text(450,270,'Append a token, then repeat with the extended context.',18,'#bbb')
    s.save(slug,'language-model')


def objectives(slug):
    s=SVG(350,'Masked and causal language-model objectives','Masked prediction can use context on both sides of a hidden token. Causal prediction uses only earlier tokens. Objective and model size are separate design choices.')
    s.text(235,45,'Masked prediction',20);s.text(675,45,'Causal prediction',20)
    for x,t in [(65,'the'),(185,'[MASK]'),(305,'sleeps'),(510,'the'),(630,'cat'),(750,'→')]:s.box(x,95,105,65,t)
    s.box(155,230,165,65,'predict “cat”');s.box(600,230,190,65,'predict “sleeps”')
    s.edge([(117,160),(117,195),(205,195),(205,230)])
    s.edge([(357,160),(357,195),(270,195),(270,230)])
    s.edge([(562,160),(562,195),(650,195),(650,230)])
    s.edge([(682,160),(715,195),(715,230)])
    s.text(450,335,'Context available to each prediction is the key distinction.',17,'#aaa')
    s.save(slug,'language-objectives')


def rlhf(slug):
    s=SVG(350,'The InstructGPT training sequence','Human demonstrations train a supervised policy. Human preferences train a reward model. Policy optimization then uses that reward model with a reference-policy penalty.')
    for x,title,sub in [(35,'Supervised tuning','prompts + demonstrations'),(335,'Reward modeling','ranked response pairs'),(635,'Policy optimization','sample, score, update')]:s.box(x,75,230,100,title,sub)
    s.edge([(265,125),(335,125)]);s.edge([(565,125),(635,125)])
    s.box(185,245,230,70,'SFT reference','frozen during PPO')
    s.edge([(150,175),(150,280),(185,280)])
    s.edge([(415,280),(750,280),(750,175)])
    s.text(565,262,'KL penalty',16,'#bbb')
    s.save(slug,'rlhf-stages')


def reward(slug):
    s=SVG(365,'Learning a reward from paired preferences','The same scalar-scoring model evaluates the preferred and rejected response with their shared prompt. A pairwise logistic loss trains the score difference.')
    s.box(35,65,240,80,'Prompt + preferred y₊');s.box(35,220,240,80,'Prompt + rejected y₋')
    s.box(365,135,220,95,'Reward model rφ','shared scalar scorer')
    s.box(675,65,190,80,'Score rφ(x, y₊)');s.box(675,220,190,80,'Score rφ(x, y₋)')
    s.edge([(275,105),(315,105),(315,165),(365,165)])
    s.edge([(275,260),(315,260),(315,200),(365,200)])
    s.edge([(585,165),(625,165),(625,105),(675,105)])
    s.edge([(585,200),(625,200),(625,260),(675,260)])
    s.text(450,345,'Training favors a higher score for the preferred response.',18,'#bbb')
    s.save(slug,'reward-model')


def policy_loop(slug):
    s=SVG(385,'PPO for a language model','A rollout policy samples tokens. A reward model and frozen reference determine rewards; a value model estimates advantages. PPO uses stored rollout probabilities, not reference probabilities, in its importance ratio.')
    s.box(35,50,220,85,'Rollout policy πold','sample responses')
    s.box(335,50,220,85,'Reward + KL penalty','reward model + reference')
    s.box(635,50,230,85,'Returns / advantages','value baseline')
    s.edge([(255,92),(335,92)]);s.edge([(555,92),(635,92)])
    s.box(335,245,220,90,'PPO update πθ','minibatches of rollouts')
    s.edge([(750,135),(750,290),(555,290)])
    s.edge([(335,290),(145,290),(145,135)])
    s.text(450,365,'The frozen reference and the rollout policy have different roles.',18,'#bbb')
    s.save(slug,'policy-loop')


def alpaca(slug):
    s=SVG(315,'The original Stanford Alpaca recipe','The published recipe generates 52,000 instruction-following examples with text-davinci-003 and fine-tunes LLaMA 7B on those examples. This is supervised instruction tuning, not PPO.')
    s.box(35,50,245,100,'text-davinci-003','instruction generation')
    s.box(345,50,230,100,'52,000 examples','instruction / response pairs')
    s.box(645,50,220,100,'Supervised tuning','LLaMA 7B → Alpaca')
    s.edge([(280,100),(345,100)]);s.edge([(575,100),(645,100)])
    s.text(450,225,'Instruction tuning learns from target responses.',21)
    s.text(450,263,'A separate preference model and reinforcement-learning loop are not required.',17,'#aaa')
    s.save(slug,'alpaca-recipe')


def dolly(slug):
    s=SVG(305,'Dolly 1 and Dolly 2 use different base models and datasets','Dolly 1 adapts GPT-J 6B with Alpaca data. Dolly 2 adapts Pythia 12B using the human-written databricks-dolly-15k dataset. These are historical April 2023 recipes, not a performance comparison.')
    for y,label,model,data in [(50,'Dolly 1','GPT-J 6B','Alpaca instruction data'),(180,'Dolly 2','Pythia 12B','databricks-dolly-15k')]:
        s.text(45,y+46,label,20,anchor='start');s.box(210,y,230,85,model);s.box(535,y,320,85,data);s.edge([(440,y+43),(535,y+43)])
    s.save(slug,'dolly-recipes')


def dpo(slug):
    s=SVG(400,'Explicit reward modeling versus direct preference optimization','PPO-style RLHF fits a reward model and optimizes sampled rollouts. DPO trains directly on chosen and rejected response log probabilities relative to a frozen reference.')
    s.text(35,44,'PPO-style RLHF',20,anchor='start')
    for x,title in [(35,'Preference pairs'),(335,'Fit reward model'),(635,'Sample + PPO update')]:s.box(x,75,230,80,title)
    s.edge([(265,115),(335,115)]);s.edge([(565,115),(635,115)])
    s.text(35,232,'Direct preference optimization',20,anchor='start')
    for x,title in [(35,'Preference pairs'),(335,'Policy / reference'),(635,'Pairwise DPO loss')]:s.box(x,260,230,80,title)
    s.edge([(265,300),(335,300)]);s.edge([(565,300),(635,300)])
    s.text(450,380,'DPO uses a reference-relative implicit reward; it fits no separate reward model.',16,'#aaa')
    s.save(slug,'preference-methods')


GENERATORS={'RL-1':[feedback,mountain], 'RL-2':[grid], 'RL3':[dqn],
            'RL4':[actor_critic,workers], 'RL5':[clipping], 'IL1':[transfer,lwf],
            'clm':[lm_overview,objectives,rlhf,reward,policy_loop,alpaca,dolly],
            'plt':[rlhf,reward,dpo]}


def generate(slug):
    for f in GENERATORS[slug]: f(slug)


if __name__ == '__main__':
    for slug in GENERATORS: generate(slug)
