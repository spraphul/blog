"""Rebuild the article's nine conceptual diagrams with native SVG geometry.

Run from any directory: python3 figure_sources/agent-gym/build.py
Uses only Python's standard library and the repository's licensed Lato font.
The original article and illustration prompts are identified by hashes in
manifest.json. The figures explain designs and a hypothetical cost example;
they do not present results from experiments.
"""
from pathlib import Path
from html import escape
import base64
import hashlib
import json
import math
import struct
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'img/technical/agent-gym'
FONT = ROOT / 'figure_sources/fonts/Lato-subset.ttf'
SOURCE_URL = 'https://www.linkedin.com/pulse/your-next-ai-advantage-already-software-praphul-singh-ziszc/'


class FontMetrics:
    """Read actual TrueType advances and vertical metrics without packages."""
    def __init__(self, path):
        self.data = path.read_bytes()
        d = self.data
        u16 = lambda p: struct.unpack_from('>H', d, p)[0]
        tables = {}
        for i in range(u16(4)):
            p = 12 + 16*i
            tag, _, offset, length = struct.unpack_from('>4sIII', d, p)
            tables[tag.decode()] = (offset, length)
        self.tables = tables
        self.units = u16(tables['head'][0]+18)
        hh = tables['hhea'][0]
        self.asc, self.desc = struct.unpack_from('>hh', d, hh+4)
        count = u16(hh+34)
        hm = tables['hmtx'][0]
        self.advances = [u16(hm+4*i) for i in range(count)]
        cm = tables['cmap'][0]
        candidates = []
        for i in range(u16(cm+2)):
            platform, encoding, relative = struct.unpack_from('>HHI', d, cm+4+8*i)
            sub = cm+relative
            fmt = u16(sub)
            if fmt in (4, 12):
                candidates.append((fmt, platform, encoding, sub))
        self.cmap = max(candidates)[3]
        self.format = u16(self.cmap)

    def glyph(self, char):
        code = ord(char)
        d, c = self.data, self.cmap
        if self.format == 12:
            n = struct.unpack_from('>I', d, c+12)[0]
            for i in range(n):
                start, end, first = struct.unpack_from('>III', d, c+16+12*i)
                if start <= code <= end:
                    return first+code-start
            return 0
        n = struct.unpack_from('>H', d, c+6)[0]//2
        ends, starts = c+14, c+16+2*n
        deltas, ranges = c+16+4*n, c+16+6*n
        for i in range(n):
            end = struct.unpack_from('>H', d, ends+2*i)[0]
            start = struct.unpack_from('>H', d, starts+2*i)[0]
            if start <= code <= end:
                delta = struct.unpack_from('>h', d, deltas+2*i)[0]
                off = struct.unpack_from('>H', d, ranges+2*i)[0]
                if not off:
                    return (code+delta) & 65535
                pos = ranges+2*i+off+2*(code-start)
                glyph = struct.unpack_from('>H', d, pos)[0]
                return ((glyph+delta) & 65535) if glyph else 0
        return 0

    def width(self, text, size):
        glyphs = [self.glyph(c) for c in text]
        assert all(g or c == '\x00' for c, g in zip(text, glyphs)), text
        return sum(self.advances[min(g, len(self.advances)-1)] for g in glyphs)*size/self.units


METRICS = FontMetrics(FONT)
FONT_DATA = base64.b64encode(FONT.read_bytes()).decode()


class Figure:
    def __init__(self, name, title, height, description):
        self.name, self.title, self.height = name, title, height
        self.description = description
        self.parts, self.labels, self.lines = [], [], []
        self.rect(0, 0, 900, height, fill='#101010', stroke='none', radius=0)
        self.text(36, 48, title, 26)

    def rect(self, x, y, w, h, fill='#191919', stroke='#777777', radius=8, dash=False):
        assert x >= 0 and y >= 0 and x+w <= 900 and y+h <= self.height
        extra = ' stroke-dasharray="6 6"' if dash else ''
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"{extra}/>')

    def text(self, x, y, text, size=22, anchor='start', width=None):
        text = str(text)
        measured = METRICS.width(text, size)
        left = x if anchor == 'start' else x-measured/2 if anchor == 'middle' else x-measured
        top = y-METRICS.asc*size/METRICS.units
        bottom = y-METRICS.desc*size/METRICS.units
        assert left >= 0 and left+measured <= 900 and top >= 0 and bottom <= self.height, (self.name, text)
        if width is not None:
            assert measured <= width, (self.name, text, measured, width)
        self.labels.append({'text': text, 'size': size, 'bbox': [left, top, left+measured, bottom]})
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="#f2f2f2">{escape(text)}</text>')

    def center(self, x, y, w, h, lines, size=22, gap=None):
        if isinstance(lines, str):
            lines = [lines]
        gap = gap or size*1.35
        # Center the actual ascender/descender interval, not a guessed baseline.
        visual_mid = (METRICS.asc+METRICS.desc)*size/(2*METRICS.units)
        first = y+h/2-(len(lines)-1)*gap/2+visual_mid
        for i, line in enumerate(lines):
            self.text(x+w/2, first+i*gap, line, size, anchor='middle', width=w-20)

    def box(self, x, y, w, h, title, subtitle=None, size=22, subsize=18, fill='#191919'):
        self.rect(x, y, w, h, fill=fill)
        title = [title] if isinstance(title, str) else title
        if subtitle:
            subtitle = [subtitle] if isinstance(subtitle, str) else subtitle
            total = len(title)*size*1.35+len(subtitle)*subsize*1.35+10
            top = y+(h-total)/2
            self.center(x, top, w, len(title)*size*1.35, title, size)
            self.center(x, top+len(title)*size*1.35+10, w, len(subtitle)*subsize*1.35, subtitle, subsize)
        else:
            self.center(x, y, w, h, title, size)

    def path(self, points, arrow=True, dash=False):
        assert len(points) >= 2
        for p in points:
            assert 0 <= p[0] <= 900 and 0 <= p[1] <= self.height
        self.lines.extend(zip(points[:-1], points[1:]))
        d = 'M '+ ' L '.join(f'{x},{y}' for x, y in points)
        extra = ' stroke-dasharray="6 6"' if dash else ''
        self.parts.append(f'<path d="{d}" fill="none" stroke="#c5c5c5" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"{extra}/>')
        if arrow:
            (x1,y1),(x2,y2) = points[-2:]
            a = math.atan2(y2-y1,x2-x1)
            tri=[(x2,y2),(x2-9*math.cos(a-.40),y2-9*math.sin(a-.40)),(x2-9*math.cos(a+.40),y2-9*math.sin(a+.40))]
            self.parts.append('<polygon points="'+' '.join(f'{x:.2f},{y:.2f}' for x,y in tri)+'" fill="#c5c5c5"/>')

    def note(self, text, y=None, size=17):
        self.text(36, y or self.height-24, text, size, width=828)

    def save(self):
        # Check separate text boxes and all horizontal/vertical connector segments.
        overlaps=[]
        for i, a in enumerate(self.labels):
            for b in self.labels[i+1:]:
                A,B=a['bbox'],b['bbox']
                if min(A[2],B[2])-max(A[0],B[0]) > .1 and min(A[3],B[3])-max(A[1],B[1]) > .1:
                    overlaps.append([a['text'],b['text']])
        intersections=[]
        for label in self.labels:
            l,t,r,b=label['bbox']
            for (x1,y1),(x2,y2) in self.lines:
                if y1==y2 and t < y1 < b and min(x1,x2)<r and max(x1,x2)>l:
                    intersections.append(label['text'])
                elif x1==x2 and l < x1 < r and min(y1,y2)<b and max(y1,y2)>t:
                    intersections.append(label['text'])
        assert not overlaps, (self.name,'text overlaps',overlaps)
        assert not intersections, (self.name,'text/connector intersections',intersections)
        metadata=json.dumps({'source': SOURCE_URL,'nature':'conceptual design; hypothetical numbers only where marked','builder':'figure_sources/agent-gym/build.py'})
        svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{self.height}" viewBox="0 0 900 {self.height}" role="img" aria-labelledby="title desc"><title id="title">{escape(self.title)}</title><desc id="desc">{escape(self.description)}</desc><metadata>{escape(metadata)}</metadata><style>@font-face{{font-family:Lato;src:url(data:font/ttf;base64,{FONT_DATA}) format("truetype");font-weight:400;}}text{{font-family:Lato,Arial,sans-serif;font-weight:400;}}</style>'+''.join(self.parts)+'</svg>'
        ET.fromstring(svg)
        target=OUT/(self.name+'.svg')
        target.write_text(svg)
        return {'file':str(target.relative_to(ROOT)),'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'width':900,'height':self.height,'text_elements':len(self.labels),'font_metric_bounds':'pass','text_overlap':'pass','text_connector_intersection':'pass','xml_parse':'pass','contract':self.description}


def architecture():
    f=Figure('architecture','From software tasks to verified learning',800,'Scenarios initialize the environment. Harness actions and environment observations produce traces. Private verification checks environment state and recorded action history. Traces and outcomes support training, held-out evaluation and a new checkpoint. Private verification is outside actor context.')
    f.note('A conceptual training loop around an existing application.',83)
    f.box(395,115,230,70,'Scenarios',['Initial task and state'])
    f.box(50,245,230,135,'Agent harness',['Model, context, tools'])
    f.box(395,245,230,135,'Environment',['Isolated software state'])
    f.box(710,245,160,135,'Verifier',['Private checks'],size=22,subsize=17)
    f.path([(510,185),(510,245)])
    f.path([(280,282),(395,282)])
    f.text(337.5,270,'Actions',17,anchor='middle')
    f.path([(395,345),(280,345)])
    f.text(337.5,333,'Observations',17,anchor='middle')
    f.path([(625,312),(710,312)])
    f.text(667.5,278,'State +',17,anchor='middle')
    f.text(667.5,300,'history',17,anchor='middle')
    f.box(395,465,230,85,'Episode traces',['Calls, events, changes'])
    f.path([(510,380),(510,465)])
    f.path([(165,380),(165,420),(450,420),(450,465)])
    f.box(710,465,160,85,'Train',['Selected data'],subsize=17)
    f.path([(625,508),(710,508)])
    f.path([(790,380),(790,465)])
    f.box(710,650,160,85,'Evaluate',['Held-out tasks'],subsize=17)
    f.path([(790,550),(790,650)])
    f.box(395,650,230,85,['Evaluated','checkpoint'])
    f.path([(710,693),(625,693)])
    f.path([(395,693),(25,693),(25,312),(50,312)])
    f.note('Private verification informs learning, not the agent\'s conversation.',775)
    return f


def capability():
    f=Figure('capability-stack','What contributes to agent performance',620,'Five complementary contributors: foundation model, post-training, environment, inference effort and harness. This is not a sequence, measured allocation or disclosed training recipe.')
    f.note('Useful behavior depends on several choices made together.',84)
    cards=[(['Foundation','model'],['Broad','knowledge']),(['Post-training'],['Learn useful','behavior']),(['Environment'],['Practice','real tasks']),(['Inference','effort'],['Explore','and check']),(['Harness'],['Use tools','effectively'])]
    for i,(t,s) in enumerate(cards):
        x=30+170*i
        f.box(x,165,160,170,t,s,size=22,subsize=18)
        f.path([(x+80,335),(x+80,385)],arrow=False)
    f.path([(110,385),(790,385)],arrow=False)
    f.path([(450,385),(450,445)])
    f.box(285,445,330,80,'Agent performance',size=25)
    f.note('Complementary contributors, not sequential stages or measured shares.',590)
    return f


def lifecycle():
    f=Figure('episode-lifecycle','An episode has an explicit lifecycle',650,'Initialize, interact, end or truncate, verify, retain evidence, then cleanup. A stopping event does not establish success. Infrastructure failures remain separate from task outcomes.')
    f.note('One attempt, with its state and outcome recorded separately.',84)
    data=[(40,150,'Initialize',['Create isolated state']),(330,150,'Interact',['Agent and tools']),(620,150,['End or truncate'],['Record the stop reason']),(620,370,'Verify',['Check the outcome']),(330,370,'Retain evidence',['Save trace and verdict']),(40,370,'Cleanup',['Close and reset'])]
    for x,y,t,s in data: f.box(x,y,240,120,t,s)
    f.path([(280,210),(330,210)])
    f.path([(570,210),(620,210)])
    f.path([(740,270),(740,370)])
    f.path([(620,430),(570,430)])
    f.path([(330,430),(280,430)])
    f.box(40,545,820,58,'Stopping an episode does not mean the task succeeded.',size=23)
    f.note('Record infrastructure failures separately from task outcomes.',632,size=16)
    return f


def scenarios():
    f=Figure('scenario-journeys','Vary the decisions, not just the wording',690,'Four variations within one task family require different decisions: missing information, a changed requirement, a tool failure and a follow-up request.')
    f.note('The same task family can exercise different behavior.',84)
    f.box(40,310,210,100,['Repair an','experiment'],size=25)
    f.path([(250,360),(295,360)],arrow=False)
    f.path([(295,167.5),(295,557.5)],arrow=False)
    rows=[(['Missing','information'],['Ask a','clarification']),(['Changed','requirement'],['Adapt the plan']),(['Tool failure'],['Inspect and','recover']),(['Follow-up','request'],['Use prior','context'])]
    for i,(t,s) in enumerate(rows):
        y=125+i*130
        f.path([(295,y+42.5),(350,y+42.5)])
        f.box(350,y,225,85,t,size=23)
        f.path([(575,y+42.5),(625,y+42.5)])
        f.box(625,y,225,85,s,size=23)
    f.note('Illustrative scenarios for a software task; no benchmark outcomes shown.',660)
    return f


def trajectory():
    f=Figure('trajectory-and-masks','Record the interaction; select the learning targets',720,'The actor sees the user request, model actions, tool results and model responses. User and tool messages are context. Only selected assistant tokens become supervised targets. Private verification remains outside actor context. Preserve calls, tool events and state changes.')
    f.note('The conversation and the private outcome serve different purposes.',84)
    f.rect(18,125,719,245,fill='#101010',stroke='#707070')
    f.text(40,157,'Actor conversation',19)
    cards=[(['User','request'],['Context']),(['Model','action'],['Selected','assistant target']),(['Tool','result'],['Context']),(['Model','response'],['Selected','assistant target'])]
    for i,(t,s) in enumerate(cards):
        x=30+i*180
        f.box(x,185,155,155,t,s,size=22,subsize=17)
        if i<3: f.path([(x+155,262),(x+180,262)])
    f.path([(747,125),(747,390)],arrow=False,dash=True)
    f.box(765,185,115,155,['Verifier'],['Private','outcome'],size=20,subsize=17)
    f.path([(725,262),(765,262)])
    f.rect(40,460,820,145)
    f.text(66,499,'Recorded evidence',24)
    for x,t in [(175,'Actual model calls'),(450,'Tool events'),(725,'State changes')]:
        f.text(x,558,t,21,anchor='middle')
    f.path([(377,370),(377,428),(450,428),(450,460)])
    f.note('SFT: only selected assistant tokens become targets.',654,size=18)
    f.note('Private targets stay outside the actor\'s context.',688,size=18)
    return f


def verification():
    f=Figure('verification','Check what happened, not only what was said',640,'Illustrative contrast: identical claims can accompany an absent report or a correct saved report. Final state and required action history determine whether requirements were met.')
    f.note('Two illustrative episodes can contain the same completion claim.',84)
    for x,title,state,verdict in [(40,'Unsupported claim',['No saved report'],'Task incomplete'),(480,'Verified completion',['Correct report exists','Required actions checked'],'Requirements satisfied')]:
        f.rect(x,135,380,370)
        f.text(x+190,178,title,24,anchor='middle')
        f.box(x+30,210,320,65,'"Report saved"',size=23)
        f.path([(x+190,275),(x+190,320)])
        f.box(x+30,320,320,75,state,size=21)
        f.path([(x+190,395),(x+190,435)])
        f.text(x+190,470,verdict,23,anchor='middle')
    f.box(40,545,820,57,'Check both final state and the required action history.',size=23)
    f.note('Illustrative verification logic, not measured performance.',625,size=16)
    return f


def training():
    f=Figure('training-paths','One environment, several ways to learn',690,'Verified experience can support supervised fine-tuning, distillation, preference learning or reinforcement learning in parallel alternatives. Each method needs suitable data conversion. Evaluate updated checkpoints on unseen tasks, quality, cost and latency.')
    f.box(300,120,300,70,'Verified experience',size=25)
    f.path([(450,190),(450,235)],arrow=False)
    f.path([(135,235),(765,235)],arrow=False)
    data=[('SFT',['Selected','demonstrations']),('Distillation',['Verified teacher','behavior']),('Preferences',['Comparable','alternatives']),('RL',['Student attempts','and rewards'])]
    for i,(t,s) in enumerate(data):
        x=40+i*210
        f.path([(x+95,235),(x+95,285)])
        f.box(x,285,190,150,t,s,size=23,subsize=18)
        f.path([(x+95,435),(x+95,485)],arrow=False)
    f.path([(135,485),(765,485)],arrow=False)
    f.path([(450,485),(450,535)])
    f.box(200,535,500,85,'Evaluate the new checkpoint',['Unseen tasks, quality, cost, latency'],size=25,subsize=20)
    f.note('Alternative methods, each with its own data requirements.',666,size=18)
    return f


def economics():
    f=Figure('business-impact','The cost of completed work',790,'Hypothetical monthly economics: 10,000 tasks, $8 per human recovery. Baseline success 85%, $0.60 automation per task: $6,000 automation + $12,000 recovery = $18,000. Candidate success 95%, $0.25 per task: $2,500 + $4,000 = $6,500. Difference $11,500, excluding fixed investment and maintenance.')
    f.note('Hypothetical example. These are not measured results.',84,size=19)
    f.box(40,120,820,60,'10,000 tasks per month; $8 per human recovery',size=23)
    for x,label,success,auto,auto_detail,human,human_detail,total in [(40,'Baseline','85%','$6,000','10,000 tasks x $0.60','$12,000','1,500 recoveries x $8','$18,000'),(470,'Candidate','95%','$2,500','10,000 tasks x $0.25','$4,000','500 recoveries x $8','$6,500')]:
        f.rect(x,215,390,385)
        f.text(x+30,259,label,26)
        f.text(x+30,306,'Autonomous success',21)
        f.text(x+360,306,success,24,anchor='end')
        f.text(x+30,362,'Automation',21)
        f.text(x+360,362,auto,25,anchor='end')
        f.text(x+30,394,auto_detail,18)
        f.text(x+30,445,'Human recovery',21)
        f.text(x+360,445,human,25,anchor='end')
        f.text(x+30,477,human_detail,18)
        f.rect(x+20,515,350,64,fill='#292929',stroke='#777777')
        f.text(x+36,556,'Monthly total',21)
        f.text(x+354,556,total,27,anchor='end')
    f.box(40,640,820,70,'$11,500 monthly variable-cost difference',size=28)
    f.note('Excludes fixed investment and ongoing maintenance.',756,size=19)
    return f


def matrix():
    f=Figure('model-harness-matrix','Separate model changes from harness changes',660,'A two-by-two design crosses original and updated checkpoints with original and updated harnesses. Conditions are baseline, harness-only change, model-only change and combined change. Keep tasks, budgets and scoring fixed. No numerical outcomes are asserted.')
    f.note('Evaluate all four conditions on the same held-out tasks.',84)
    f.box(280,140,260,70,['Original harness'],size=23)
    f.box(570,140,260,70,['Updated harness'],size=23)
    f.box(40,255,190,130,['Original','checkpoint'],size=23)
    f.box(40,425,190,130,['Updated','checkpoint'],size=23)
    f.box(280,255,260,130,'Baseline',['Both unchanged'],size=26,subsize=20)
    f.box(570,255,260,130,'Harness only',['Checkpoint unchanged'],size=26,subsize=19)
    f.box(280,425,260,130,'Model only',['Harness unchanged'],size=26,subsize=20)
    f.box(570,425,260,130,'Combined',['Both updated'],size=26,subsize=20)
    f.note('Keep tasks, budgets and scoring fixed across the four conditions.',625,size=19)
    return f


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    figures=[factory().save() for factory in (architecture,capability,lifecycle,scenarios,trajectory,verification,training,economics,matrix)]
    manifest={'source_url':SOURCE_URL,'source_title':'Your Next AI Advantage Is Already in Your Software','source_publication_date':'2026-12-01','source_bindings':json.loads((HERE/'source-bindings.json').read_text()),'font':{'path':str(FONT.relative_to(ROOT)),'sha256':hashlib.sha256(FONT.read_bytes()).hexdigest(),'weight':400,'license':'figure_sources/fonts/OFL.txt'},'builder_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'design':{'background':'#101010','labels':'#f2f2f2','connectors':'#c5c5c5','format':'native SVG; embedded regular Lato; no raster diagram content'},'figures':figures}
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'figures':len(figures),'checks':'font metrics, bounds, text overlap, connector collisions, XML all passed','outputs':[x['file'] for x in figures]},indent=2))


if __name__=='__main__':
    main()
