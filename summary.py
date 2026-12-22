from pathlib import Path
import json,hashlib
from protocol import rows

def summary():
    lines=[]
    for i in range(2):
        for t in [0,1]:
            for arm in ['base','prompt','edit','joint','selected','drop_edit','drop_prompt']:
                s=json.loads(Path(f'result{i}-{t}-{arm}.json').read_text())
                raw=s.get('raw',s['pred'])
                data=list(rows((700,200),(0,0),t))
                hits=[sum(tok==15+d for tok,(_,d) in zip(raw[j::3],data[j::3])) for j in range(3)]
                lines.append(' '.join(map(str,[i,t,arm,*s['hits'],s['nll'],*hits])))
    return '\n'.join(lines)
if __name__=='__main__':
    out=summary()
    Path('summary.txt').write_text(out)
    print(out)
    print(hashlib.sha256(out.encode()).hexdigest())
