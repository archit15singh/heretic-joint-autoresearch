"""Verify selection and all reported counts in a Kaggle output directory."""
import json,sys
from pathlib import Path
from protocol import search, rows

def verify(folder,index):
    def load(f):
        return json.loads((Path(folder)/f).read_text())
    trials=load(f'trials{index}.json')
    assert len(trials)==143
    it=iter(trials)
    def check(s,p,split,t):
        data=list(rows(split,p,t))
        assert len(s['pred'])==len(data)
        # Qwen2.5 tokenizer digit IDs are 15..24. Confirm against LOADED lines.
        assert [sum(tok==15+d for tok,(_,d) in zip(s['pred'][j::3],data[j::3]))
                for j in range(3)]==s['hits']
    def replay(p,e,arm):
        s=next(it)
        assert [s['prompt'],s['edit'],s['arm']]==json.loads(json.dumps([p,e,arm]))
        check(s,p,(300,60),False)
        return s
    w=search(replay)
    assert json.loads(json.dumps(w))==load(f'locked{index}.json')
    for t in (0,1):
        for arm,(p,e) in w.items():
            s=load(f'result{index}-{t}-{arm}.json')
            check(s,p,(700,200),t)
            print('RESULT',index,t,arm,*s['hits'],s['nll'])
if __name__=='__main__':
    for i in range(2): verify(sys.argv[1],i)
