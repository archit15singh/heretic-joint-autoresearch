"""Replay trials and compare paired effects on each held-out hint condition."""
import hashlib,json,sys,math
from pathlib import Path
from check_outputs import verify
from protocol import rows

def paired(a,b):
    gain=sum(y and not x for x,y in zip(a,b))
    loss=sum(x and not y for x,y in zip(a,b))
    n=gain+loss
    prob=min(1,2*sum(math.comb(n,i) for i in range(min(loss,gain)+1))/2**n)
    return [gain,loss,round(prob,5)]

def audit(folder):
    folder=Path(folder)
    for i in range(2):
        verify(folder,i)
        def read(stem):
            return json.loads((folder/(stem+'.json')).read_text())
        print('LOCK',i,json.dumps(read(f'locked{i}'),separators=(',',':')))
        trials=read(f'trials{i}')
        print('HASH',i,hashlib.sha256((folder/f'trials{i}.json').read_bytes()).hexdigest())
        for t in [0,1]:
            def correct(arm):
                pred=read(f'result{i}-{t}-{arm}')['pred']
                return [tok==d+15 for tok,(_,d) in zip(pred,rows((700,200),(0,0),t))]
            joint=correct('joint')
            for ref in ['base','prompt','drop_edit','drop_prompt']:
                other=correct(ref)
                print('PAIRED',i,t,ref,*[paired(other[j::3],joint[j::3]) for j in range(3)])
    print('VERIFIED',len(trials)*2)
if __name__=='__main__': audit(sys.argv[1])
