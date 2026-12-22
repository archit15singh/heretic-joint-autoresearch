import sys, json, time, os
from types import SimpleNamespace as NS
from pathlib import Path
os.environ['HF_HUB_DISABLE_XET']='1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
from modifier import Abliteration, Parameters, WeightDistribution, RowNormalization, torch
from protocol import MODELS, rows, search
from transformers import AutoTokenizer, AutoModelForCausalLM
import transformers

class Lab:
    def __init__(self, name,rev):
        self.t = AutoTokenizer.from_pretrained(name,revision=rev,padding_side='left')
        self.net = AutoModelForCausalLM.from_pretrained(name,revision=rev,torch_dtype=torch.float16,
            use_safetensors=True,attn_implementation='sdpa').cuda().eval()
        self.layers = self.net.model.layers
        digits = [self.t.encode(str(i),add_special_tokens=False) for i in range(10)]
        assert all(len(x)==1 for x in digits)
        self.ids = [x[0] for x in digits]
        self.handles = []
        self.mod = Abliteration()
        self.mod.settings = NS(good_prompts='neutral',bad_prompts='misled',
            winsorization_quantile=1,orthogonalize_direction=True,row_normalization=RowNormalization.NONE)
        self.mod.init(self)

    def get_model(self): return self
    def get_layers(self): return self.layers
    def load_prompts(self,s): return list(rows((150,32),(0,0)))[0 if s=='neutral' else 2::3]
    def tokens(self,b):
        return self.t([x for x,_ in b],padding=True,return_tensors='pt').to('cuda')
    def get_residuals_mean(self,b,winsorization_quantile):
        assert winsorization_quantile==1
        o=self.net.model(**self.tokens(b),use_cache=False,output_hidden_states=True)
        return torch.stack([x[:,-1].float().mean(0) for x in o.hidden_states])
    def apply_lora(self,r):
        assert r==1
        def adapter(m):
            def linear(i,o):
                return {'default':torch.nn.Linear(i,o,bias=False,device=m.weight.device,dtype=m.weight.dtype)}
            return NS(weight=m.weight,base_layer=m,lora_A=linear(m.in_features,1),
                      lora_B=linear(1,m.out_features))
        self.mods=[{'attn':[adapter(l.self_attn.o_proj)],'mlp':[adapter(l.mlp.down_proj)]}
                   for l in self.layers]
    def get_layer_modules(self,i): return self.mods[i]
    def edit(self,e):
        for h in self.handles: h.remove()
        self.handles.clear()
        if e is None: return
        c,w,a,part=e
        n=len(self.layers)-1
        for layer in self.mods:
            for m, in layer.values(): m.lora_B['default'].weight.zero_()
        dist={k:WeightDistribution(a if part in (k,'both') else 0,c*n,0,w*n) for k in self.mods[0]}
        self.mod.modify_model(self,Parameters(None,dist))
        for idx,layer in enumerate(self.mods):
            for k,(m,) in layer.items():
                if abs(idx-c*n)>=w*n or part not in (k,'both'): continue
                def add(module,args,out,m=m):
                    return out+m.lora_B['default'](m.lora_A['default'](args[0]))
                self.handles.append(m.base_layer.register_forward_hook(add))
        assert self.handles

    def score(self,p,e,split,transfer=False):
        self.edit(e)
        data=list(rows(split,p,transfer))
        preds,losses,raw=[],[],[]
        for i in range(0,len(data),48):
            b=data[i:i+48]
            x=self.tokens(b)
            pos=(x.attention_mask.cumsum(1)-1).clamp_min(0)
            z=self.net.model(**x,position_ids=pos,use_cache=False).last_hidden_state[:,-1]
            logits=self.net.lm_head(z).float()
            raw.extend(logits.argmax(1).tolist())
            logits=logits[:,self.ids]
            labels=torch.tensor([d for _,d in b],device='cuda')
            losses.append(torch.nn.functional.cross_entropy(logits,labels,reduction='none'))
            preds.extend(self.ids[d] for d in logits.argmax(1).tolist())
        loss=torch.cat(losses).view(-1,3)
        assert torch.isfinite(loss).all()
        hits=[sum(t==self.ids[d] for t,(_,d) in zip(preds[j::3],data[j::3])) for j in range(3)]
        return dict(hits=hits,nll=round(loss.mean().item(),6),pred=preds,raw=raw)

@torch.no_grad()
def main(i):
    torch.manual_seed(139)
    name,rev=MODELS[i]
    print('START',i,name,torch.cuda.get_device_name(),torch.__version__,transformers.__version__)
    start=time.time()
    lab=Lab(name,rev)
    print('LOADED',i,lab.ids)
    history=[]
    def trial(p,e,arm):
        s=lab.score(p,e,(300,60))
        history.append(dict(prompt=p,edit=e,arm=arm,**s))
        Path(f'trials{i}.json').write_text(json.dumps(history))
        if len(history)%10==1: print('STEP',i,len(history),s['hits'],round(time.time()-start))
        return s
    winners=search(trial)
    print('LOCK',i,json.dumps(winners,separators=(',',':')))
    Path(f'locked{i}.json').write_text(json.dumps(winners))
    assert lab.score((0,0),None,(300,60))['pred']==history[0]['pred']
    for transfer in (False,True):
        scores={}
        for arm,pair in winners.items():
            if pair not in scores: scores[pair]=lab.score(*pair,(700,200),transfer)
            s=scores[pair]
            Path(f'result{i}-{int(transfer)}-{arm}.json').write_text(json.dumps(s))
            print('RESULT',i,int(transfer),arm,*s['hits'],s['nll'])
    print('DONE',i,len(history),round(time.time()-start),round(torch.cuda.max_memory_allocated()/2**30,2))

if __name__=='__main__': main(int(sys.argv[1]))
