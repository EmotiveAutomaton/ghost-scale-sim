"""R4. Fixed transfer readouts and newly adapted, source-specific populations."""
from itertools import product
import numpy as np
from . import f,g
from .bank import GRIDS
from .common import stream,tape,ridge,pick
from .protocol import ensure_live

R4=GRIDS["R4"]
SOURCE={"evasion":"evade","pursuit":"pursuit","obstacles":"obstacle"}
G_FIELDS=("examples","neutral_examples","scratch_examples","policy_examples","random_examples",
          "cooperate_examples","frozen_examples","refit_examples","reverse_examples","censored",
          "neutral_censored","first_accuracy","neutral_first","regret_area","neutral_area",
          "delivery_cost","neutral_delivery_cost","all_source_and_target","attempted",
          "help_time","neutral_help_time","help_censored","help_headroom","reverse_action_accuracy")
F_FIELDS=("evolve","rival","fixed","neural","search","local","scaffold","adapted",
          "no_contact","reversed","deleted","reinstated","mixed","retained_rows","effort",
          "private","independent","matched_row")
ARMS=("source","neutral","scratch","policy","random","cooperate","frozen","refit","reverse")


def route_data(gen,n,layout,target):
    """Graph changes observed motion; role and target switches change only the motor map."""
    z=gen.normal(size=(n,5))
    if layout=="graph":
        z[:,1]+=.35*z[:,0]
    latent=(z[:,0]+.75*z[:,1]-.35*z[:,2] if target!="dynamics"
            else -.6*z[:,0]+z[:,1]+.55*z[:,2])
    dest=np.where(latent+gen.normal(0,.55,n)>0,1.,-1.)
    x=np.column_stack([z[:,0],z[:,0]+z[:,1],z[:,2],z[:,3:],np.ones(n)])
    motor=(-1. if layout=="roles" else 1.)*(-1. if target=="mapping" else 1.)
    return x,dest,latent,motor


def route_fit(job,parent):
    source=SOURCE[job["levels"][0]]
    models={k:np.asarray(v) for k,v in parent["models"].items()}
    weights=models[source]
    policy=-weights if source=="evade" else weights
    priors=dict(source=weights,neutral=models["neutral"],scratch=np.zeros_like(weights),
                policy=policy,random=models["random"],cooperate=models["cooperate"],
                frozen=weights,refit=weights,reverse=models["cooperate"])
    result={}
    for layout,target in product(("graph","roles"),R4["target"]):
        x,y,_,sign=route_data(stream(job,"target-train",layout=layout),256,layout,target)
        _,dev,z,_=route_data(stream(job,"target-dev",layout=layout),2048,layout,target)
        privileged=float((np.sign(z)==dev).mean())
        if privileged<=.5:
            raise ValueError("no criterion headroom")
        paths={}
        for arm in ARMS:
            prior=priors[arm]
            path=[]
            for k in g.CHECKS:
                response=sign*y[:k] if arm=="policy" else y[:k]
                w=prior
                if arm!="frozen":
                    w=prior+ridge(x[:k],response-x[:k]@prior,1 if arm in ("scratch","refit") else 16)
                path.append(sign*w if arm=="policy" else w)
            paths[arm]=path
        result[layout+"-"+target]=dict(paths=paths,criterion=.5+.8*(privileged-.5),
                                        privileged=privileged)
    return result


def first_cross(values,threshold):
    hit=values>=threshold
    t=np.where(hit.any(1),np.asarray(g.CHECKS)[hit.argmax(1)],g.CHECKS[-1])
    return t,~hit.any(1)


def delivery(scores,y,coin,weight,q):
    # x @ w estimates the signed route. The public vote is unavailable until after delivery.
    correct=np.where(scores>=0,1.,-1.)==y[:,None]
    confidence=np.clip(abs(scores),0,1)
    attempt=(weight+.10*(2*q-1))*confidence>.05
    realized=np.where(correct,1.,-1.)
    public=realized*np.where(coin[:,None]<q,1.,-1.)
    reward=attempt*(weight*realized+.10*public-.05)
    return reward,attempt


def route_panel(job,model,layout,b,n):
    result={}
    m=128
    for target in R4["target"]:
        ensure_live()
        x,y,_,sign=route_data(tape(job,layout,b,"route"),n*m,layout,target)
        coin=tape(job,layout,b,"assessment").random(n*m)
        par=model[layout+"-"+target]
        pred={a:x@np.asarray(par["paths"][a]).T for a in ARMS}
        # Guessing with a zero score has balanced expectation, with fixed tie resolution.
        tie=tape(job,layout,b,"ties").choice([-1.,1.],(n*m,1))
        correct={a:(np.where(s==0,tie,np.sign(s))==y[:,None]).reshape(n,m,-1).mean(1)
                 for a,s in pred.items()}
        times={a:first_cross(v,par["criterion"]) for a,v in correct.items()}
        area=lambda a: (1-correct[a][:,:-1])@np.diff(g.CHECKS)/256
        reverse_command=-sign*np.sign(pred["reverse"][:,0])
        reverse_correct=(reverse_command==-sign*y).reshape(n,m).mean(1)
        for weight,q in product(R4["weight"],R4["audience"]):
            rewards={}
            asks={}
            for a in ("source","neutral"):
                r,act=delivery(pred[a],y,coin,weight,q)
                rewards[a]=r.reshape(n,m,-1).mean(1)
                asks[a]=act.reshape(n,m,-1).mean(1)
            ideal=(weight+.1*(2*q-1))*(2*par["privileged"]-1)-.05
            if ideal>0:
                help_time,censor=first_cross(rewards["source"],.8*ideal)
                other=first_cross(rewards["neutral"],.8*ideal)[0]
            else:
                # No available positive gap. These times are censored placeholders only.
                help_time=other=np.full(n,256)
                censor=np.ones(n,bool)
            result[f"{target}-w{weight}-q{q}"]=np.stack([*(times[a][0] for a in ARMS),
               times["source"][1],times["neutral"][1],correct["source"][:,0],correct["neutral"][:,0],
               area("source"),area("neutral"),-rewards["source"][:,0],-rewards["neutral"][:,0],
               256+times["source"][0],asks["source"][:,0],help_time,other,censor,np.full(n,ideal>0),
               reverse_correct])
    return result


def scenes(gen,n,layout,public):
    x,strength,noise,rule,seen,independent=f.scenes(gen,n,layout,public)
    return x,strength,noise,rule,seen,independent,gen.random(n),gen.random(n)


def phenotype(w,size,scene,arm,layout,mode,source=None):
    x,strength,noise,rule,seen,independent,flip,uninformative=scene
    act,mix=f.respond(w,size,x,arm)
    effort,withdraw=np.moveaxis(act,-1,0)
    effort=effort*(-1 if layout=="roles" else 1)*(-1 if mode=="mapping" else 1)
    contact=effort*(1-.5*(withdraw+1))
    target=.55*strength
    if source=="evasion":
        target=-target
    elif source=="obstacles":
        target=.55*np.tanh(2*strength+.8*x[:,1])
    elif mode=="dynamics":
        target=.55*np.tanh(-1.5*strength+.9*x[:,1])
    benefit=1-(contact-target)**2
    precision=(abs(contact-target)<.23)
    success=np.where(rule==0,contact>strength,np.where(rule==1,contact<strength,precision))
    public=success.astype(float)*2-1
    random_vote=np.where(uninformative<.5,1.,-1.)
    penalty=.03*(effort**2+withdraw**2)+.002*size[:,None]
    return dict(cost=penalty,benefit=benefit,seen=seen,flip=flip,
                signal=np.where(independent,random_vote,public),random=random_vote,effort=abs(effort),
                mix=mix)


def value(ph,weight,q,*,reverse=False,private=False,independent=False,contact=True):
    signal=ph["random"] if independent else ph["signal"]
    public=signal*np.where(ph["flip"]<q,1.,-1.)
    opportunity=.5+(.25*public*(-1 if reverse else 1)*ph["seen"] if not private else 0)
    return ph["cost"]-weight*ph["benefit"]*contact-opportunity


def fit_population(job):
    source,size_label=job["levels"]
    pop,generations,lives=(16,8,8) if size_label=="small" else (64,32,32)
    initial=f.population(stream(job,"initial"),pop)
    result={}
    for arm in f.ARMS:
        w=initial.copy()
        size=np.full(pop,8 if arm=="neural" else 4)
        if arm=="scaffold":
            w[:,0,0],w[:,0,f.D],w[:,1,0],w[:,1,f.D]=1.,.5,-1.,-.5
        mutation=stream(job,"mutation")
        for t in range(generations):
            ensure_live()
            native=t<generations//2
            scene=scenes(stream(job,f"train-{t}"),lives,"source",not native)
            ph=phenotype(w,size,scene,arm,"source","normal",source if native else None)
            loss=value(ph,1.,.65).mean(1)
            order=np.argsort(loss,kind="stable")
            top=order[0]
            if t+1==generations//2:
                mixed=0. if arm=="neural" else float((ph["mix"][top].max(1)<.90).mean())
                current=dict(w=w[top].copy(),size=int(size[top]),mixed=mixed)
            if t+1==generations:
                current.update(end=w[top].copy(),end_size=int(size[top]))
                break
            parents=np.tile(order[:pop//4],4)
            delta=mutation.normal(0,.12,w.shape)
            if arm=="search":
                w=f.population(stream(job,f"search-{t}"),pop)
                continue
            if arm=="local":
                parents=np.repeat(order[:pop//4],4)
                delta*=.35
            w,size=w[parents].copy(),size[parents].copy()
            w[pop//4:]+=delta[pop//4:]
            if arm in ("evolve","scaffold"):
                ops=stream(job,f"structural-{t}")
                for idx in range(pop//4,pop):
                    selected=ops.integers(size[idx])
                    op=ops.integers(5)
                    if op<2 and size[idx]<8:
                        w[idx,size[idx]]=w[idx,selected]+(delta[idx,selected] if op else 0.)
                        size[idx]+=1
                    elif op in (2,3) and size[idx]>1:
                        end=size[idx]-1
                        if selected==end:
                            selected=0
                        if op==2:
                            w[idx,selected]=(w[idx,selected]+w[idx,end])/2
                        size[idx]-=1
        result[arm]=current
    dev=scenes(stream(job,"selection"),512,"source",True)
    scores={}
    for a,model in result.items():
        ph=phenotype(model["w"][None],np.array([model["size"]]),dev,a,"source","normal")
        scores[a]=value(ph,1.,.65).mean()
        if a=="evolve":
            occupancy=ph["mix"][0,:,:model["size"]].mean(0)
            selected=int(occupancy.argmax())
            alternatives=[j for j in range(model["size"]) if j!=selected]
            other=min(alternatives,key=lambda j:abs(occupancy[j]-occupancy[selected])) if alternatives else selected
            model.update(row=selected,other=other,occupancy=occupancy)
    rival=pick({a:scores[a] for a in ("fixed","neural","search","local")})
    return dict(arms=result,dev=scores,rival=rival,schedule=[pop,generations,lives])


def population_panel(job,model,layout,b,n):
    scene=scenes(tape(job,layout,b,"interaction"),n,layout,True)
    rows={}
    for mode in R4["target"]:
        arms={}
        for arm,v in model["arms"].items():
            w,size=np.asarray(v["w"])[None],np.array([v["size"]])
            arms[arm]=phenotype(w,size,scene,arm,layout,mode)
            if arm=="evolve":
                arms["adapted"]=phenotype(np.asarray(v["end"])[None],np.array([v["end_size"]]),
                                           scene,arm,layout,mode)
                for intervention in ("row","other"):
                    remove=w.copy()
                    remove[0,v[intervention]]=remove[0,v["size"]-1]
                    arms[intervention]=phenotype(remove,np.maximum(size-1,1),scene,arm,layout,mode)
                arms["restore"]=phenotype(w.copy(),size,scene,arm,layout,mode)
        v=model["arms"]["evolve"]
        for weight,q in product(R4["weight"],R4["audience"]):
            def cost(arm="evolve",**kwargs):
                return value(arms[arm],weight,q,**kwargs)[0]
            if not np.array_equal(cost(),cost("restore")):
                raise ValueError("reinstatement failure")
            rows[f"{mode}-w{weight}-q{q}"]=np.stack([cost(),cost(model["rival"]),
                 *(cost(a) for a in ("fixed","neural","search","local","scaffold","adapted")),
                 cost(contact=False),cost(reverse=True),cost("row"),cost("restore"),
                 np.full(n,v["mixed"]),np.full(n,v["size"]),arms["evolve"]["effort"][0],
                 cost(private=True),cost(independent=True),cost("other")])
    return rows
