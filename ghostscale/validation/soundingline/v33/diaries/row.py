from collections import Counter
import numpy as np
import pandas as pd
from . import bind

def interval(signal,draws):
    lo,hi=np.quantile(draws,[.025,.975])
    return dict(est=signal,lo=lo,hi=hi)

F=bind.FEATURES

SHORT=[s.removeprefix('status_') for s in F]

LEGS={'criticised_less_'+v:{'src_criticised':1,'src_'+v:-1} for v in ('ignored','sidelined')}

PRIMARY,ALT=LEGS

def split(x,feeling,cut,floors):
    base=x.dropna(subset=[*bind.FULL,'a_'+feeling,'b_'+feeling])
    if cut=='other':
        base=base[bind.other(base)]
    sets=[]
    for source,target in [('a_','b_'),('b_','a_')]:
        part=base
        held=F
        if cut=='clean':
            part=base.loc[bind.clean(base,target,floors)]
            held=F[:2]
        names=['src_'+k for k in SHORT]+['held_'+k for k in SHORT[:len(held)]]
        cols=[source+k for k in F]+[target+k for k in held]
        sets.append((part,names,cols,target+feeling))
    return sets

def matrices(sets):
    people=pd.Index(pd.unique(pd.concat([z[0].id for z in sets],ignore_index=True)))
    sides=[]
    for frame,names,cols,y in sets:
        codes=people.get_indexer(frame.id)
        if (codes<0).any():raise ValueError('Cluster failed to bind')
        order=np.argsort(codes,kind='stable')
        counts=np.bincount(codes,minlength=len(people))
        groups=np.split(order,np.cumsum(counts)[:-1])
        sides.append((frame[y].to_numpy(float),frame[cols].to_numpy(float),codes,names,groups,counts))
    return sides,len(people)

def draw(side,chosen):
    y,x,ids,names,groups,counts=side
    if chosen is None:return y,x,ids,names
    indices=np.concatenate([groups[i] for i in chosen])
    return y[indices],x[indices],np.repeat(np.arange(len(chosen)),counts[chosen]),names

def linear_only(y,x,ids,names):
    if not len(y):return None
    _,g=np.unique(ids,return_inverse=True)
    v=np.column_stack([x,y])
    for j in range(v.shape[1]):
        v[:,j]-=(np.bincount(g,v[:,j])/np.bincount(g))[g]
    z=v[:,:-1]
    if np.linalg.matrix_rank(z)<z.shape[1]:return None
    return {k:dict(est=float(v)) for k,v in zip(names,np.linalg.solve(z.T@z+1e-9*np.eye(z.shape[1]),z.T@v[:,-1]))}

def fit(operator,side,chosen):
    y,x,ids,names=draw(side,chosen)
    z=operator.run(y,x,ids,x_names=names,contrasts=LEGS,linear=True)
    if z['void']:
        z['linear']=linear_only(y,x,ids,names)
    values={}
    for key,weights in LEGS.items():
        values[key]=dict(ordered=z['contrast'][key]['est'] if not z['void'] else None,
            linear=sum(z['linear'][k]['est']*w for k,w in weights.items()) if z['linear'] else None)
    return z,values

def compare(operator,sets,n,progress=None):
    sides,N=matrices(sets)
    points=[fit(operator,side,None) for side in sides]
    out=dict(forward=points[0][0],mirror=points[1][0],people_union=N,requested=n,contrasts={})
    for key in LEGS:
        out['contrasts'][key]={}
    reasons=Counter()
    draws=[]
    rng=np.random.default_rng(0)
    if N:
        for j in range(n):
            chosen=rng.integers(0,N,N)
            pair=[fit(operator,side,chosen) for side in sides]
            for label,(z,_) in zip(('forward','mirror'),pair):
                if z['void']:reasons[label+' / '+z['reason']]+=1
            draws.append([r[1] for r in pair])
            if progress and (j+1)%10==0:progress(j+1)
    out['void_draws']=dict(reasons)
    for key in LEGS:
        for form in ('ordered','linear'):
            est=[z[1][key][form] for z in points]
            valid=[(a[key][form],b[key][form]) for a,b in draws
                   if None not in (a[key][form],b[key][form]) and np.isfinite([a[key][form],b[key][form]]).all()]
            entry=dict(completed=len(valid),forward=dict(est=est[0]),mirror=dict(est=est[1]))
            for j,d in enumerate(('forward','mirror')):
                if form=='ordered' and est[j] is not None:entry[d]=points[j][0]['contrast'][key]
            if None not in est:
                entry['difference']=dict(est=est[0]-est[1])
                if n and len(valid)==n:
                    v=np.asarray(valid)
                    entry['difference']=interval(est[0]-est[1],v[:,0]-v[:,1])
                    if form=='linear':
                        for j,d in enumerate(('forward','mirror')):entry[d]=interval(est[j],v[:,j])
            if n and (None in est or len(valid)!=n):
                entry['unavailable']='Incomplete fits. '+', '.join([z[0]['reason'] for z in points if z[0]['void']]+list(reasons))
            out['contrasts'][key][form]=entry
    return out

def reading(cells):
    def leg(feeling,key,above):
        e=cells[feeling]['contrasts'][key]['ordered']
        b=e.get('difference',{})
        if 'lo' not in b or 'unavailable' in e:return None
        return bool(b['lo']>0 if above else b['hi']<0)
    a=leg('int_angry',PRIMARY,True)
    b=leg('int_excluded',PRIMARY,False)
    if None in (a,b):
        word='not estimable for '+', '.join(t for t,v in [('leg 1',a),('leg 2',b)] if v is None)
    else:word={(True,True):'double reversal',(False,False):'neither',(True,False):'leg 1 only',(False,True):'leg 2 only'}[a,b]
    secondary={f+' / '+k:leg(f,k,False) for f,k in [('int_lonely',PRIMARY),('int_excluded',ALT),('int_lonely',ALT)] if f in cells}
    return dict(primary=word,leg1=a,leg2=b,secondary=secondary,secondary_only=b is False and any(secondary.values()))

def invented(i):
    rng=np.random.default_rng(0)
    x=rng.choice([1,2,3,4,5],size=(400,12,6),p=[.6,.1,.1,.1,.1])
    if i==3:
        for j in range(1,12):
            x[:,j]=np.where(rng.random((400,6))<.5,x[:,j-1],x[:,j])
    x=x.reshape(-1,6)
    f=pd.DataFrame(x,columns=F)
    f['id']=np.repeat(np.arange(400),12)
    f['day']=f['interaction']=1
    for k in bind.PARTNERS:f[k]=1
    for k in bind.FEELINGS:f[k]=1
    bad=x[:,2]+.3*x[:,4]
    for name,k,q in [('int_angry',2,.5),('int_excluded',4,.7)]:
        prev=np.roll(bad if i==1 else x[:,k].astype(float),1)
        prev[::12]=0
        latent=.8*bad+(.5*prev if i!=3 else 0)+rng.standard_normal(len(x))
        f[name]=1+np.searchsorted(np.quantile(latent,np.linspace(q,1,5)[:-1]),latent)
    return bind.adjacent(f)[1]
