"""This is a demonstration in a made world, not evidence about people."""
import numpy as np
from scipy.special import log_ndtr,ndtr,logsumexp
from scipy.optimize import minimize
from .design import require
from .stats import means,summary,sign

PEOPLE=1400
TRAITS=("openness","extraversion","agreeableness","conscientiousness","neuroticism")
# Rows are skill, affiliation and rank. Last coordinate is a stress cost.
ROOM=np.array([[1.,-.3,-.5,.3,-.6],[.1,.2,1.,.6,-.1],[.25,1.,-.35,.05,-.85]])
ORDER=np.array([3,1,2,0,4])
LOGN=.5*np.log(2*np.pi)
NODES,WEIGHTS=np.polynomial.legendre.leggauss(8)


def exact():
    # Four low and four high people. Only the high group's five positive cues clear zero.
    person=np.repeat([-1.,1.],4)
    cue=np.tile([-1.,1.],5)
    y=-1+person[:,None]+cue
    read=np.maximum(y,0)
    slopes=lambda a:a@cue/10
    require((read==0).sum()==60 and np.array_equal(slopes(y),np.ones(8)) and
            np.array_equal(slopes(read),np.repeat([0.,.5],4)),"P0 floor")
    # Two or three positive readings per person. Distinct cue levels among positives.
    x=np.broadcast_to(np.arange(10.),(8,10))
    base=x-np.where(person[:,None]<0,7.5,6.5)
    gain=np.arange(1.,6.)/32
    f=person[:,None]*(x-8)
    location=base[:,:,None]+f[:,:,None]*gain
    obs=np.maximum(location,0)
    keep=obs[:,:,0]>0
    require((obs==0).sum()==300,"P0 clipping")
    traits=np.broadcast_to(person[:,None],x.shape)
    jac=np.stack((traits,f),axis=-1)
    # Exact choice probabilities are the deterministic multinomial observations.
    logits=person[:,None]*(ROOM@gain)
    probs=np.exp(logits-logsumexp(logits,axis=1,keepdims=True))
    transition=np.kron(jac[keep],np.eye(5))
    choice=np.concatenate([np.hstack((t*ROOM[:,ORDER],t*ROOM)) for t in person])
    center=lambda v:v-v.mean(axis=1,keepdims=True)
    choice=center(choice.reshape(8,3,10)).reshape(-1,10)
    design=np.vstack((transition,choice))
    response=np.r_[(obs[keep]-base[keep,None]).ravel(),center(np.log(probs)).ravel()]
    beta=np.linalg.lstsq(design,response,rcond=None)[0]
    fitted=base[:,:,None]+jac@beta.reshape(2,5)
    require(np.linalg.matrix_rank(design)==10 and np.allclose(beta,np.r_[np.zeros(5),gain],atol=1e-12)
            and np.all(fitted[~keep]<=0) and np.allclose(np.maximum(fitted,0),obs),"P0 joint")
    return dict(people=8,steps=10,zero=60,latent_slope=1.,observed=[0.,.5],
                clipped_correlation=np.corrcoef(person,slopes(read))[0,1],
                static=beta[:5],arrows=beta[5:],rank=10)


def transition(prev,room,shock,pleasant):
    status,belong=prev[:,1],prev[:,2]
    social=ROOM[room,1]+ROOM[room,2]
    setback=(pleasant<0).astype(float)
    return np.stack((np.abs(shock),social,belong-.2,
                     (prev[:,0]-.2)*setback,-shock),axis=1)


def arrows(z):
    o,e,a,c,n=z.T
    return np.column_stack((o,(e-a)/np.sqrt(2),e/np.sqrt(2),c+a/np.sqrt(2),n))


def generate(cell,rng,n=PEOPLE):
    steps=cell["steps"]
    world=cell["world"]
    corr=np.eye(5)
    if cell["correlated"]:
        for j,k in ((0,1),(2,3),(2,4),(3,4)):
            corr[j,k]=corr[k,j]=.25
    z=rng.normal(size=(n,5))@np.linalg.cholesky(corr).T
    r=cell["r"]
    measured=np.sqrt(r)*z+np.sqrt(1-r)*rng.normal(size=z.shape)
    conditional=np.linalg.solve(r*corr+(1-r)*np.eye(5),np.sqrt(r)*corr)
    trait=measured@conditional
    expert=rng.normal(size=n)
    if world!="none":
        expert=.6*z[:,0]+.8*expert
        # Conditional Gaussian mean given the noisy inventory and available expertise.
        posterior=corr-np.sqrt(r)*corr@conditional
        loading=.6*posterior[:,0]/(.64+.36*posterior[0,0])
        trait=trait+(expert-.6*trait[:,0])[:,None]*loading
    # Expertise and observed past choices are available to both candidate readers.
    a=z*cell["dose"]*(world=="weights")
    b=z*cell["dose"]*(world in ("arrows","proxy"))
    previous=np.zeros((n,5))
    last=np.zeros((n,3))
    data=[]
    for _ in range(steps):
        rates=np.broadcast_to([.30,.38,.62],(n,3))+.08*np.tanh(expert[:,None])
        planned=np.stack([rates, np.broadcast_to(ROOM[:,1]+ROOM[:,2],rates.shape),
                          np.broadcast_to((previous[:,2]-.2)[:,None],rates.shape),
                          (previous[:,0,None]-.2)*rates,np.zeros_like(rates)],axis=2)
        # Expected change in total utility includes rotation and the expected cost of a setback.
        planned*=np.array([.6,1.1,.35,.8,-.4])
        base=.25*ROOM.sum(1)+expert[:,None]*np.array([.55,-.1,-.35])+.6*last
        eta=base+.45*(a@ROOM[:,ORDER].T+(planned*b[:,None,:]).sum(2))
        chosen=(eta+rng.gumbel(size=eta.shape)).argmax(1)
        rate=rates[np.arange(n),chosen]
        magnitude=(rng.random(n)<rate).astype(float)
        shock=magnitude*np.where(rng.random(n)<.5,-1.,1.)
        pleasant=rng.normal(.25-.3*(chosen==2),1,n)
        x=transition(previous,chosen,shock,pleasant)
        offset=-.84+.14*previous+.14*ROOM[chosen]+arrows(x*.13)
        noise=rng.normal(size=(n,5))
        if cell["correlated"]:
            noise[:,4]=-.10*noise[:,0]+np.sqrt(.99)*noise[:,4]
        y=np.maximum(0.,offset+a[:,ORDER]+arrows(b*x)+noise)
        if world=="proxy":
            y[:,3]=np.maximum(0.,pleasant-.84)
        data.append((base,planned,chosen,rate,x,offset,y))
        previous=y
        last=np.eye(3)[chosen]
    names=("base","planned","room","rate","x","offset","y")
    return dict(zip(names,[np.stack(v,axis=1) for v in zip(*data)]),trait=trait,
                measured=measured,expert=expert)


def tobit(y,mu,rho=0.):
    """Joint opposite-sign errors in the first and last ratings, unit marginal SD."""
    diff=y-mu
    logp=-.5*diff**2-LOGN
    grad=diff.copy()
    censored=y==0
    lp=log_ndtr(-mu[censored])
    logp[censored]=lp
    grad[censored]=-np.exp(-.5*mu[censored]**2-LOGN-lp)
    if rho:
        s=np.sqrt(1-rho*rho)
        a,b=censored[:,0],censored[:,4]
        full=~(a|b)
        u,v=diff[full,0],diff[full,4]
        logp[full,0]=-2*LOGN-np.log(s)-.5*(u*u-2*rho*u*v+v*v)/s**2
        logp[full,4]=0
        grad[full,0]=(u-rho*v)/s**2
        grad[full,4]=(v-rho*u)/s**2
        for j,k,mask in ((0,4,a&~b),(4,0,b&~a)):
            t=(-mu[mask,j]-rho*diff[mask,k])/s
            lc=log_ndtr(t)
            logp[mask,j]=lc
            ratio=np.exp(-.5*t*t-LOGN-lc)/s
            grad[mask,j]=-ratio
            grad[mask,k]+=rho*ratio
        both=a&b
        u,v=-mu[both,0],-mu[both,4]
        joint=ndtr(u)*ndtr(v)
        for node,w in zip(NODES,WEIGHTS):
            t=rho*(node+1)/2
            joint+=rho*w*np.exp(-.5*(u*u-2*t*u*v+v*v)/(1-t*t))/(4*np.pi*np.sqrt(1-t*t))
        require((joint>0).all(),"bivariate censor probability")
        logp[both,0]=np.log(joint)
        logp[both,4]=0
        grad[both,0]=-np.exp(-.5*u*u-LOGN)*ndtr((v-rho*u)/s)/joint
        grad[both,4]=-np.exp(-.5*v*v-LOGN)*ndtr((u-rho*v)/s)/joint
    return logp.sum(1),grad


def arrays(data,idx,cell,model,calibrated=False):
    n,t=data["room"][idx].shape
    def flatten(k):
        v=data[k][idx]
        return v.reshape((n*t,)+v.shape[2:])
    trait=np.repeat(data["trait"][idx] if calibrated else
                    np.sqrt(cell["r"])*data["measured"][idx],t,axis=0)
    x=flatten("x")
    base=flatten("base")
    choice=flatten("room")
    plan=flatten("planned") if model=="B" else ROOM[None,:,ORDER]
    cx=.45*trait[:,None,:]*plan
    y=flatten("y")
    offset=flatten("offset")
    scenarios=[]
    if cell["logged"]:
        scenarios.append((offset,x,np.zeros(n*t)))
    else:
        # Remove the realized shock from both the baseline and the feature matrix.
        rate=flatten("rate")
        fixed=offset-arrows(.13*x)
        # In latent mode do not expose even rounding residuals of the realized shock.
        fixed[:,[0,4]]=np.round(fixed[:,[0,4]],13)
        for val,w in ((0.,1-rate),(1.,rate/2),(-1.,rate/2)):
            gx=x.copy()
            gx[:,0]=abs(val)
            gx[:,4]=-val
            scenarios.append((fixed+arrows(.13*gx),gx,np.log(w)))
    design=[(o,trait*f if model=="B" else trait,w) for o,f,w in scenarios]
    return n,t,base,cx,choice,y,design,-.1 if cell["correlated"] else 0.,model


def objective(data,beta,details=False):
    n,t,base,cx,choice,y,design,rho,model=data
    logits=base+cx@beta
    lp=logits-logsumexp(logits,axis=1,keepdims=True)
    idx=np.arange(len(y))
    value=lp[idx,choice]
    deriv=cx[idx,choice]-(np.exp(lp)[:,:,None]*cx).sum(1)
    ll,gr=[],[]
    for offset,features,w in design:
        term=features*beta
        mu=offset+(arrows(term) if model=="B" else term[:,ORDER])
        z,g=tobit(y,mu,rho)
        if model=="B":
            a,b,c,d,e=g.T
            g=np.column_stack((a,(b+c)/np.sqrt(2),(d-b)/np.sqrt(2),d,e))
        else:
            g=g[:,np.argsort(ORDER)]
        ll.append(z+w)
        gr.append(g*features)
    if len(ll)>1:
        li=logsumexp(ll,axis=0)
        contribution=sum(np.exp(x-li)[:,None]*g for x,g in zip(ll,gr))
    else:
        li,contribution=ll[0],gr[0]
    total=value+li
    if details:
        return total.reshape(n,t).sum(1)
    return -total.mean(),-(deriv+contribution).mean(0)


def fit(data,fn=objective):
    optimum=minimize(lambda v:fn(data,v),np.zeros(5),jac=True,method="L-BFGS-B",
                     bounds=[(-2.,2.)]*5,options={"ftol":1e-14,"gtol":1e-9,"maxls":60})
    require(np.isfinite(optimum.fun) and (optimum.success or np.linalg.norm(optimum.jac)<1e-6),
            "likelihood convergence")
    return optimum.x


def naive(data,logged=True):
    # Separate within-person OLS followed by ordinary between-person regressions.
    x=data["x"]
    y=data["y"]
    responses=np.stack([y[:,:,0],(y[:,:,1]+y[:,:,2])/np.sqrt(2),
                        (y[:,:,3]-y[:,:,1])/np.sqrt(2),y[:,:,3],y[:,:,4]],axis=-1)
    centered=x-x.mean(1,keepdims=True)
    denom=(centered**2).sum(1)
    slopes=(centered*responses).sum(1)/np.maximum(1.e-12,denom)
    output=[]
    for k in range(5):
        ok=denom[:,k]>1.e-8
        if (not logged and k in (0,4)) or ok.sum()<4:
            output.append((0.,0.,0))
            continue
        z=data["measured"][ok,k]
        z=z-z.mean()
        v=slopes[ok,k]
        coef=z@v/(z@z)
        se=np.sqrt(np.sum((v-v.mean()-coef*z)**2)/(len(v)-2)/(z@z))
        output.append((coef,se,int(ok.sum())))
    return np.array(output)


def panel(cell,rng,resample,repair=False,n=PEOPLE,solver=None):
    d=generate(cell,rng,n)
    split=rng.permutation(n)
    test,train=split[:n//5],split[n//5:]
    if repair:
        # Calibrate residual expertise from training people only. Keep the measured trait scale.
        design=np.column_stack((d["measured"],np.ones(n)))
        expert=d["expert"]
        rate=np.linalg.lstsq(design[train],expert[train],rcond=None)[0]
        residual=expert-design@rate
        empirical=d["measured"][train].T@expert[train]/(len(train)*np.sqrt(cell["r"]))
        gain=(empirical-d["trait"][train].T@expert[train]/len(train))
        d["trait"]+=residual[:,None]*gain[None,:]/max(.05,np.mean(residual[train]**2))
    fitted=[]
    scores=[]
    for model in ("A","B"):
        train_set=arrays(d,train,cell,model,repair)
        held=arrays(d,test,cell,model,repair)
        if solver is None:
            beta=fit(train_set)
            logp=lambda b:objective(held,b,True)
        else:
            beta,logp=solver(train_set,held)
        fitted.append(beta)
        scores.append(logp(beta))
        if model=="B":
            drops=np.column_stack([scores[1]-logp(np.where(np.arange(5)==k,0.,beta))
                                   for k in range(5)])
    raw=np.column_stack([scores[1]-scores[0],drops])
    intervals=summary(raw.mean(0),means(raw,resample))
    calls=sign(intervals,.005)
    ordinary=naive(d,cell["logged"])
    usable=np.array([cell["logged"],True,True,True,cell["logged"]])
    return dict(estimate=intervals,win=int(calls[0]),arrows=((calls[1:]>0)&(beta>0)).astype(int),
                ols=ordinary,naive=((ordinary[:,0]>1.96*ordinary[:,1])&usable).astype(int),
                observed=usable,beta=np.array(fitted),fold=len(test),people=n,
                floors=(d["y"]==0).mean((0,1)),loss=raw)
