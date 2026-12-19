"""Anonymous, coupled sensor and motor dynamics with fixed opportunity noise."""
import numpy as np
from .common import stream


def make(job, layout, split, rep, n, d=5, m=8, steps=8, noise=.5):
    def gen(key):
        return stream(job,split+"-"+key,rep,layout)
    # The changed topology keeps the actuator roles. A role change keeps the graph.
    motor = stream(job,"public-calibration",0,"physical").normal(size=(d,m))
    motor /= np.linalg.norm(motor,axis=0)
    if layout == "roles":
        motor = np.roll(motor,1,axis=1)
    inverse = np.linalg.solve(motor@motor.T+.08*np.eye(d),motor)
    return dict(M=motor,inverse=inverse,x=gen("initial").normal(size=(n,d)),
                eps=gen("process").normal(0,.1,(steps,n,d)),
                eta=gen("sensor").normal(0,noise,(steps+1,n,d)),
                responsive=gen("responsive").random(n)<.5, mode=gen("sensor-mode").integers(0,3,n),
                partner=gen("partner").normal(size=n),cue=gen("cue").normal(0,.4,(steps,n)),
                trust=gen("trust").random(n)<.8,opportunity=gen("opportunity").random((steps,n))<.6,
                graph=layout=="graph",common_cue=job["family"]=="B")


def physical(x,u,M,eps,responsive,env,graph=False):
    if not np.isfinite(u).all():
        raise ValueError("invalid motor command")
    effect = u@M.T
    if env>=1:
        effect[...,1] *= responsive & (abs(effect[...,1])>.25)
        decay = np.where(np.arange(x.shape[-1])%2==0,.95,.55)
    else:
        decay = .85
    nxt = x*decay + effect + eps
    if graph:
        nxt[...,1:] += .06*x[...,:-1]
    hazard = 8.*(nxt[...,0]<-1.25) if env>=1 else 0.
    deficit = ((nxt**2) if env<0 else np.maximum(abs(nxt)-.25,0)**2).sum(-1)
    return nxt,deficit+.05*(u*u).sum(-1)+.02+hazard


def observe(t,x,sensor,j,env):
    noise = t["eta"][j].copy()
    if env>=1 and j>0:
        noise[:,2] = np.where(t["mode"]==1,noise[:,2]+.5,
                              np.where(t["mode"]==2,noise[:,3],noise[:,2]))
    return x+noise*np.exp2(-sensor)


def bridge():
    from ghostscale.validation.soundingline.v35 import world as old
    tape = old.make("V36","bridge","source",6)
    out = []
    for bio in (False,True):
        for force in (0.,.15):
            command = np.full((6,8),force)
            x = tape.initial.copy()
            cost = np.zeros(6)
            for e in tape.innovation:
                x,c = physical(x,command,tape.motor,e,tape.reversible,int(bio))
                cost += c
            ref = old.roll(tape,bio,lambda y,j,choice:command)["cost"]
            np.testing.assert_allclose(cost,ref,rtol=0,atol=1e-10)
            out.append(float(cost.mean()))
    return out
