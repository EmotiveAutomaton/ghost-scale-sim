"""Price-matched V36 direction controls for frozen B and F policies."""
import numpy as np

from . import anonymous as old, f, world
from .protocol import rng

EPS = 1e-12
TOL = 1e-10
F_CASES = ("ordinary", "reversed", "independent", "no_contact_payoff")
B_CASES = tuple(f"{change}_{env}_{duration}" for change in ("joint", "motor", "sensor")
                for env in ("private", "partner") for duration in ("episode", "first"))


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def split(x, y):
    require(x.shape == y.shape and x.ndim == 2 and np.isfinite([x,y]).all(), "invalid inputs")
    axis = x/np.maximum(norm(x)[:,None], EPS)
    parallel = (axis*y).sum(-1,keepdims=True)*axis
    usable = (norm(x)>EPS) & (norm(y-x)>EPS) & (norm(y-parallel)>EPS)
    return axis, parallel, usable


def check_price(x, y, z, valid):
    """The final squared price and distance are both checked in physical units."""
    require(np.isfinite(z).all() and z.shape[:-1] == valid.shape, "invalid control")
    pe = abs((z*z).sum(-1)-(y*y).sum(-1))
    de = abs(norm(z-x)-norm(y-x))
    require(np.all(~valid | ((pe <= TOL) & (de <= TOL) & (norm(z-y)>EPS))), "unmatched price")
    return [float(a[valid].max(initial=0.)) for a in (pe,de)]


def reflect(x, y):
    require(x.shape[-1] == 2 and max(abs(x).max(),abs(y).max()) <= 1+EPS, "F output")
    _,proj,possible = split(x,y)
    z = 2*proj-y
    inside = (abs(z)<=1.).all(-1)
    ok = possible & inside
    err = check_price(x,y,z,ok)
    return np.where(ok[:,None],z,x), ok, possible, err


def rotations(x, y, gen):
    axis,proj,possible = split(x,y)
    u = gen.normal(size=(256,*x.shape))
    u -= (u*axis).sum(-1,keepdims=True)*axis
    z = proj + u/np.maximum(norm(u)[...,None],EPS)*norm(y-proj)[:,None]
    return z, possible & (norm(z-y)>EPS) & (norm(u)>EPS)


def physical_controls(x, y, inverse, motor_rng, sensor_rng):
    """Preserve demand and displacement in actuator space, not latent force space."""
    require(x.shape[-1] == 10 and inverse.shape == (5,8), "B coordinates")
    transform = .85*np.linalg.cholesky(inverse@inverse.T)
    motor, mov = rotations(x[:,:5]@transform, y[:,:5]@transform, motor_rng)
    force = motor@np.linalg.inv(transform)
    sense_x,sense_y = (1+x[:,5:])/2,(1+y[:,5:])/2
    sense, obs = rotations(sense_x,sense_y,sensor_rng)
    ok = mov & obs & (abs(force)<=1).all(-1) & ((sense>=0)&(sense<=1)).all(-1)
    cols = np.arange(len(x))
    idx = np.argsort(~ok, axis=0, kind="stable")[:32]
    valid = ok[idx,cols]
    force = force[idx,cols]
    sense = sense[idx,cols]
    errors = [check_price(.85*x[:,:5]@inverse,.85*y[:,:5]@inverse,.85*force@inverse,valid),
              check_price(sense_x,sense_y,sense,valid)]
    control = np.concatenate([force,2*sense-1],axis=-1)
    return np.where(valid[...,None],control,x), valid, mov.any(0)&obs.any(0), errors


def streams(group, stage, layout, block, n):
    ns = stage+":direction1"
    if group.startswith("F"):
        return f.scenes(rng("F",ns,layout,"interaction",block),n,layout,True), ()
    t = world.make(dict(family="B",stage=stage,variant="direction1",rep=0),
                   layout,"matched-command",block,n)
    return t, tuple(rng("B",ns,layout,key,block) for key in ("motor-rotation","sensor-rotation"))


def retain(loss, valid):
    require(np.isfinite(loss).all() and np.array_equal(loss[0],loss[2]), "restoration")
    count = valid.sum(0)
    avg = (loss[3:]*valid).sum(0)/np.maximum(count,1)
    return np.stack([loss[0],loss[1],loss[2],avg,loss[1]*(count>0)])


def interact(t, model, kind, layout, x, y, restored):
    z,good,possible,errors = reflect(x,y)
    initial = np.stack([x,y,restored,z])
    base,reverse = old.f_cost(t,model,kind,layout,initial)
    inert = old.f_cost((*t[:-1],np.ones_like(t[-1])),model,kind,layout,initial)[0]
    contact = initial[...,0]*(1-initial[...,1])/2
    if layout == "roles":
        contact = -contact
    no_contact = base + 1-(contact-.55*t[1])**2
    independent = -f.payoff(np.asarray(model["w"])[None],np.array([model["size"]]),t,kind,
                            layout,no_contact=True)[0][0]
    require(np.max(abs(no_contact[0]-independent))<TOL, "contact accounting")
    losses = (base,reverse,inert,no_contact)
    cases = {key:retain(loss,good[None]) for key,loss in zip(F_CASES,losses,strict=True)}
    need = dict(strength=t[1],noise=t[2],rule=t[3],audience=t[4],independent=t[5],size=model["size"])
    return cases, good.astype(int), possible, errors, dict(commands=initial, scene=need)


def physical(t, model, x, y, restored, generators):
    z,valid,possible,errors = physical_controls(x,y,t["inverse"],*generators)
    slots = np.concatenate([x[None],y[None],restored[None],z])
    cases = {}
    for change in ("joint","motor","sensor"):
        initial = slots.copy()
        if change == "sensor":
            initial[...,:5] = x[:,:5]
        if change == "motor":
            initial[...,5:] = x[:,5:]
        require(abs(initial).max() <= 1+EPS, "illegal B command")
        for env,label in ((1,"private"),(2,"partner")):
            episode,first = old.b_cost(t,model,env,initial)
            for window,loss in (("episode",episode),("first",first)):
                cases[f"{change}_{label}_{window}"] = retain(loss,valid)
    return cases, valid.sum(0), possible, errors, dict(original=x, deleted=y, inverse=t["inverse"])


def block(job, model, layout, number):
    group = job["group"]
    stem,kind = group.split("-")
    n = job["n"]
    t, gen = streams(group,job["stream"],layout,number,n)
    def command():
        if stem == "F":
            return old.f_profiles(model,kind,t[0])
        return old.b_profiles(model,old.first_input(t,int(stem[-1])))
    x,effects,_ = command()
    index = job["alignment"]["selected"]
    y = x-effects[index] if index is not None else x.copy()
    restored = command()[0]
    require(np.array_equal(x,restored), "command rescue")
    if stem == "F":
        out = interact(t,model,kind,layout,x,y,restored)
    else:
        out = physical(t,model,x,y,restored,gen)
    cases,count,geometric,errors,audit = out
    return dict(transfer=layout,block=number,n=n,count=count,geometric=geometric,errors=errors,
                means={k:v.mean(1) for k,v in cases.items()},trace=cases,audit=audit)


def gates():
    x = np.array([[.4,0.],[0.,0.],[.5,0.],[.5,0.]])
    y = np.array([[.3,.6],[.5,.5],[.5,0.],[.2,0.]])
    z,ok,_,_ = reflect(x,y)
    try:
        check_price(x,y,x,np.ones(4,dtype=bool))
    except ValueError:
        broken = True
    else:
        broken = False
    return dict(reflection=bool(np.allclose(z[0],[.3,-.6]) and ok[0]),
                empty=not bool(ok[1:].any()), corrupted=broken)
