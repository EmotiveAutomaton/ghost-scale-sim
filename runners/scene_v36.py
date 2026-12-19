"""Illustrative paired trajectories, fixed to A primary seed zero and world zero."""
import time
from pathlib import Path
from runners.run_v36 import BASE,DOC,priority,loads,paths
from ghostscale.validation.soundingline.v36.protocol import PACKET,read,save,sha


def scene():
    priority()
    import numpy as np
    from ghostscale.validation.soundingline.v36.world import make
    from ghostscale.validation.soundingline.v36.fit import rollout
    from ghostscale.validation.soundingline.v36.codec import send,receive
    home,bulk=paths()
    ledger=loads(home)
    record=ledger["finished"]["A-core-primary-00"]
    assert record["job"]["packet"]==PACKET
    raw=bulk/record["relative"]/"fit/payload.json"
    if sha(raw)!=record["measurements"][0]["sha256"]:
        raise ValueError("source drift")
    payload=read(raw)
    model=payload["model"]
    primary=model["joint"]
    general=min(("full","heads","dense"),key=lambda k:model["arms"][k]["dev"])
    tape=make(record["job"],"graph","held",0,50)
    output={}
    timings={}
    # Measure batch latency separately. A receiver at fixed public state cannot see y.
    for name in dict.fromkeys([primary,general,model["rival"],"lookup"]):
        item=model["arms"][name]
        w=np.array(item["w"])[None]
        arm=item["arm"]
        y=(tape["x"]+tape["eta"][0])[None]
        timings[name]={"coefficients":w.size,"batch_size":50}
        values=[]
        for _ in range(31):
            start=time.perf_counter_ns()
            for repeat in range(20):
                receive(send(y,w,arm[0]),w,arm)
            values.append((time.perf_counter_ns()-start)/20/1000)
        timings[name]["median_batch_us"]=float(np.median(values[1:]))
    for key,arm,row in [("joint",primary,None),("general",general,None),("suppressed",primary,model["row"])]:
        item=model["arms"][arm]
        output[key]={"arm":arm,"suppressed":row}
        for occluded in (False,True):
            v=rollout(tape,item["w"],item["arm"],1,trace=True,disable=row,obstruction=occluded)
            label="obscured" if occluded else "ordinary"
            output[key][label]=dict(series=v["trajectory"],cost=v["cost"][0],sensing=v["sensing"][0])
            if not occluded and row is None:
                np.testing.assert_allclose(v["cost"],payload["rows"][0]["trace"][arm],rtol=0,atol=1e-10)
        assert output[key]["ordinary"]["series"][:2]==output[key]["obscured"]["series"][:2]
    target=BASE/"results/v36"
    save(target/"SCENE.json",dict(job=record["job"]["id"],block=0,world=0,transfer="graph",
        source=sha(raw),trajectories=output,columns=["desired","actuated","setting","departure"]))
    save(target/"LATENCY.json",timings)
    print(primary,general,model["rival"],timings)
    print({k:[x[z]["cost"] for z in ("ordinary","obscured")] for k,x in output.items()})
    render(output)


def render(output):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"text.color":"#1c3446","axes.labelcolor":"#1c3446",
                         "xtick.color":"#455868","ytick.color":"#455868","font.family":"DejaVu Sans"})
    fig,axes=plt.subplots(4,3,figsize=(11.5,7.2),sharex=True,sharey="row")
    labels=["Proposed move","Actual move","Precision¹","Departure"]
    for col,(key,title) in enumerate([("joint","Joint response"),("general","General controller"),
                                      ("suppressed","One joint row disabled")]):
        for row in range(4):
            ax=axes[row,col]
            ax.axvspan(2.82,3.18,color="#ede2cc",alpha=.85,zorder=0)
            for mode,color,marker,line in [("ordinary","#00665f","o","-"),("obscured","#b2451a","s","--")]:
                data=np.array(output[key][mode]["series"])[:,row]
                if row==2:
                    data=2**data/.5
                ax.plot(np.arange(1,9),data,color=color,lw=1.9,marker=marker,ms=4,linestyle=line,
                        label="Opening visible" if mode=="ordinary" else "Opening obscured")
            if row==0:
                ax.set_title(title,pad=12,loc="left",weight="bold",fontsize=11)
            if col==0:
                ax.set_ylabel(labels[row],fontsize=9)
            if row==3:
                ax.set_xlabel("Decision")
            ax.grid(axis="y",color="#dce3e8",lw=.65)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.tick_params(length=0,pad=4)
            ax.set_xticks(range(1,9))
    fig.subplots_adjust(left=.095,right=.975,bottom=.15,top=.785,hspace=.34,wspace=.18)
    fig.text(.047,.957,"One obscured reading in a new layout",fontsize=18,weight="bold")
    fig.text(.048,.915,"The first two decisions are identical. At decision 3, the actor loses one reading on the same simulated path.",fontsize=10)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper left",bbox_to_anchor=(.04,.898),frameon=False,ncol=2)
    fig.text(.047,.042,"¹ Inverse observation SD on coordinate one. Commands and departures use the same coordinate. This is one illustrative episode.",fontsize=9)
    fig.savefig(BASE/DOC/"OBSTRUCTION.png",dpi=145,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    import sys
    priority()
    if sys.argv[1:]==["--render-only"]:
        render(read(BASE/"results/v36/SCENE.json")["trajectories"])
    else:
        scene()
