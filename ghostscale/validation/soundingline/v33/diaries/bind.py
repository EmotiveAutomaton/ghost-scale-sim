import pandas as pd
from . import clock
from .diary import FEATURES, FEELINGS, PARTNERS

BAD=FEATURES[2:]

FULL=[p+v for p in ('a_','b_') for v in FEATURES]

def adjacent(frame):
    x=frame.loc[frame.interaction.eq(1)].reset_index(drop=True)
    cols=[*FEATURES,*FEELINGS]
    values=x[cols].copy()
    values['kind']=x[PARTNERS].bfill(axis=1).iloc[:,0]
    a=pd.concat([x[['id']],values.shift().add_prefix('a_'),values.add_prefix('b_')],axis=1)
    return x,a.loc[clock.pairs(x)].reset_index(drop=True)

def clean(x,side,floors):
    return x[[side+k for k in BAD]].eq([floors[k] for k in BAD]).all(axis=1)

def other(x):
    return x.a_kind.notna() & x.b_kind.notna() & x.a_kind.ne(x.b_kind)
