"""Three-intent temporal adjustment using original traversal evidence.
No query text, gold, query subtype or AI calls. Date cutoff remains upstream.
"""
from collections import defaultdict
from datetime import datetime
import numpy as np
MODES=('threeclass_time','threeclass_time_decay','threeclass_typed_time')
CAP=.08
DECAY=.7

def temporal_adjust(memos, hybrid, evidence, intent, mode):
    if mode not in MODES or intent not in ('past','change'):
        raise ValueError('unsupported mode or intent')
    h=np.asarray(hybrid,dtype=float)
    ids={str(m['id']):i for i,m in enumerate(memos)}
    times={}
    for i,m in enumerate(memos):
        try:
            dt=datetime.fromisoformat(m['created_at'].replace('Z','+00:00'))
            if dt.tzinfo is not None: times[i]=dt.timestamp()
        except (ValueError,TypeError,KeyError,AttributeError,OverflowError):
            continue
    groups=defaultdict(dict)
    for i,paths in evidence.items():
        if i not in times: continue
        for path in paths:
            a=ids.get(str(path['anchor_id']))
            if a not in times: continue
            groups[a][i]=path
    delta=np.zeros_like(h)
    for a,paths in groups.items():
        ts=[times[a]]+[times[i] for i in paths]
        lo,hi=min(ts),max(ts)
        if hi==lo: continue
        for i,path in paths.items():
            pos=(times[i]-lo)/(hi-lo)
            value=CAP*((1-pos) if intent=='past' else pos)
            if mode=='threeclass_time_decay':
                value*=DECAY**(path['hops']-1)
            elif mode=='threeclass_typed_time':
                if path['relation'] not in ('revision','development'): continue
                if intent=='past' and path['direction']!='backward': continue
            delta[i]=max(delta[i],value)
    return np.clip(h+delta,0,1)
