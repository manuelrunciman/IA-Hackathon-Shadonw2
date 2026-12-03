"""Timestamp-joined X context; all fitted statistics use training rows only."""
from datetime import timedelta
import numpy as np
from features import hours

OFFSETS=(-6,-3,-2,-1,0,1,2,3,6)
CHANNELS=9*6+8+2+4+1


def make_1c(x,times,train):
    dates=hours(times)
    assert len(set(dates))==len(dates) and all(a<b for a,b in zip(dates,dates[1:]))
    position={date:i for i,date in enumerate(dates)}
    mu=x[train].mean((0,1,2),dtype=np.float64).astype('float32')
    sd=np.maximum(x[train].std((0,1,2),dtype=np.float64),1e-5).astype('float32')
    out=np.zeros((len(x),CHANNELS,17,13),dtype='float32')
    for i,date in enumerate(dates):
        c=0
        for dt in OFFSETS:
            j=position.get(date+timedelta(hours=dt))
            # Do not use post-cut X when constructing a training example.
            if j is not None and (not train[i] or train[j]):
                out[i,c:c+4]=((x[j]-mu)/sd).transpose(2,0,1)
                out[i,c+4]=1
                out[i,c+5]=dt/6
            c+=6
        for span in (24,48):
            ids=[position[t] for k in range(span+1)
                 if (t:=date-timedelta(hours=k)) in position]
            values=x[ids,...,:2]
            out[i,c:c+2]=((values.mean(0)-mu[:2])/sd[:2]).transpose(2,0,1)
            out[i,c+2:c+4]=(values.std(0)/sd[:2]).transpose(2,0,1)
            c+=4
        rh,temp=x[i,...,0],x[i,...,1]
        tc=temp-273.15
        gamma=np.log(np.maximum(rh,.01)/100)+17.62*tc/(243.12+tc)
        dew=243.12*gamma/(17.62-gamma)
        vpd=6.112*np.exp(17.62*tc/(243.12+tc))*(1-rh/100)
        out[i,c]=(dew-tc)/20
        out[i,c+1]=vpd/20
        c+=2
        for field,scale in ((rh,50),(temp,10)):
            north,east=np.gradient(field)
            out[i,c]=east/scale
            out[i,c+1]=-north/scale
            c+=2
        out[i,c]=np.hypot(x[i,...,2],x[i,...,3])/10
        assert c+1==CHANNELS
    assert np.isfinite(out).all()
    return out,mu,sd
