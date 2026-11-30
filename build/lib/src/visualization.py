import numpy as np
import matplotlib.pyplot as plt

def plot_performance(time_array,metric_array,title,show=True):
    t,y=np.asarray(time_array),np.asarray(metric_array)
    if t.ndim!=1 or y.ndim!=1 or t.shape!=y.shape: raise ValueError('Expected equal-length vectors')
    fig,ax=plt.subplots(figsize=(10,4)); ax.plot(t,y,label=title); ax.set(xlabel='Time',ylabel=title,title=title+' over Time'); ax.legend(); fig.tight_layout()
    if show: plt.show()
    return fig,ax
