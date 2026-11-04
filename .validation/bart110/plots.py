"""Real posterior plot evidence; run identically on baseline and candidate in Docker."""
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pymc as pm

import pymc_bart as pmb

plt.switch_backend('Agg')
out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
rng=np.random.default_rng(912)
X=rng.normal(size=(50,3));X[:,2]=np.tile([1,0],25)
signal=3*X[:,2]+0.2*X[:,0]
Y=np.stack([signal,-signal])+rng.normal(scale=0.1,size=(2,50))
models=[]
for outputs in [1,2]:
    with pm.Model():
        options={'shape':(2,50)} if outputs==2 else {}
        mu=pmb.BART('mu',X,Y[0],m=20,**options)
        pm.Normal('observed',mu,0.1,observed=Y if outputs==2 else Y[0])
        pm.sample(tune=200,draws=200,chains=2,cores=1,random_seed=912)
    models.append(mu)
report={}
for name,mu,variables in [('discrete',models[0],[2]),('mixed',models[0],[2,0]),('multioutput',models[1],[2,0])]:
    axes=pmb.plot_ice(mu,X=X,var_idx=variables,var_discrete=[2],instances=3,samples=10,
                      random_seed=29,smooth=False)
    report[name]=[{'xlabel':ax.get_xlabel(),'lines':[{'x':line.get_xdata().tolist(),
        'y':line.get_ydata().tolist(),'marker':line.get_marker(),'linestyle':line.get_linestyle(),
        'color':line.get_color(),'alpha':line.get_alpha()} for line in ax.lines]} for ax in axes]
    axes[0].figure.savefig(out/(name+'.png'),bbox_inches='tight',dpi=130)
    plt.close('all')
(out/'artists.json').write_text(json.dumps(report,indent=2))
