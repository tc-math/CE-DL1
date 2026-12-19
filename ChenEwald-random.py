"""Full-batch experiments with independent random initialization.
Run 'python ChenEwald-random.py' with NumPy and a C++17 compiler (g++ by
default). The embedded CPU loop uses double precision and scans every sample
at every iteration. No pretraining, sign constraints, resampling or restarts.
"""
import argparse
import csv
import ctypes as ct
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, permutations
from pathlib import Path
import subprocess
import tempfile
import numpy as np

# Shapes: data [class, coordinate, sample], parameter [layer, output, input or bias].
# hist[n,j,l,m] counts mask m at hidden layer l in class j at iteration n.
# The kth bit is one for a strictly positive preactivation.
CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
constexpr int N=512;
using Batch=double[3][N];
using Params=double[4][3][4];
using Hist=std::uint16_t[3][3][8];
extern "C" void run(int steps, const Batch* data, Params* pars, Hist* hist, double* loss) {
  for(int n=0; n<=steps; ++n){
    const Params& w=pars[n];
    Params g={};
    double sse=0;
    std::memset(hist[n],0,sizeof(Hist));
    for(int j=0;j<3;++j){
      alignas(64) Batch h[4], d[2];
      std::memcpy(h[0],data[j],sizeof(Batch));
      for(int l=0;l<4;++l){
        for(int r=0;r<3;++r){
          const auto& v=w[l][r];
          const auto& src=h[l];
          auto& dst=(l==3)?d[0][r]:h[l+1][r];
          for(int i=0;i<N;++i){
            double z=v[0]*src[0][i]+v[1]*src[1][i]+v[2]*src[2][i]+v[3];
            dst[i]=(l==3)?(z-double(r==j)):std::max(z,0.0);
          }
        }
        if(l<3){
          const auto& q=h[l+1];
          for(int i=0;i<N;++i){
            unsigned mask=(q[0][i]>0)+2*(q[1][i]>0)+4*(q[2][i]>0);
            ++hist[n][j][l][mask];
          }
        }
      }
      for(int r=0;r<3;++r)
        for(int i=0;i<N;++i) sse+=d[0][r][i]*d[0][r][i];
      if(n==steps)continue;
      for(int l=3;l>=0;--l){
        const auto& delta=d[(3-l)%2];
        for(int r=0;r<3;++r){
          double a=0,b=0,c=0,e=0;
          for(int i=0;i<N;++i){
            double v=delta[r][i];
            a+=v*h[l][0][i]; b+=v*h[l][1][i]; c+=v*h[l][2][i]; e+=v;
          }
          g[l][r][0]+=a; g[l][r][1]+=b; g[l][r][2]+=c; g[l][r][3]+=e;
        }
        if(l>0){
          auto& next=d[(4-l)%2];
          for(int r=0;r<3;++r)
            for(int i=0;i<N;++i){
              double v=delta[0][i]*w[l][0][r]+delta[1][i]*w[l][1][r]+delta[2][i]*w[l][2][r];
              next[r][i]=(h[l][r][i]>0)?v:0.0;
            }
        }
      }
    }
    loss[n]=std::sqrt(sse/N);
    if(n<steps)
      for(int l=0;l<4;++l) for(int r=0;r<3;++r) for(int k=0;k<4;++k)
        pars[n+1][l][r][k]=w[l][r][k]-(0.01/N)*g[l][r][k];
  }
}
"""
N=512
T=1600
PAIRS=list(combinations(range(3),2))
def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))

def data(seed):
    gen=rng(seed)
    g=gen.standard_normal((3,N//2,3))
    direction=g/np.linalg.norm(g,axis=-1,keepdims=True)
    offset=direction*0.01*gen.random((3,N//2,1))**(1/3)
    x=np.eye(3)[:,None,:]+np.concatenate([offset,-offset],axis=1)
    return np.ascontiguousarray(x.transpose(0,2,1))

def initial(law,seed):
    p=rng(seed).standard_normal((4,3,4))
    if law=='gaussian':
        p/=np.sqrt(3)
    elif law=='small_bias':
        p[:,:,:3]*=np.sqrt(2/3)
        p[:,:,3]*=0.01
    else:
        raise ValueError(law)
    return p

def compile_engine(directory):
    so=Path(directory).resolve()/'train.so'
    subprocess.run([os.environ.get('CXX','g++'),'-x','c++','-std=c++17','-O3',
                    '-ffp-contract=off','-fPIC','-shared','-','-o',str(so)],
                   input=CPP,text=True,check=True)
    fn=ct.CDLL(str(so)).run
    fn.argtypes=[ct.c_int]+[ct.c_void_p]*4
    fn.restype=None
    return fn

def train(fn,x,p,steps=T):
    pars=np.empty((steps+1,4,3,4),dtype=np.float64)
    pars[0]=p
    hist=np.empty((steps+1,3,3,8),dtype=np.uint16)
    loss=np.empty(steps+1,dtype=np.float64)
    assert x.shape==(3,3,N) and x.flags.c_contiguous and x.dtype==np.float64
    fn(steps, x.ctypes.data,pars.ctypes.data,hist.ctypes.data,loss.ctypes.data)
    if not np.isfinite(loss).all() or not np.all(hist.sum(-1)==N):
        raise ValueError('Nonfinite loss or invalid mask counts')
    return pars,hist,loss

def jobs(count):
    for law,base in [('gaussian',10000),('small_bias',20000)]:
        for i in range(count):
            yield law,2026+i%10,base+i

def measurements(hist,loss,law,data_seed,weight_seed):
    """Scan all steps, classes and layers, using each pair of coordinates.
    Wedge score is the smallest of the two open-ray counts and the
    open-quadrant count. The common origin is counted separately.
    """
    row=dict(law=law,data_seed=data_seed,parameter_seed=weight_seed,
             initial_cost=loss[0],final_cost=loss[-1])
    # Transpose for contiguous reductions over iterations.
    h=hist.transpose(3,1,2,0).copy()
    activations=[]
    for r in range(3):
        counts=sum(h[k] for k in range(8) if k & (1<<r))
        activations.append((counts>0)&(counts<N))
    ncut=sum(activations)
    def record(label,a):
        row[label+'_initial']=int(a[0])
        row[label+'_during']=int(a[1:].max())
        row[label+'_final']=int(a[-1])
    record('cuts',ncut.max(axis=(0,1)))
    record('first_layer_cuts',ncut[:,0].max(axis=0))
    record('max_origin',h[0].max(axis=(0,1)))
    record('max_boundary',(N-h[7]).max(axis=(0,1)))
    scores=[]; four=[]
    for r,t in PAIRS:
        u,v=1<<r,1<<t
        z=7-u-v
        ab=h[u+v]+h[7]
        a=h[u]+h[u+z]
        b=h[v]+h[v+z]
        o=h[0]+h[z]
        sc=np.minimum(np.minimum(ab,a),b)
        scores.append(sc)
        four.append(np.minimum(sc,o))
    scores=np.array(scores)
    record('four_sectors',np.maximum.reduce(four).max(axis=(0,1)))
    by_class_layer=scores.max(axis=0)
    score=by_class_layer.max(axis=(0,1))
    record('wedge',score)
    record('layer1_wedge',by_class_layer[:,0].max(axis=0))
    for layer in (1,2):
        record('layer%d_wedge'%(layer+1), by_class_layer[:,layer].max(axis=0))
    # Count a direct truncation of a ball only if this class is fully active
    # in all earlier hidden layers at the same iteration.
    prior=np.ones_like(by_class_layer,dtype=bool)
    prior[:,1:]=np.logical_and.accumulate(h[7][:,:-1]==N,axis=1)
    fresh=by_class_layer*prior
    record('intact_wedge',fresh.max(axis=(0,1)))
    row['intact_classes']=int((fresh[:,:,1:].max(axis=(1,2))>=26).sum())
    row['intact_start_to_wedge']=int((fresh[:,:,1:]*(prior[:,:,0] & (h[7][:,:,0]==N))[:,:,None]).max())
    for j in range(3):
        steps=np.flatnonzero(by_class_layer[j].max(axis=0)[1:]>=26)+1
        row['first_class%d'%(j+1)]=int(steps[0]) if len(steps) else -1
        row['first_layer_class%d'%(j+1)]=int(np.argmax(by_class_layer[j,:,steps[0]]>=26))+1 if len(steps) else -1
    record('wedged_classes',(by_class_layer.max(axis=1)>=26).sum(axis=0))
    row['ever_wedged_classes']=int((by_class_layer[:,:,1:].max(axis=(1,2))>=26).sum())
    row['weak_wedge_steps']=int(np.count_nonzero(score[1:]))
    row['wedge_steps']=int(np.count_nonzero(score[1:]>=26))
    row['first_wedge']=int(np.argmax(score[1:]>=26)+1) if row['wedge_steps'] else -1
    row['last_wedge']=int(len(score)-1-np.argmax(score[::-1]>=26)) if row['wedge_steps'] else -1
    row['peak_step']=int(score[1:].argmax()+1)
    peak=row['peak_step']
    pair,clas,layer=np.unravel_index(scores[:,:,:,peak].argmax(),(3,3,3))
    row.update(peak_class=clas+1,peak_layer=layer+1,peak_pair=pair+1)
    # Best one-to-one matching of classes to layers, maximizing the
    # minimum origin count (respectively wedge score) over three matches.
    for name,metric in [('matching',h[0]),('matched_wedge',by_class_layer)]:
        best=np.zeros(len(loss),dtype=np.uint16)
        for perm in permutations(range(3)):
            best=np.maximum(best,np.minimum(np.minimum(metric[0,perm[0]],metric[1,perm[1]]),metric[2,perm[2]]))
        record(name,best)
    for n in (20,80,400,1600):
        if n<len(loss):
            row['wedge_at_%d'%n]=int(score[n])
            row['cost_at_%d'%n]=float(loss[n])
    return row

def write_csv(rows,path):
    with open(path,'w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def structured(alpha):
    """The two deterministic initializations in Section 3.1; controls only."""
    I=np.eye(3)
    u=np.ones(3)/np.sqrt(3)
    lam=1/np.sqrt(2)
    S=lam*I+(1-lam)*np.outer(u,u)
    V,c=I,np.zeros(3)
    layers=[]
    for j,f in enumerate((np.full((3,3),1/3)-I)*np.sqrt(3/2)):
        R=I-np.outer(f,f)-np.outer(u,u)+np.outer(u,f)-np.outer(f,u)
        new_V=S@R
        new_c=-new_V[:,j]+0.015*u
        W=np.linalg.solve(V.T,new_V.T).T
        layers.append(np.column_stack((W,new_c-W@c)))
        V,c=new_V,new_c
    out=alpha*I+(1-alpha)*np.ones((3,3))/3
    W=np.linalg.solve(V.T,out.T).T
    layers.append(np.column_stack((W,-W@c)))
    return np.stack(layers)

def picture(fn,path):
    """Orthogonal projection of first-layer truncation onto the row 1,2 plane.
    The data center e_1 is the origin and the input radius the unit of length.
    The coordinates with ReLU output exactly zero determine the two open rays.
    """
    x=data(2026)
    P,H,L=train(fn,x,initial('gaussian',10110))
    lines=[r'\begin{tikzpicture}[x=34pt,y=34pt,font=\footnotesize]',
           r'\def\pointat#1#2{(#1,#2) circle[radius=\ptsize]}']
    for j,n in enumerate((0,400,660,1600)):
        W,b=P[n,0,:,:3],P[n,0,:,3]
        h=np.maximum(W@x[0]+b[:,None],0)
        z=np.linalg.solve(W,h-b[:,None])
        normals=W[:2]/np.linalg.norm(W[:2],axis=1,keepdims=True)
        basis=np.array([normals[0]-normals[1],normals[0]+normals[1]])
        basis/=np.linalg.norm(basis,axis=1,keepdims=True)
        xy=(basis@(z-np.eye(3)[0,:,None])/0.01).T
        vx,vy=basis@(-np.linalg.solve(W,b)-np.eye(3)[0])/0.01
        a,b0=basis@normals[0]
        slope=a/b0
        dist=xy[:,1]-vy-slope*np.abs(xy[:,0]-vx)
        side=(h[:2]==0).any(axis=0)
        apex=(h[:2]==0).all(axis=0)
        assert dist.min()>-1e-9 and np.array_equal(np.abs(dist)<1e-9,side)
        counts=[((h[0]>0)&(h[1]>0)).sum(),((h[0]>0)&(h[1]==0)).sum(),
                ((h[0]==0)&(h[1]>0)).sum(),apex.sum()]
        print('Figure at step %d, ++, +0, 0+, 00:'%n,*counts,'cost %.7g'%L[n])
        assert abs(xy).max()<1.18
        lines += [r'\begin{scope}[shift={(%.2f,0)}]'%(j*2.60),
                  r'\node at (0,-1.33) {$n=%d$};'%n,
                  r'\clip (-1.19,-1.12) rectangle (1.19,1.22);',
                  r'\draw[black!55,densely dashed,line width=.38pt] (0,0) circle[radius=34pt];']
        for sign in [-1,1]:
            # Clip each ray analytically to the panel.
            lo=max(0,-1.18-sign*vx,(-1.10-vy)/slope)
            hi=min(1.18-sign*vx,(1.21-vy)/slope)
            if hi>lo:
                lines.append(r'\draw[black!75,line width=.42pt] (%.5f,%.5f)--(%.5f,%.5f);'%(
                    vx+sign*lo,vy+slope*lo,vx+sign*hi,vy+slope*hi))
        for choose,shade,size in ((~side,62,.56),(side&~apex,100,.72),(apex,100,1.35)):
            pts=np.unique(np.round(xy[choose],4),axis=0)
            if len(pts)==0:continue
            lines.append(r'\def\ptsize{%.2fpt}'%size)
            for start in range(0,len(pts),6):
                lines.append(r'\fill[black!%d] '%shade+' '.join(
                    r'\pointat{%.4f}{%.4f}'%tuple(v) for v in pts[start:start+6])+';')
        lines.append(r'\end{scope}')
    lines.append(r'\end{tikzpicture}')
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')

def summarize(rows):
    for law in dict.fromkeys(row['law'] for row in rows):
        sample=[row for row in rows if row['law']==law]
        def col(name):
            return np.array([row[name] for row in sample])
        print(law,len(sample),'runs')
        print('one or more cuts, two or more cuts:',sum(col('cuts_during')>0),
              sum(col('cuts_during')>=2))
        for threshold in (1,6,26):
            hits=col('wedge_during')>=threshold
            print('threshold', threshold, 'initial, ever after start, final, layer 1:',
                  sum(col('wedge_initial')>=threshold),sum(hits),
                  sum(col('wedge_final')>=threshold),sum(col('layer1_wedge_during')>=threshold))
        print('intact input to the layer, also fully active at start:',
              sum(col('intact_wedge_during')>=26),sum(col('intact_start_to_wedge')>=26))
        print('classes with a wedge at any step (0,1,2,3):',
              np.bincount(col('ever_wedged_classes'),minlength=4))
        good=col('final_cost')<0.05
        print('cost < 0.05, of these ever, at end:',sum(good),
              sum(good & hits),sum(good & (col('wedge_final')>=26)))
        print('first appearance after 1600:',sum(col('first_wedge')>1600))
    vals=[row['wedge_steps'] for row in rows if row['wedge_steps']]
    if vals:
        print('Median number of positive steps given a wedge:',np.median(vals))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('results'))
    ap.add_argument('--jobs',type=int,default=min(6,os.cpu_count() or 1))
    ap.add_argument('--count',type=int,default=1000,help='trials per initialization law')
    ap.add_argument('--extended',type=int,default=100,help='first trials per law to run to 16000')
    ap.add_argument('--figure-only',action='store_true')
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        fn=compile_engine(tmp)
        picture(fn,args.out/'wedge-random.tex')
        if args.figure_only:return
        with ThreadPoolExecutor(args.jobs) as pool:
            for steps,count in [(T,args.count),(16000,min(args.extended,args.count))]:
                if count<1:continue
                def one(item):
                    law,sd,sp=item
                    P,H,L=train(fn,data(sd),initial(law,sp),steps)
                    return measurements(H,L,law,sd,sp)
                rows=list(pool.map(one,jobs(count)))
                print(steps,'steps')
                summarize(rows)
                write_csv(rows,args.out/('results%d.csv'%steps))
        controls=[]
        for alpha in (.9,1.1):
            for sd in range(2026,2036):
                P,H,L=train(fn,data(sd),structured(alpha))
                controls.append(measurements(H,L,'alpha_'+str(alpha),sd,0))
        write_csv(controls,args.out/'controls.csv')
        summarize(controls)

if __name__=='__main__':
    main()
