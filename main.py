import json,math,os
from bisect import bisect_left,bisect_right
ID=("insufficient_data",None);NC=("no_change",None)
SS="step_stable";SR="sustained_rise";SP="spike_recovery"

def M(x):
  s=sorted(x);n=len(s)
  if n==0:return 0.0
  m=n//2
  return s[m] if n%2 else 0.5*(s[m-1]+s[m])

def P(x,q):
  s=sorted(x)
  if not s:return 0.0
  p=q*(len(s)-1);a=int(math.floor(p));b=min(a+1,len(s)-1)
  return s[a]+(s[b]-s[a])*(p-a)

def Q(x,c):
  return sum(abs(v-c) for v in x)

def F(t,y):
  n=len(y)
  if n<8:return t,y
  o=sorted(range(n),key=lambda i:y[i]);s=[y[i] for i in o]
  def A(i,g):
    if i<0 or g<0.35:return None
    c=0.5*(s[i]+s[i+1])
    lw=[j for j in range(n) if y[j]<=c];kp=[j for j in range(n) if y[j]>c]
    if len(kp)<4 or not lw:return None
    if max(t[j] for j in lw)<min(t[j] for j in kp):
      ls=max(t[j] for j in lw)-min(t[j] for j in lw)
      ks=max(t[j] for j in kp)-min(t[j] for j in kp)
      ld=len(lw)/ls if ls>0 else 0.0;kd=len(kp)/ks if ks>0 else 0.0
      if kd<=0 or ld>=0.35*kd:return None
    return [t[j] for j in kp],[y[j] for j in kp]
  def sc(r):
    bg,bi=0.0,-1
    for i in r:
      g=s[i+1]-s[i]
      if g>bg:bg,bi=g,i
    return bg,bi
  bg,bi=sc(range(n//2))
  r=A(bi,bg)
  if r is not None:return r
  bg,bi=sc(range(n-1))
  if bg>=1.0:
    r=A(bi,bg)
    if r is not None:return r
  return t,y

def D(t,y):
  n=len(y);fl=[False]*n
  if n<5:return t,y,fl
  s=sorted(y)
  for i in range(n):
    lo=max(0,i-8);hi=min(n,i+9)
    nb=[y[j] for j in range(lo,hi) if j!=i]
    if len(nb)<2:continue
    dv=y[i]-M(nb)
    if abs(dv)<0.55:continue
    su=sum(1 for j in range(lo,hi) if j!=i and abs(y[j]-y[i])<0.22)
    a=bisect_left(s,y[i]-0.22);b=bisect_right(s,y[i]+0.22)
    if su==0 and (b-a)-1<=1:fl[i]=True
  kp=[i for i in range(n) if not fl[i]]
  return [t[i] for i in kp],[y[i] for i in kp],fl

def B(t,y):
  sn=t[-1]-t[0];w=sn/72 if sn>0 else 1.0
  gr={}
  for a,b in zip(t,y):
    k=int((a-t[0])/w);gr.setdefault(k,[]).append((a,b))
  u,h=[],[]
  for k in sorted(gr):
    p=gr[k];u.append(M([q[0] for q in p]));h.append(P([q[1] for q in p],0.60))
  return u,[M(h[max(0,i-1):i+2]) for i in range(len(h))]

def S(h):
  b=None
  for k in range(2,len(h)-1):
    a,c=M(h[:k]),M(h[k:]);cs=Q(h[:k],a)+Q(h[k:],c)
    if b is None or cs<b[0]:b=(cs,k,a,c)
  return b

def R(x,h):
  b=None
  for k in range(2,len(h)-1):
    a=M(h[:k]);rt=[]
    for i in range(k,len(h)):
      d=x[i]-x[k]
      if d>1e-9 and h[i]>a:rt.append((h[i]-a)/d)
    if not rt:continue
    sl=M(rt)
    if sl<=0:continue
    cs=Q(h[:k],a)
    for i in range(k,len(h)):cs+=abs(h[i]-(a+sl*(x[i]-x[k])))
    if b is None or cs<b[0]:b=(cs,k,a,sl)
  return b

def K(h):
  b=None;n=len(h)
  for k1 in range(2,n-3):
    for k2 in range(k1+1,n-1):
      a,m,c=M(h[:k1]),M(h[k1:k2]),M(h[k2:])
      cs=Q(h[:k1],a)+Q(h[k1:k2],m)+Q(h[k2:],c)
      if b is None or cs<b[0]:b=(cs,k1,k2,a,m,c)
  return b

def V(y):
  return [M(y[max(0,i-2):i+3]) for i in range(len(y))]

def C(t,y,lv,si):
  rl=V(y);n=len(y)
  for i in range(si,n):
    if rl[i]<lv:continue
    ah=[1 for j in range(i,min(n,i+5)) if rl[j]>=lv]
    if len(ah)>=max(1,min(3,n-i)):return i
  return None

def G(ti,vi):
  if len(ti)==0:return ID
  Y=[math.log(v) for v in vi]
  T,U=F(list(ti),list(Y))
  if len(T)<15:return ID
  if T[-1]-T[0]<14.0:return ID
  FT=list(T)
  W,Z,_=D(T,U)
  if len(W)<8:W,Z=T,U
  X,H=B(W,Z)
  if len(X)<5:return NC
  ba=M(H);fc=Q(H,ba)
  if fc<=1e-12:return NC
  sp=[abs(H[i+1]-H[i]) for i in range(len(H)-1)]
  nz=M(sp) if sp else 0.05
  md=max(0.16,2.5*nz)
  cd=None
  s=S(H)
  if s is not None:
    cs,k,pr,ps=s
    if ps-pr>=md and cs<0.90*fc:cd=(SS,k,(pr,ps,cs))
  r=R(X,H)
  if r is not None:
    cs,k,a,sl=r;el=a+sl*(X[-1]-X[k])
    if el-a>=max(md,0.22) and cs<0.90*fc:
      if cd is None or cs<cd[2][-1]-0.02*fc:cd=(SR,k,(a,sl,cs))
  g=K(H)
  if g is not None:
    cs,k1,k2,pr,mi,ps=g;up=mi-pr;rc=ps-pr
    if up>=max(md,0.22) and rc<=0.45*up and cs<0.86*fc:
      if cd is None or cs<cd[2][-1]-0.02*fc:cd=(SP,k1,(pr,mi,ps,k2,cs))
  if cd is None:return NC
  kd,kk,inf=cd
  if kd==SP:
    pr,mi,ps,k2,_=inf;sg=H[kk:k2]
    if len(sg)>=3 and sg[0]-sg[-1]>0.55*(mi-pr) and sg[-1]<pr+0.5*(mi-pr):return NC
  if kd==SS:
    pr,ps,_=inf;df=ps-pr;pb=H[:kk]
    if len(pb)>=5:
      da=min(range(len(pb)),key=lambda i:pb[i]);ea=pb[:da]
      if len(ea)>=2 and M(ea)>ps-0.35*df and pr<ps-0.55*df:
        ep=[y for t,y in zip(W,Z) if t<X[da]]
        if len(ep)>=5:return NC
    th=pr+0.30*(ps-pr)
  elif kd==SR:
    a,sl,_=inf;el=a+sl*(X[-1]-X[kk]);th=a+max(0.10,0.10*(el-a))
  else:
    pr,mi,ps,k2,_=inf;th=pr+0.35*(mi-pr)
  si=bisect_left(W,X[max(0,kk-2)]);ix=C(W,Z,th,si)
  on=W[ix] if ix is not None else X[kk]
  on=min(max(on,ti[0]),ti[-1])
  pp=[t for t in W if t<on];qp=[t for t in W if t>=on]
  pk=len(pp)>=6 and (pp[-1]-pp[0]>=10.0 if len(pp)>1 else False)
  qk=len(qp)>=7 and (qp[-1]-qp[0]>=14.0 if len(qp)>1 else False)
  if pk and qk:return kd,on
  if not qk:
    fe=qp[0] if qp else None;lp=pp[-1] if pp else None
    if fe is not None and lp is not None:
      tl=FT[-1]-0.5*(lp+fe)
      if len(qp)<=5 and tl<7.0:return ID
  return NC

def pf(a,b):
  with open(a,encoding="utf-8") as fh:d=json.loads(fh.readline())
  t=[float(x) for x in d["timestamps"]];v=[float(x) for x in d["values"]]
  lb,on=G(t,v)
  with open(b,"w",encoding="utf-8") as fh:fh.write(json.dumps({"label":lb,"onset_time":on})+"\n")

def run():
  i=os.environ.get("MAKEFUN_INPUT_DIR","/input");o=os.environ.get("MAKEFUN_OUTPUT_DIR","/output")
  os.makedirs(o,exist_ok=True)
  for n in sorted(os.listdir(i)):
    if n.endswith(".in"):pf(os.path.join(i,n),os.path.join(o,n[:-3]+".out"))

if __name__=="__main__":run()
