import json, numpy as np, pandas as pd, pyreadstat, warnings, statsmodels.formula.api as smf
from shapely.geometry import shape, mapping, Polygon, MultiPolygon
from shapely.geometry.polygon import orient
def cw(g):
    return MultiPolygon([orient(p,-1.0) for p in g.geoms]) if g.geom_type=='MultiPolygon' else orient(g,-1.0)
from factor_analyzer.rotator import Rotator
from scipy import stats
warnings.filterwarnings("ignore")
df,meta=pyreadstat.read_sav('/mnt/user-data/uploads/9afe5311-Data_for_FA.sav')
lab=dict(meta.variable_value_labels['True.postcode']); lab[22.0]='TR16'
df['district']=df['True.postcode'].map(lab)
ITEMS=['Q7.2C','Q7.3','Q9.1','Q9.2','Q9.3','Q11.1','Q11.2','Q12.1','Q12.2C','Q12.3C','Q12.4','Q12.5','Q7.1C']
SHORT=['Incomers don’t get involved','Tourism sustains culture','Too many second homes locally','Second-home owners bring growth','Enough affordable housing','Represented by national government','Represented by local authorities','Local buyer better than outsider','Cornish unity in resisting second homes','Holiday lets damage community','Airbnbs, not second homes, raise prices','Restrict second homes as holiday lets','Shared history brings us together']
FULL=['People that move from outside of Cornwall don’t get involved in the community.','Tourism helps to sustain Cornwall’s culture and heritage.','There are too many second homes in my local area.','Second-home owners encourage the growth and development of my local area.','There is enough affordable housing in Cornwall all year round.','To what extent do you feel represented by national government?','To what extent do you feel represented by local authorities?','A local person buying a second home in the area is better than someone from outside of Cornwall.','I feel a sense of Cornish unity and pride in resisting second homes.','Airbnbs and holiday lettings damage our sense of community.','Airbnbs and other rental companies are more responsible than second homes for raising house prices.','Second homes should face more restrictions in being used as holiday lettings or Airbnbs.','I feel that the shared history of Cornwall brings us together.']
d=pd.DataFrame({'F1':df.FAC1_1,'F2':df.FAC2_1,'F3':df.FAC3_1,'F4':df.FAC4_1,
 'ident':df.Ethnicity_recoded.map({1:'English',2:'British',3:'Cornish',4:'Other'}),
 'age':df.Age.map({1:'18-24',2:'25-34',3:'35-44',4:'45-54',5:'55-64',6:'65+'}),
 'inc':df.Income_recoded.map({1:'<16k',2:'16-30k',3:'30-50k',4:'>50k'}),
 'emp':df.Employment.map({1:'FT',2:'FT seasonal',3:'PT',4:'PT seasonal',5:'Not employed/retired'}),
 'dist':df.district,'price':df.Houseprice_Postcode/1e5,'coast':df.Coast})
for i,c in enumerate(ITEMS): d[f'q{i+1}']=df[c]
R={}
# counts
def vc(s,order): return [[k,int((s==k).sum())] for k in order]
R['demo']={'ident':vc(d.ident,['Cornish','English','British','Other']),'age':vc(d.age,['18-24','25-34','35-44','45-54','55-64','65+']),'inc':vc(d.inc,['<16k','16-30k','30-50k','>50k']),'emp':vc(d.emp,['FT','FT seasonal','PT','PT seasonal','Not employed/retired'])}
R['n']=len(d); R['n_complete']=int(d[[f'q{i}' for i in range(1,14)]].notna().all(axis=1).sum())
# items
items=[]
for i in range(13):
    q=d[f'q{i+1}']; row={'short':SHORT[i],'full':FULL[i],'mean':float(q.mean()),'n':int(q.notna().sum()),'dist':[int((q==v).sum()) for v in range(1,11)],'agree':float((q>=6).mean()*100) if q.notna().any() else None}
    row['agree']=float((q.dropna()>=6).mean()*100)
    for g,col,order in [('ident','ident',['Cornish','English','British','Other']),('age','age',['18-24','25-34','35-44','45-54','55-64','65+']),('inc','inc',['<16k','16-30k','30-50k','>50k'])]:
        row[g]={k:[float(q[d[col]==k].mean()),int(q[d[col]==k].notna().sum())] for k in order}
    items.append(row)
R['items']=items
# PCA
X=d[[f'q{i}' for i in range(1,14)]].dropna(); Rm=np.corrcoef(X.values.T)
ev,V=np.linalg.eigh(Rm); o=ev.argsort()[::-1]; ev,V=ev[o],V[:,o]
L=V[:,:4]*np.sqrt(ev[:4]); rot=Rotator(method='promax',power=4); P=rot.fit_transform(L); phi=rot.phi_
Z=((X-X.mean())/X.std()).values; S=Z@np.linalg.solve(Rm,P@phi)
sp=d.loc[X.index,['F1','F2','F3','F4']].values
Cm=np.corrcoef(S.T,sp.T)[:4,4:]; perm=[int(np.argmax(abs(Cm[:,j]))) for j in range(4)]; sg=[np.sign(Cm[perm[j],j]) for j in range(4)]
P2=np.column_stack([P[:,perm[j]]*sg[j] for j in range(4)]); phi2=np.array([[phi[perm[a],perm[b]]*sg[a]*sg[b] for b in range(4)] for a in range(4)])
rng=np.random.default_rng(1); n,p=X.shape; sims=[np.sort(np.linalg.eigvalsh(np.corrcoef(rng.standard_normal((n,p)).T)))[::-1] for _ in range(1000)]
R['pca']={'eig':ev.tolist(),'pa95':np.percentile(sims,95,axis=0).tolist(),'loadings':P2.round(3).tolist(),'phi':phi2.round(3).tolist(),'n':int(n),'r_scores':[float(abs(Cm[perm[j],j])) for j in range(4)],'kmo':0.772}
# group means of factors
def gm(col,order):
    out={}
    for F in ['F1','F2','F3','F4']:
        res=[]
        for k in order:
            v=d.loc[d[col]==k,F].dropna(); m=v.mean(); se=v.std()/np.sqrt(len(v)) if len(v)>1 else np.nan
            res.append([k,float(m),float(m-1.96*se),float(m+1.96*se),int(len(v))])
        g=[d.loc[d[col]==k,F].dropna() for k in order]; H,pk=stats.kruskal(*[x for x in g if len(x)>0])
        out[F]={'rows':res,'H':float(H),'p':float(pk)}
    return out
R['groups']={'ident':gm('ident',['Cornish','English','British','Other']),'age':gm('age',['18-24','25-34','35-44','45-54','55-64','65+']),'inc':gm('inc',['<16k','16-30k','30-50k','>50k']),'emp':gm('emp',['FT','FT seasonal','PT','PT seasonal','Not employed/retired']),'coast':gm('coast',[1.0,2.0])}
# regressions
s=d.dropna(subset=['F1','ident','age','inc','emp']).copy()
T={'ident':"C(ident,Treatment('Cornish'))",'age':"C(age,Treatment('18-24'))",'inc':"C(inc,Treatment('<16k'))",'emp':"C(emp,Treatment('FT'))"}
s['u35']=s.age.isin(['18-24','25-34']).astype(int); s['corn']=(s.ident=='Cornish').astype(int)
reg={}
for y in ['F1','F2','F3','F4']:
    full=smf.ols(f"{y} ~ "+" + ".join(T.values()),s).fit(cov_type='HC3'); olsf=smf.ols(full.model.formula,s).fit()
    m1=smf.ols(f"{y} ~ {T['age']} + {T['inc']} + {T['emp']}",s).fit(); ft=olsf.compare_f_test(m1)
    r={'n':int(full.nobs),'R2':full.rsquared,'adjR2':full.rsquared_adj,'dR2':full.rsquared-m1.rsquared,'Fch':ft[0],'pch':ft[1]}
    for b in T:
        red=smf.ols(f"{y} ~ "+" + ".join(T[k] for k in T if k!=b),s).fit(); r['uniq_'+b]=olsf.rsquared-red.rsquared
        r['tot_'+b]=smf.ols(f"{y} ~ {T[b]}",s).fit().rsquared
        idx=[i for i,pn in enumerate(full.params.index) if pn.startswith(f"C({b},")]; Rmx=np.zeros((len(idx),len(full.params))); Rmx[range(len(idx)),idx]=1
        r['wald_'+b]=float(full.wald_test(Rmx,scalar=True).pvalue)
    u=smf.ols(f"{y} ~ {T['ident']}",s).fit(cov_type='HC3')
    ci=full.conf_int()
    r['coef']={k.split('[T.')[1][:-1] if '[T.' in k else k:[full.params[k],ci.loc[k,0],ci.loc[k,1],full.pvalues[k],k.split(',')[0][2:] if k!='Intercept' else 'int'] for k in full.params.index}
    r['unadj']={k.split('[T.')[1][:-1]:[u.params[k],u.conf_int().loc[k,0],u.conf_int().loc[k,1],u.pvalues[k]] for k in u.params.index if 'ident' in k}
    b2=smf.ols(f"{y} ~ u35 + {T['ident']} + {T['inc']} + {T['emp']}",s).fit(cov_type='HC3'); r['u35']=[b2.params['u35'],b2.conf_int().loc['u35',0],b2.conf_int().loc['u35',1],b2.pvalues['u35']]
    ix=smf.ols(f"{y} ~ corn*u35 + {T['inc']} + {T['emp']}",s).fit(cov_type='HC3'); r['ix']=[ix.params['corn:u35'],ix.pvalues['corn:u35']]
    r['strat']=[[int(a),int(c),float(g[y].mean()),int(len(g)),float(g[y].std()/np.sqrt(len(g)))] for (a,c),g in s.groupby(['u35','corn'])]
    reg[y]=r
R['reg']=reg; R['reg_n']=len(s)
# multilevel
ml={}; sm=s.dropna(subset=['dist','price']).copy()
for y in ['F1','F2','F3','F4']:
    m0=smf.mixedlm(f"{y} ~ 1",sm,groups=sm.dist).fit(reml=True); icc=m0.cov_re.iloc[0,0]/(m0.cov_re.iloc[0,0]+m0.scale)
    m=smf.mixedlm(f"{y} ~ price + "+" + ".join(T.values()),sm,groups=sm.dist).fit(reml=True); icc2=m.cov_re.iloc[0,0]/(m.cov_re.iloc[0,0]+m.scale)
    ci=m.conf_int().loc['price']; mu=smf.mixedlm(f"{y} ~ price",sm,groups=sm.dist).fit(reml=True)
    sc=sm.dropna(subset=['coast']); mc=smf.mixedlm(f"{y} ~ price + C(coast) + "+" + ".join(T.values()),sc,groups=sc.dist).fit(reml=True)
    rho=stats.spearmanr(sm.price,sm[y])
    ml[y]={'icc':icc,'icc_adj':icc2,'b':m.params['price'],'lo':ci[0],'hi':ci[1],'p':m.pvalues['price'],'bu':mu.params['price'],'pu':mu.pvalues['price'],'coast':mc.params['C(coast)[T.2.0]'],'pcoast':mc.pvalues['C(coast)[T.2.0]'],'rho':rho[0],'prho':rho[1]}
R['ml']=ml; R['ml_n']=[len(sm),int(sm.dist.nunique())]
# missing
comp=d[[f'q{i}' for i in range(1,14)]].notna().all(axis=1).astype(int)
R['miss']={v:float(stats.chi2_contingency(pd.crosstab(d[v],comp))[1]) for v in ['ident','age','inc','emp','coast']}
R['miss']['little']=[180.01,168,0.249]; R['miss']['q13only']=int(((d[[f'q{i}' for i in range(1,14)]].isna().sum(axis=1)==1)&d.q13.isna()).sum())
# reasons
pl=meta.variable_value_labels['Reasonforpositiveview']; nl=meta.variable_value_labels['Reasonfornegativeview']
R['reasons']={'pos':[[pl[k],int((df.Reasonforpositiveview==k).sum())] for k in sorted(pl)],'neg':[[nl[k],int((df.Reasonfornegativeview==k).sum())] for k in sorted(nl)]}
# district rows
rows=[]
for name,g in d.groupby('dist'):
    r={'name':name,'n':int(len(g)),'price':float(g.price.dropna().iloc[0]*1e5) if g.price.notna().any() else None,
       'coast':float(g.coast.mode().iloc[0]) if g.coast.notna().any() else None,
       'pc_cornish':float((g.ident=='Cornish').sum()/g.ident.notna().sum()*100) if g.ident.notna().any() else None,
       'pc_u35':float(g.age.isin(['18-24','25-34']).sum()/g.age.notna().sum()*100) if g.age.notna().any() else None,
       'pc_lowinc':float(g.inc.isin(['<16k','16-30k']).sum()/g.inc.notna().sum()*100) if g.inc.notna().any() else None}
    for F in ['F1','F2','F3','F4']: r[F]=float(g[F].mean()) if g[F].notna().any() else None; r[F+'_n']=int(g[F].notna().sum())
    for i in range(1,14): r[f'q{i}']=float(g[f'q{i}'].mean()) if g[f'q{i}'].notna().any() else None
    rows.append(r)
R['district_tau']={}
dd=pd.DataFrame(rows); dd5=dd[dd.n>=5]
for F in ['F1','F2','F3','F4']:
    t=stats.kendalltau(dd5.price,dd5[F]); R['district_tau'][F]=[t[0],t[1],len(dd5)]
# geometry and areas
AREAS=[['West Penwith','Penzance, St Just, Marazion',['TR17','TR18','TR19','TR20']],
['St Ives Bay','St Ives, Hayle',['TR26','TR27']],
['Helston and the Lizard','Helston, the Lizard',['TR12','TR13']],
['Camborne and Redruth','Camborne, Redruth, Pool',['TR14','TR15','TR16']],
['Falmouth and Penryn','Falmouth, Penryn',['TR10','TR11']],
['Truro and the Roseland','Truro, the Roseland',['TR1','TR2','TR3','TR4']],
['Newquay and St Agnes','Newquay, Perranporth, St Columb',['TR5','TR6','TR7','TR8','TR9']],
['St Austell and Fowey','St Austell, Fowey, Par',['PL23','PL24','PL25','PL26']],
['Bodmin and the Camel','Bodmin, Wadebridge, Padstow',['PL27','PL28','PL29','PL30','PL31']],
['North Cornwall','Bude, Launceston, Camelford',['EX23','PL15','PL32','PL33','PL34','PL35']],
['Liskeard and Looe','Liskeard, Looe, Lostwithiel',['PL13','PL14','PL22']],
['Saltash and the Tamar','Saltash, Torpoint, Callington',['PL10','PL11','PL12','PL17','PL18']]]

def tidy(g,tol=0.001,minarea=2e-6):
    from shapely.geometry import Polygon, MultiPolygon
    from shapely.geometry.polygon import orient as _o
    g=g.buffer(0).simplify(tol,preserve_topology=True)
    polys=[p for p in (g.geoms if hasattr(g,'geoms') else [g]) if p.geom_type=='Polygon']
    out=[]
    for p in polys:
        ext=[(round(x,4),round(y,4)) for x,y in p.exterior.coords]
        q=Polygon(ext,[[(round(x,4),round(y,4)) for x,y in r.coords] for r in p.interiors if Polygon(r).area>minarea]).buffer(0)
        for qq in (q.geoms if hasattr(q,'geoms') else [q]):
            if qq.geom_type=='Polygon' and qq.area>minarea: out.append(_o(qq,-1.0))
    m=MultiPolygon(out) if len(out)>1 else out[0]
    return json.loads(json.dumps(mapping(m)))

d2a={dd:a[0] for a in AREAS for dd in a[2]}
d['area']=d.dist.map(d2a)
CORN=set(d2a)
lad=json.load(open('/home/claude/geo2/eng_lad.json'))['features']
CW=[shape(f['geometry']).buffer(0) for f in lad if f['properties']['LAD13NM']=='Cornwall'][0]
bg=[]
for f in lad:
    nm=f['properties']['LAD13NM']
    if nm in ('Cornwall','Isles of Scilly'): continue
    g=shape(f['geometry']).buffer(0)
    if g.bounds[0]>-3.3 or g.bounds[1]>51.3: continue
    bg.append(tidy(g))
shp={}
for a in ['TR','PL','EX']:
    for f in json.load(open(f'/home/claude/geo/{a}.geojson'))['features']:
        nm=f['properties']['name']
        if nm in CORN: shp[nm]=shape(f['geometry']).buffer(0)
from shapely.ops import unary_union
from shapely.geometry import Polygon as _P
raw=[unary_union([shp[x] for x in ds if x in shp]).intersection(CW) for _,_,ds in AREAS]
left=CW.difference(unary_union(raw))
parts=list(left.geoms) if hasattr(left,'geoms') else [left]
for p in parts:
    if p.area<=0: continue
    k=max(range(len(raw)),key=lambda i: raw[i].buffer(0.002).intersection(p).area if raw[i].distance(p)<0.01 else -raw[i].distance(p))
    raw[k]=unary_union([raw[k],p])
print('coverage check: area sum',round(sum(g.area for g in raw)/CW.area,4))
geoms=[];drows=[]
dist_price=d.groupby('dist').price.first()
for (name,towns,ds),g in zip(AREAS,raw):
    g=g.buffer(0)
    if g.geom_type=='GeometryCollection': g=unary_union([x for x in g.geoms if x.area>0])
    geoms.append(tidy(g))
    G=d[d.area==name]; pr=[dist_price[x] for x in ds if x in dist_price and not np.isnan(dist_price[x])]
    r={'name':name,'towns':towns,'districts':ds,'n':int(len(G)),'nd':int(G.dist.nunique()),'price':float(np.mean(pr)*1e5) if pr else None,
       'pc_cornish':float((G.ident=='Cornish').sum()/G.ident.notna().sum()*100),'pc_u35':float(G.age.isin(['18-24','25-34']).sum()/G.age.notna().sum()*100),
       'pc_lowinc':float(G.inc.isin(['<16k','16-30k']).sum()/G.inc.notna().sum()*100),'pc_coast':float((G.coast==2).sum()/G.coast.notna().sum()*100)}
    for F in ['F1','F2','F3','F4']: r[F]=float(G[F].mean()); r[F+'_n']=int(G[F].notna().sum())
    drows.append(r)
R['n_dist']=int(d.dist.nunique())
def cl(o):
    if isinstance(o,dict): return {k:cl(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return [cl(v) for v in o]
    if isinstance(o,(np.floating,float)): return None if np.isnan(o) else round(float(o),4)
    if isinstance(o,np.integer): return int(o)
    return o
json.dump(cl({'R':R,'rows':drows,'geoms':geoms,'bg':bg}),open('/home/claude/atlas/data/atlas.json','w'),separators=(',',':'))
print([(r['name'],r['n'],r['F1'] and round(r['F1'],2)) for r in drows])
