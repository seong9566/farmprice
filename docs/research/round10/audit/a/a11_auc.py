import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
w='/home/user/w/'; cut=pd.read_csv(w+'r8/spike_cut.csv',index_col=0).cut; h=pd.read_csv(w+'r10/head10_spike.csv'); N={'d7':'D7','d30':'D30','m1':'NM'}
o=pd.read_parquet(w+'r9/spike9.parquet',columns=['key','date','target','p_up','p_dn']).rename(columns={'p_up':'o_up','p_dn':'o_dn'}); R=[]
for t in N:
    d=pd.read_parquet(w+f'r10/risk/{t}.parquet').merge(o,on=['key','date','target'],how='left').dropna(subset=['y'])
    d['block']=((d.date+pd.Timedelta(days=int(t[1:]))).dt.to_period('M') if t[0]=='d' else d.date.dt.to_period('M')+1).astype(str); d=d[d.block.between('2022-01','2026-11')]; c=d.key.map(cut)
    d['up'],d['dn']=np.expm1(d.y)>c,np.expm1(d.y)<-c
    for k,g in d.groupby('key'):
        for s in('up','dn'):
            if g[s].nunique()<2: continue
            j=g[f'o_{s}'].notna(); 
            R.append((k,N[t],s,roc_auc_score(g[s],g['p_'+s]),roc_auc_score(g[s][j],g['p_'+s][j]) if g[s][j].nunique()>1 else np.nan,roc_auc_score(g[s][j],g['o_'+s][j]) if g[s][j].nunique()>1 else np.nan,j.mean(), g.block[g[s]].nunique()))
x=pd.DataFrame(R,columns='key target side auc_all auc_same auc9 share ev'.split()); z=x.merge(h,on=['key','target','side'],suffixes=('','_h')); print(len(h),len(z),'AUC 차',(z.auc_all-z.auc).abs().max(),'9차 AUC 차',(z.auc9-z.auc_r9).abs().max(),'9차 값 있는 몫 최소',z.share.min())
print(z.groupby(['target','side'])[['auc_all','auc_same','auc9','skill','precision_pct','recall_pct']].median().round(3)); print('AUC>=.85',z.groupby(['target','side']).auc_all.apply(lambda s:(s>=.85).sum()).to_dict(),'사건 달<10인 칸의 AUC 중앙/개수',z[z.ev<10].auc_all.median(),(z.ev<10).sum())
