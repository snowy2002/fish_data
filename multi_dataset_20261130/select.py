from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parent
f=pd.read_csv(r/'search.csv')
w=f.sort_values(['gain','p_cert_Q','C0'],ascending=[False,False,True]).groupby(['id','version']).head(1)
w[w.gain>0].to_csv(r/'winners.csv',index=False)
