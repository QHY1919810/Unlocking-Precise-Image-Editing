from guide import *
def prepare(g):
 global G
 G=g
 return 26,state(g,26)['after']
def act(n,z,v,x0,naive,log):
 if n==28:return naive
 d=G['D'];g=G
 q,src,m,layers=anchor(g,x0)
 goal=target(src,g['ref'])
 g['write'](d/'align2.png',src)
 q,log['fit']=optimize(g,q,goal,layers)
 record(g,q,'D2_goal')
 return naive+(1-g['sig'][n])*(q-x0)
