from response import operator
import sys
if __name__=='__main__':
    for o,q in ([(40,96),(56,128),(64,144)] if '--high' in sys.argv else [(20,44),(28,64)]):
        s,m,ms,cost=operator(o,q);print(cost,flush=True);del s,m,ms
