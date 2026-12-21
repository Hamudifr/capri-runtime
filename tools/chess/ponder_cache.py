import json, sys
from predict import predict
moves=sys.argv[1:]
out=predict(moves, top_n=3, reply_ms=3000)
cache={'moves':moves,'replies':{k:{'reply':v[0],'score':str(v[1])} for k,v in out.items()}}
json.dump(cache, open('ponder_cache.json','w'))
for k,v in out.items(): print('ponder if',k,'->',v)
