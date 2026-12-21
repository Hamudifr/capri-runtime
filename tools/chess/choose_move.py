import sys, capri_chess as c
moves=sys.argv[1:]
b=c.book_move(moves)
if b:
    print(b,'book',c.opening_name(moves) or '')
else:
    e=c.Engine(); r=e.best_move(moves=moves,movetime_ms=int(__import__('os').environ.get('CAPRI_MOVE_MS','1000'))); e.close()
    print(r['bestmove'],'engine',r.get('score'),'depth',r.get('depth'))
