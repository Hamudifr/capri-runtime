"""Ponder/prediction: while opponent thinks, precompute replies to their top moves."""
import capri_chess as c

def predict(moves, top_n=3, reply_ms=1000):
    """moves: UCI list, opponent to move. Returns {opp_move: (reply, score)}."""
    e = c.Engine()
    # opponent's most likely moves via MultiPV on their turn
    e.send('setoption name MultiPV value %d' % top_n)
    e.send('position startpos' + (' moves ' + ' '.join(moves) if moves else ''))
    e.send('go movetime 500')
    lines = []
    for line in e.p.stdout:
        if line.startswith('info') and ' pv ' in line:
            lines.append(line)
        if line.startswith('bestmove'):
            break
    e.send('setoption name MultiPV value 1')
    # Keep only the LAST line per multipv index: earlier lines are shallow
    # depths, so first-seen order is not the engine's final top-N ranking.
    by_idx = {}
    for line in lines:
        parts = line.split(' pv ')
        if len(parts) <= 1:
            continue
        toks = parts[0].split()
        idx = int(toks[toks.index('multipv') + 1]) if 'multipv' in toks else 1
        by_idx[idx] = parts[1].split()[0]
    cand = [by_idx[i] for i in sorted(by_idx)][:top_n]
    out = {}
    for opp in cand:
        b = c.book_move(moves + [opp])
        if b:
            out[opp] = (b, 'book')
        else:
            r = e.best_move(moves=moves + [opp], movetime_ms=reply_ms)
            out[opp] = (r['bestmove'], r.get('score'))
    e.close()
    return out

if __name__ == '__main__':
    import sys, time
    moves = sys.argv[1:]
    t = time.time()
    for opp, (reply, score) in predict(moves).items():
        print(f'if {opp} -> reply {reply} {score}')
    print(f'ponder time {time.time()-t:.1f}s (spent during opponent think, reply then instant)')
