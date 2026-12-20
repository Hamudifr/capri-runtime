import sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]/"scripts"))
from evolution_tools import *

class T(unittest.TestCase):
 def test_bounded_promote(self):
  p=EditProposal("s","x",500,1,{"pass_rate":.8},{"pass_rate":.9},True,0)
  self.assertEqual(p.decision()[0],"promote")
 def test_bounded_hold_large_regression(self):
  p=EditProposal("s","x",5000,9,{"pass_rate":.8},{"pass_rate":.7},False,2)
  d,e=p.decision(); self.assertEqual(d,"hold"); self.assertGreaterEqual(len(e),4)
 def test_bitemporal_supersede_preserves(self):
  with tempfile.TemporaryDirectory() as d:
   s=ClaimStore(Path(d)/"c.jsonl")
   s.append(Claim("a","main x","gh","2026-12-19T10:00:00Z","2026-12-19T10:01:00Z"))
   s.supersede("a",Claim("b","main y","gh","2026-12-19T11:00:00Z","2026-12-19T11:01:00Z"),"2026-12-19T11:00:00Z")
   cs=s.load(); self.assertEqual(len(cs),2)
   self.assertTrue(cs[0].active_at("2026-12-19T10:30:00Z"))
   self.assertFalse(cs[0].active_at("2026-12-19T11:30:00Z"))
   self.assertEqual(cs[0].superseded_by,"b")
 def test_fitness_wilson_tokens(self):
  with tempfile.TemporaryDirectory() as d:
   s=FitnessStore(Path(d)/"f.json")
   for _ in range(9): s.record("capri-evolution",True,100,True)
   s.record("capri-evolution",False,100,False)
   r=s.report()["capri-evolution"]
   self.assertEqual(r["uses"],10); self.assertEqual(r["tokens_per_success"],1000/9)
   self.assertIn(r["tier"],("proven","mixed"))
 def test_fitness_unproven(self):
  self.assertEqual(Fitness("x").tier(),"unproven")
  self.assertIsNone(Fitness("x").tokens_per_success)
 def test_fitness_tokens_null(self):
  # fitness.json stores tokens:null (unknown) — loading then recording must not crash,
  # and the total must stay unknown rather than silently undercounting.
  f=Fitness("x",uses=1,successes=1,tokens=None); f.record(True,100)
  self.assertIsNone(f.tokens); self.assertIsNone(f.tokens_per_success)
  g=Fitness("y"); g.record(True,tokens=None); self.assertIsNone(g.tokens)
  h=Fitness("z"); h.record(True,100); h.record(True,50)
  self.assertEqual(h.tokens,150); self.assertEqual(h.tokens_per_success,75.0)
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/"f.json"; p.write_text('{"s":{"skill":"s","uses":1,"successes":1,"failures":0,"tokens":null,"verdicts":0,"positive_verdicts":0}}')
   r=FitnessStore(p).record("s",True,100); self.assertIsNone(r.tokens)
if __name__=="__main__": unittest.main()
