import unittest
from capri_runtime.quantum_control import Skill,QuantumControl
def qc(**kw):
    return QuantumControl([
      Skill("capri-design",("design dashboard taste",),"design",800,depth="full"),
      Skill("capri-anti-slop-design",("design slop",),"design",400),
      Skill("capri-security-audit",("security audit trust",),"security",500,permissions=("read-code",)),
      Skill("capri-operations",("github pr merge",),"agent",900,depth="full",depends_on=("capri-security-audit",)),
      Skill("stale",("design",),"design",100,age_days=120),
    ],**kw)
class T(unittest.TestCase):
    def test_superposition_normalized(self):
        cs=qc().superposition("design dashboard"); self.assertAlmostEqual(sum(c.probability for c in cs),1.0,places=6)
        self.assertEqual(cs[0].skill.name,"capri-design")
    def test_decoherence_decays_stale(self):
        cs={c.skill.name:c for c in qc().superposition("design")}
        self.assertLess(cs["stale"].probability,cs["capri-design"].probability)
    def test_measure_budget_permission_entanglement(self):
        r=qc().measure("github pr merge security",budget_tokens=2000,granted_permissions=("read-code",))
        self.assertIn("capri-operations",r["selected"]); self.assertIn("capri-security-audit",r["selected"]); self.assertLessEqual(r["spent_tokens"],2000)
        r2=qc().measure("security audit",budget_tokens=2000)
        self.assertNotIn("capri-security-audit",r2["selected"]); self.assertIn(("capri-security-audit","permission"),r2["rejected"])
    def test_license_provenance_gate(self):
        with self.assertRaises(ValueError): QuantumControl([Skill("x",license="AGPL-3.0")])
        with self.assertRaises(ValueError): QuantumControl([Skill("x",provenance="")])
    def test_adapt_bounded(self):
        q=qc()
        for _ in range(10): q.adapt({"capri-design":True})
        self.assertEqual(q.feedback["capri-design"],1.0)
    def test_conflict_rejected(self):
        q=QuantumControl([Skill("a",("x y",),conflicts_with=("b",)),Skill("b",("x y",))])
        r=q.measure("x y"); self.assertEqual(len(r["selected"]),1)
if __name__=="__main__": unittest.main()
class T2(unittest.TestCase):
    def test_cluster_margin_pass(self):
        skills=[Skill(f"s{i}",("design dashboard taste ui",),"design",100) for i in range(4)]
        r=QuantumControl(skills).measure("design dashboard taste ui",budget_tokens=1000)
        self.assertGreaterEqual(len(r["selected"]),3)
    def test_synonym_stem_relevance(self):
        q=QuantumControl([Skill("capri-gamedev",("gamedev",)),Skill("x",("cooking",))])
        self.assertEqual(q.superposition("build a game")[0].skill.name,"capri-gamedev")
    def test_budget_aware_cap_relaxation(self):
        # 5 same-cluster skills, median cost 300: budget 600 -> capacity 2.0
        # (tight, old cap=2, margin floor rejects rel<0.45); budget 1500 ->
        # capacity 5.0, cap relaxes to max_skills, interference fades to 1.
        skills=[Skill(f"s{i}",("design dashboard taste ui",) if i<2 else ("design",),"design",300) for i in range(5)]
        q=QuantumControl(skills)
        tight=q.measure("design dashboard taste ui",budget_tokens=600)
        self.assertEqual(tight["cap_relaxation"],0.0); self.assertEqual(tight["cluster_cap_effective"],2)
        ample=q.measure("design dashboard taste ui",budget_tokens=1500)
        self.assertEqual(ample["cap_relaxation"],1.0); self.assertEqual(ample["cluster_cap_effective"],5)
        self.assertEqual(len(ample["selected"]),5)
        # opt-out restores budget-blind cap even at ample budget
        blind=q.measure("design dashboard taste ui",budget_tokens=1500,budget_aware_cap=False)
        self.assertEqual(blind["cap_relaxation"],0.0); self.assertLess(len(blind["selected"]),5)
    def test_relevance_desaturation(self):
        # v7: generic cluster word repeated across triggers must not tie
        # every sibling at rel=1.0; the distinctive token decides, order
        # above the old ceiling survives, and the opt-out restores the tie.
        skills=[Skill("capri-design-x",("design dashboard","design ui","design taste"),"design",300),
                Skill("capri-stitch-design",("design stitch",),"design",300),
                Skill("capri-design-y",("design visual","design slop","typography grids"),"design",300)]
        q=QuantumControl(skills)
        rel={s.name:q._relevance("design stitch screens",s) for s in skills}
        self.assertLess(max(rel.values()),1.0)
        self.assertEqual(max(rel,key=rel.get),"capri-stitch-design")
        self.assertEqual(len(set(rel.values())),3)  # no saturation tie
        old=QuantumControl(skills,desaturated_relevance=False)
        old_rel=[old._relevance("design stitch screens",s) for s in skills]
        self.assertEqual(old_rel.count(1.0),3)  # pre-v7: all tied at cap
    def test_denominator_saturation(self):
        # Broad-vocabulary skill (many triggers) must not be buried under
        # the floor by hits/total alone; narrow skills unchanged; opt-out
        # restores exact prior scoring; invalid cap rejected.
        broad=Skill("capri-broad",tuple(f"wort{i} begriff{i}" for i in range(30))+("zielwort",),"general",300)
        narrow=Skill("capri-narrow",("zielwort alpha beta",),"general",300)
        q=QuantumControl([broad,narrow])
        self.assertEqual(q.denominator_cap,8.0)  # reference breadth default
        rel_broad=q._relevance("zielwort",broad)
        uncapped=QuantumControl([broad,narrow],denominator_cap=None)
        self.assertGreater(rel_broad,uncapped._relevance("zielwort",broad))
        self.assertEqual(q._relevance("zielwort",narrow),uncapped._relevance("zielwort",narrow))
        with self.assertRaises(ValueError): QuantumControl([narrow],denominator_cap=0)
        with self.assertRaises(ValueError): QuantumControl([narrow],denominator_cap=float("nan"))
    def test_abstention_floor_and_cheap_prior(self):
        # v8: a weak generic match must abstain instead of filling budget,
        # the opt-out restores pre-v8 filler selection, and an ultra-cheap
        # polluter with equal relevance loses to a median-cost skill.
        skills=[Skill("capri-persona",("voice character capri persona tone style writing speaking acting roleplay identity",),"general",350),
                Skill("capri-design",("design dashboard taste",),"design",316)]
        q=QuantumControl(skills)
        r=q.measure("voice",budget_tokens=1000)  # single weak token match
        self.assertLess(r["top_relevance"],0.18); self.assertEqual(r["selected"],[]); self.assertTrue(r["abstained"])
        old=q.measure("voice",budget_tokens=1000,abstention_floor=False,evidence_gate=False)
        self.assertEqual(old["selected"],["capri-persona"])
        pair=[Skill("cheap",("design dashboard",),"design",120),
              Skill("median",("design dashboard",),"general",316),
              Skill("filler",("cooking recipes",),"general",316)]
        r2=QuantumControl(pair).measure("design dashboard",budget_tokens=316)
        self.assertEqual(r2["selected"],["median"])  # cheap prior, not leftover-fit
        r3=QuantumControl(pair).measure("design dashboard",budget_tokens=316,abstention_floor=False)
        self.assertEqual(r3["selected"],["cheap"])  # pre-v8: cost term wins
    def test_mode_validation_and_pareto(self):
        with self.assertRaises(ValueError): qc().measure("design",mode="bogus")
        r=qc().measure("design dashboard",budget_tokens=2000,mode="token"); self.assertEqual(r["mode"],"token")

class TestAdaptFeedback(unittest.TestCase):
    def qc(self):
        from capri_runtime.quantum_control import QuantumControl,Skill
        return QuantumControl([Skill("a",triggers=("alpha",)),Skill("b",triggers=("beta",))])
    def test_records_skip_unresolved(self):
        qc=self.qc(); fb,applied,skipped=qc.adapt_from_records([
            {"skills":["a"],"success":True},{"skills":["b"],"success":None},
            {"skills":["nope"],"success":True},{"skills":["a","b"],"success":False}])
        self.assertEqual((applied,skipped),(2,2)); self.assertAlmostEqual(fb["a"],0.0); self.assertAlmostEqual(fb["b"],-0.2)
    def test_feedback_roundtrip_and_bounds(self):
        qc=self.qc(); qc.adapt({"a":True}); s=qc.feedback_json()
        qc2=self.qc(); qc2.load_feedback_json(s); self.assertEqual(qc2.feedback,{"a":0.2})
        with self.assertRaises(ValueError): qc2.load_feedback_json('{"a":2}')
        with self.assertRaises(ValueError): qc2.load_feedback_json('{"zzz":0}')

class TestAdaptHardening(unittest.TestCase):
    def qc(self,**kw):
        return QuantumControl([Skill("a",triggers=("alpha",)),Skill("b",triggers=("beta",))],**kw)
    def test_adapt_atomic_on_unknown_or_non_bool(self):
        q=self.qc(); q.adapt({"a":True})
        with self.assertRaises(ValueError): q.adapt({"a":False,"zzz":True})
        self.assertEqual(q.feedback,{"a":0.2})  # nothing applied
        for bad in (1,0,"yes",None,0.5):
            with self.assertRaises(ValueError): q.adapt({"a":bad})
        self.assertEqual(q.feedback,{"a":0.2})
        with self.assertRaises(ValueError): q.adapt({})
        with self.assertRaises(ValueError): q.adapt([("a",True)])
    def test_constructor_feedback_validated(self):
        self.assertEqual(self.qc(feedback={"a":0.5}).feedback,{"a":0.5})
        for bad in ({"zzz":0.1},{"a":2},{"a":True},{"a":float("nan")},{"a":float("inf")},[("a",0.1)]):
            with self.assertRaises(ValueError): self.qc(feedback=bad)
        with self.assertRaises(ValueError): self.qc(half_life_days=0)
        with self.assertRaises(ValueError): self.qc(half_life_days=True)
    def test_task_id_idempotent_replay_and_conflict(self):
        q=self.qc()
        q.adapt({"a":True},task_id="t1"); q.adapt({"a":True},task_id="t1")
        self.assertEqual(q.feedback,{"a":0.2})
        with self.assertRaises(ValueError): q.adapt({"a":False},task_id="t1")
        self.assertEqual(q.feedback,{"a":0.2})
        with self.assertRaises(ValueError): q.adapt({"a":True},task_id="")
        with self.assertRaises(ValueError): q.adapt({"a":True},task_id=7)
    def test_records_atomic_and_non_bool_rejected(self):
        q=self.qc()
        with self.assertRaises(ValueError):
            q.adapt_from_records([{"skills":["a"],"success":True},
                                  {"skills":["b"],"success":"yes"}])
        self.assertEqual(q.feedback,{})  # batch applied nothing
        with self.assertRaises(ValueError):
            q.adapt_from_records([{"skills":"a","success":True}])
        with self.assertRaises(ValueError): q.adapt_from_records({"skills":["a"]})
    def test_records_task_id_replay_skipped(self):
        q=self.qc(); rec=[{"task_id":"eval-1","skills":["a","b"],"success":True}]
        fb,applied,skipped=q.adapt_from_records(rec)
        self.assertEqual((applied,skipped),(1,0))
        fb,applied,skipped=q.adapt_from_records(rec)  # journal re-import
        self.assertEqual((applied,skipped),(0,1)); self.assertEqual(fb,{"a":0.2,"b":0.2})
        with self.assertRaises(ValueError):
            q.adapt_from_records([{"task_id":"eval-1","skills":["a"],"success":False}])
    def test_records_per_skill_attribution_and_selected_alias(self):
        q=self.qc()
        fb,applied,skipped=q.adapt_from_records([
            {"task_id":"e1","skill_outcomes":{"a":True,"b":False,"ghost":True}},
            {"task_id":"e2","selected":["a"],"success":True}])
        self.assertEqual((applied,skipped),(2,0))
        self.assertAlmostEqual(fb["a"],0.4); self.assertAlmostEqual(fb["b"],-0.2)
        with self.assertRaises(ValueError):
            q.adapt_from_records([{"skill_outcomes":{"a":1}}])
    def test_load_feedback_rejects_bool_and_non_finite_atomically(self):
        q=self.qc(); q.adapt({"a":True})
        for bad in ('{"a":true}','{"a":NaN}','{"a":Infinity}','{"b":0.1,"zzz":0}'):
            with self.assertRaises(ValueError): q.load_feedback_json(bad)
            self.assertEqual(q.feedback,{"a":0.2})
    def test_skill_validation_hardened(self):
        for bad in (Skill("x",cost_tokens=True),Skill("x",cost_tokens=0),
                    Skill("x",prior=float("nan")),Skill("x",age_days=-1),
                    Skill("x",depth="deep"),Skill("x",triggers="alpha"),
                    Skill("  ")):
            with self.assertRaises(ValueError): QuantumControl([bad])
        with self.assertRaises(ValueError):
            QuantumControl.from_json('{"name":"x"}')
        with self.assertRaises(ValueError):
            QuantumControl.from_json('[{"name":"x","triggers":"alpha"}]')

class DepthTierTests(unittest.TestCase):
    def test_honest_tiers_accepted_and_ordered(self):
        from capri_runtime.quantum_control import QuantumControl, Skill
        skills=[Skill(f"s-{d}",triggers=("alpha",),depth=d) for d in ("router","workflow","full")]
        qc=QuantumControl(skills)
        amps={c.skill.name:c.amplitude for c in qc.superposition("alpha")}
        self.assertLess(amps["s-router"],amps["s-workflow"])
        self.assertLess(amps["s-workflow"],amps["s-full"])

class SoftDependencyTests(unittest.TestCase):
    def _qc(self,owner_cost=300,owner_perms=()):
        return QuantumControl([
          Skill("specialist",("thumbnail pops tiny",),"media",300,soft_depends_on=("owner",)),
          Skill("owner",("thumbnail image creation picture artwork generation media visual",),"media",owner_cost,permissions=owner_perms),
          Skill("noise",("cooking pasta dinner",),"food",300)])
    def test_soft_owner_admitted_below_floor(self):
        # owner relevance for the specialist task is below the abstention
        # floor, yet soft admission + boost selects it after specialist.
        r=self._qc().measure("thumbnail pops tiny",budget_tokens=1000)
        self.assertEqual(r["selected"][0],"specialist"); self.assertIn("owner",r["selected"])
        self.assertTrue(any("soft-admitted-by:specialist" in x for t in r["trace"] for x in t["reasons"]))
    def test_soft_never_forced_budget(self):
        # owner cannot fit: specialist still selected, no rejection of it.
        r=self._qc(owner_cost=900).measure("thumbnail pops tiny",budget_tokens=600)
        self.assertIn("specialist",r["selected"]); self.assertNotIn("owner",r["selected"])
    def test_soft_owner_permission_still_gated(self):
        r=self._qc(owner_perms=("gate",)).measure("thumbnail pops tiny",budget_tokens=1000)
        self.assertIn("specialist",r["selected"]); self.assertNotIn("owner",r["selected"])
        self.assertIn(("owner","permission"),r["rejected"])
    def test_soft_validation(self):
        with self.assertRaises(ValueError):
            QuantumControl([Skill("a",soft_depends_on=("missing",))])
        with self.assertRaises(ValueError):
            QuantumControl([Skill("a",soft_depends_on=("a",))])
        with self.assertRaises(ValueError):
            QuantumControl.from_json('[{"name":"a","soft_depends_on":"b"}]')
        q=QuantumControl.from_json('[{"name":"a","soft_depends_on":["b"]},{"name":"b"}]')
        self.assertEqual(q.skills["a"].soft_depends_on,("b",))

class EvidenceGateTests(unittest.TestCase):
    def _qc(self):
        return QuantumControl([
          Skill("capri-windows-task-manager",("windows","taskmanager","processes"),"general",120),
          Skill("capri-ffmpeg-video",("ffmpeg",),"design",294),
          Skill("noise",("cooking pasta dinner",),"food",300)])
    def test_single_generic_token_abstains(self):
        r=self._qc().measure("check my task list",budget_tokens=600)
        self.assertNotIn("capri-windows-task-manager",r["selected"])
    def test_two_evidence_tokens_select(self):
        r=self._qc().measure("windows task manager processes",budget_tokens=600)
        self.assertIn("capri-windows-task-manager",r["selected"])
    def test_exact_trigger_phrase_selects(self):
        r=self._qc().measure("cooking pasta dinner",budget_tokens=600)
        self.assertIn("noise",r["selected"])
    def test_distinctive_name_token_bypasses(self):
        r=self._qc().measure("windows",budget_tokens=600)
        self.assertIn("capri-windows-task-manager",r["selected"])
    def test_generic_single_word_no_bypass(self):
        qc=QuantumControl([Skill("capri-train-small-llm",("train",),"general",120)])
        r=qc.measure("train",budget_tokens=600)
        self.assertNotIn("capri-train-small-llm",r["selected"])
    def test_substring_trap_no_bypass(self):
        qc=QuantumControl([Skill("capri-windows-task-manager",("windows",),"general",120)])
        r=qc.measure("windowsill",budget_tokens=600)
        self.assertNotIn("capri-windows-task-manager",r["selected"])
    def test_brand_name_token_with_context_bypasses(self):
        qc=QuantumControl([Skill("capri-notion-architecture",("notion",),"general",350),
                           Skill("capri-design-critique",("design",),"general",350)])
        r=qc.measure("trag das bei notion ein",budget_tokens=600)
        self.assertIn("capri-notion-architecture",r["selected"])
    def test_brand_alone_and_generic_six_no_bypass(self):
        qc=QuantumControl([Skill("capri-notion-architecture",("notion",),"general",350),
                           Skill("capri-plugin-systems",("system",),"general",350)])
        self.assertNotIn("capri-notion-architecture",qc.measure("notion",budget_tokens=600)["selected"])
        self.assertNotIn("capri-plugin-systems",qc.measure("system ist wichtig",budget_tokens=600)["selected"])
    def test_brand_incidental_mention_no_bypass(self):
        qc=QuantumControl([Skill("capri-notion-architecture",("notion",),"general",350),
                           Skill("capri-design-critique",("design",),"general",350)])
        for q in ("ich mag notion als app","mein freund nutzt notion jeden tag",
                  "was haeltst du von notion"):
            self.assertNotIn("capri-notion-architecture",qc.measure(q,budget_tokens=600)["selected"])
        self.assertIn("capri-notion-architecture",
                      qc.measure("leg das in notion ab",budget_tokens=600)["selected"])
    def test_character_incidental_mention_no_evidence(self):
        qc=QuantumControl([Skill("capri-3d-character",
            ("charakter rotierbar","anime charaktermodell drehbar figur gojo"),"design",350)])
        for q in ("ich mag gojo als charakter","gojo ist ein starker charakter"):
            self.assertNotIn("capri-3d-character",qc.measure(q,budget_tokens=600)["selected"])
        self.assertIn("capri-3d-character",
                      qc.measure("gojo charakter rotierbar",budget_tokens=600)["selected"])
        qc_en=QuantumControl([Skill("capri-3d-character",
            ("character model","gojo character"),"design",350)])
        self.assertNotIn("capri-3d-character",
                         qc_en.measure("i love gojo as a character",budget_tokens=600)["selected"])
        self.assertIn("capri-3d-character",
                      qc_en.measure("gojo character model",budget_tokens=600)["selected"])
    def test_character_exact_trigger_incidental_no_bypass(self):
        qc=QuantumControl([Skill("capri-character-image",("character",),"design",350)])
        for q in ("i love this character so much","gojo is my favorite character"):
            self.assertNotIn("capri-character-image",qc.measure(q,budget_tokens=600)["selected"])
        self.assertIn("capri-character-image",
                      qc.measure("make a character portrait",budget_tokens=600)["selected"])
    def test_evidence_gate_opt_out(self):
        r=self._qc().measure("check my task list",budget_tokens=600,evidence_gate=False)
        self.assertIn("capri-windows-task-manager",r["selected"])
