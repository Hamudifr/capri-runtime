"""Hybrid quantum-adaptive Capri control plane (quantum-inspired, classical).

Honesty boundary: no quantum hardware, no speedup claim. The metaphor maps to
real control mechanisms:
- superposition: every candidate skill carries an amplitude before selection
- interference: overlap/conflict destructively interferes, dependency and
  complementarity constructively interfere
- entanglement: dependency edges force co-selection or explicit rejection
- decoherence: stale/unused skills decay unless revalidated
- measurement/collapse: greedy budget+permission constrained selection with trace
Goal is control/observability over many skills, not intelligence.
"""
from __future__ import annotations
import json, math, re, statistics
from dataclasses import dataclass, field

ALLOWED_LICENSES={"MIT","Apache-2.0","BSD-3-Clause","own","first-party"}
@dataclass(frozen=True)
class Skill:
    name:str; triggers:tuple[str,...]=(); cluster:str="general"; cost_tokens:int=400
    license:str="own"; provenance:str="first-party"; permissions:tuple[str,...]=()
    depends_on:tuple[str,...]=(); conflicts_with:tuple[str,...]=(); soft_depends_on:tuple[str,...]=(); prior:float=0.5
    age_days:float=0.0; depth:str="router"  # router|workflow|full (stub=legacy router)
    def validate(self):
        if not isinstance(self.name,str) or not self.name.strip(): raise ValueError("invalid skill name")
        if isinstance(self.cost_tokens,bool) or not isinstance(self.cost_tokens,int) or self.cost_tokens<=0: raise ValueError("cost_tokens must be a positive int")
        if self.license not in ALLOWED_LICENSES: raise ValueError(f"license gate: {self.name} {self.license}")
        if not isinstance(self.provenance,str) or not self.provenance: raise ValueError(f"provenance gate: {self.name}")
        if isinstance(self.prior,bool) or not isinstance(self.prior,(int,float)) or not math.isfinite(self.prior) or not 0<=self.prior<=1: raise ValueError("prior range")
        if isinstance(self.age_days,bool) or not isinstance(self.age_days,(int,float)) or not math.isfinite(self.age_days) or self.age_days<0: raise ValueError("age_days range")
        if self.depth not in ("stub","router","workflow","full"): raise ValueError("depth must be router|workflow|full")
        for field_name in ("triggers","permissions","depends_on","conflicts_with","soft_depends_on"):
            value=getattr(self,field_name)
            if isinstance(value,str) or not all(isinstance(x,str) and x for x in value): raise ValueError(f"{field_name} must be an iterable of non-empty strings")

@dataclass
class Candidate:
    skill:Skill; amplitude:float; relevance:float; interference:float=0.0; reasons:list[str]=field(default_factory=list)
    @property
    def probability(self): return self.amplitude**2

class QuantumControl:
    def __init__(self, skills, *, half_life_days=30.0, feedback=None, desaturated_relevance=True, denominator_cap=8.0):
        skills=tuple(skills)
        if isinstance(half_life_days,bool) or not isinstance(half_life_days,(int,float)) or not math.isfinite(half_life_days) or half_life_days<=0:
            raise ValueError("half_life_days must be a positive finite number")
        if denominator_cap is not None and (isinstance(denominator_cap,bool) or not isinstance(denominator_cap,(int,float)) or not math.isfinite(denominator_cap) or denominator_cap<=0):
            raise ValueError("denominator_cap must be None or a positive finite number")
        self.denominator_cap=None if denominator_cap is None else float(denominator_cap)
        self.skills={s.name:s for s in skills}
        if len(self.skills)!=len(skills): raise ValueError("duplicate skill")
        for s in skills:
            s.validate()
            for d in s.depends_on:
                if d not in self.skills: raise ValueError(f"missing dependency {d} for {s.name}")
            for c in s.conflicts_with:
                if c not in self.skills: raise ValueError(f"missing conflict target {c} for {s.name}")
            for d in s.soft_depends_on:
                if d==s.name: raise ValueError(f"self soft dependency {s.name}")
                if d not in self.skills: raise ValueError(f"missing soft dependency {d} for {s.name}")
        self.half_life=float(half_life_days)
        self.feedback=self._validate_feedback(feedback)  # name->[-1,1]
        self._adapted_tasks={}  # task_id -> outcome fingerprint (idempotency)
        self.trace=[]
        self.desaturated_relevance=desaturated_relevance
        self._token_cache={}; self._trigger_union={}; self._name_tokens={}; df={}
        for sk in skills:
            union=set()
            for t in sk.triggers: union|=self._tokens(t)
            self._trigger_union[sk.name]=union
            self._name_tokens[sk.name]={self._stem(x) for x in sk.name.replace("capri-","").replace("_","-").split("-")}
            for tok in union|self._name_tokens[sk.name]: df[tok]=df.get(tok,0)+1
        self._df=df
    def _validate_feedback(self,feedback):
        if feedback is None: return {}
        if not isinstance(feedback,dict): raise ValueError("feedback must be an object")
        out={}
        for k,v in feedback.items():
            if k not in self.skills: raise ValueError(f"unknown skill {k}")
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not -1.0<=float(v)<=1.0:
                raise ValueError("feedback values must be finite numbers in [-1,1]")
            out[k]=float(v)
        return out
    @staticmethod
    def _validate_task_id(task_id):
        if task_id is None: return None
        if not isinstance(task_id,str) or not task_id.strip() or len(task_id)>200:
            raise ValueError("task_id must be a non-empty string of at most 200 chars")
        return task_id
    # v2: stemming + synonym expansion (richer triggers without registry bloat)
    _SYN={"compress":"compression shrink summarize truncate","diagram":"diagramming architecture flowchart graph visualize","game":"gamedev phaser godot unity pygame play","memory":"remember recall session context learning","security":"audit vulnerability threat trust","design":"dashboard ui ux taste slop visual","agent":"agents fleet swarm orchestration","skill":"skills workflow","token":"tokens budget context cost","code":"codebase engineering software","test":"testing qa verify evaluation benchmark","research":"recent search investigate","video":"ffmpeg motion film animation","bug":"bugs diagnose hunting defect","review":"critique audit qa","build":"builder building create","minimal":"yagni lazy simple","spec":"specification driven plan","human":"humanizer writing voice natural","teach":"tutor socratic learning explain","remote":"control plane sessions approvals","parallel":"fleet swarm worktrees","mcp":"connector server tools","gemini":"embeddings rag live api","reverse":"binary decompile analysis","production":"deploy reliability engineering","harness":"optimization context memory","discord":"chat server general","persona":"voice character capri","operations":"github pr merge ledger protocol"}
    @staticmethod
    def _stem(w):
        for suf in ("ing","edly","ed","es","s"):
            if len(w)>4 and w.endswith(suf): return w[:-len(suf)]
        return w
    def _tokens(self,text):
        cached=self._token_cache.get(text)
        if cached is not None: return cached
        out=set()
        for w in re.findall(r"[a-z0-9]+",text.lower()):
            out.add(self._stem(w))
            for syn in self._SYN.get(w,"").split(): out.add(self._stem(syn))
        self._token_cache[text]=out
        return out
    def _relevance(self,task,skill):
        """Relevance in [0,1).

        Pre-v7 defect (saturation): hits were counted per trigger, so a
        generic cluster word synonym-expanded into every sibling's triggers
        (design -> dashboard/ui/ux/taste/slop/visual) was counted again and
        again, every name token earned the same flat bonus, and min(1.0, raw)
        then erased the ordering raw still carried (1.91 vs 1.42 vs 1.19 all
        became 1.0; 7 design skills tied, cheap polluters won on cost).
        v7, one mechanism: count each distinct trigger token once (union),
        weight tokens by rarity 1/sqrt(df) over the expanded registry
        vocabulary (name bonus scaled so a df=3 token counts as one hit),
        and squash with 1-exp(-raw) instead of the hard cap so order above
        the old ceiling survives. desaturated_relevance=False = pre-v7."""
        words=self._tokens(task)
        if not self.desaturated_relevance:
            hits=0.0; total=0
            for t in skill.triggers:
                tw=self._tokens(t); total+=max(1,len(tw)); hits+=len(words&tw)
                if t.lower() in task.lower(): hits+=1.0  # exact phrase bonus
            name_hits=len(words & self._name_tokens[skill.name])
            if not skill.triggers and not name_hits: return 0.0
            return min(1.0,(hits/max(1,total))*1.4 + name_hits*0.22)
        def weight(tok): return 1.0/math.sqrt(self._df.get(tok,1))
        union=self._trigger_union[skill.name]
        hits=sum(weight(tok) for tok in words&union)
        total=sum(weight(tok) for tok in union)
        for t in skill.triggers:
            if t.lower() in task.lower():  # exact phrase bonus, rarity-weighted
                hits+=weight(self._stem(t.split()[0])) if t.split() else 1.0
        name_toks=words & self._name_tokens[skill.name]
        if not skill.triggers and not name_toks: return 0.0
        name_hits=sum(weight(tok) for tok in name_toks)/(1.0/math.sqrt(3))
        # Denominator saturation: hits/total punishes vocabulary breadth --
        # a skill with German+stemmed triggers (rarity-weighted total ~20-38
        # vs ~7 median English-only) sits under the abstention floor even
        # when ranked first. Soft-cap only the excess above the reference
        # breadth: eff = cap + (cap/3)*tanh((total-cap)/(cap/3)), asymptote
        # cap*4/3. Default cap 8 = English-only registry median total
        # (7.46) rounded up: the reference breadth itself, so a broad
        # German+stemmed registry is scored against English breadth, not
        # 1.6x it (cap 12 left EN recall diluted 0.928->0.902; cap 8
        # restored 0.931 exposed / fresh-held-out EN >= old, DE 1.000).
        # Totals at/below cap are unchanged. denominator_cap=None disables.
        eff_total=total
        if self.denominator_cap is not None and total>self.denominator_cap:
            span=self.denominator_cap/3.0
            eff_total=self.denominator_cap+span*math.tanh((total-self.denominator_cap)/span)
        raw=(hits/max(1e-9,eff_total))*1.4 + name_hits*0.22
        return 1.0-math.exp(-raw)
    def superposition(self,task):
        # v2: NO global interference here (v1 demoted correct skills before
        # selection). Interference is applied in measure() only vs selected.
        cands=[]
        for s in self.skills.values():
            rel=self._relevance(task,s)
            decoh=0.5**(s.age_days/self.half_life) if self.half_life>0 else 1.0
            fb=1.0+0.5*self.feedback.get(s.name,0.0)
            depth={"full":1.05,"workflow":1.0,"router":0.97,"stub":0.97}[s.depth]
            amp=math.sqrt(max(0.0,rel))*(0.75+0.25*s.prior)*decoh*fb*depth
            cands.append(Candidate(s,amp,rel,reasons=[f"rel={rel:.2f}",f"decoherence={decoh:.2f}",f"feedback={fb:.2f}",f"depth={s.depth}"]))
        norm=math.sqrt(sum(c.probability for c in cands)) or 1.0
        for c in cands: c.amplitude/=norm
        return sorted(cands,key=lambda c:-c.probability)
    def measure(self,task,*,budget_tokens=4000,granted_permissions=(),max_skills=5,max_per_cluster=2,mode="balanced",min_relevance=0.05,budget_aware_cap=True,abstention_floor=True,evidence_gate=True):
        """mode: quality|balanced|token — token/quality Pareto knob.
        Interference only vs already-selected; cluster cap by relevance
        margin (strong same-cluster skills are not dropped by a hard cap).

        Abstention floor + cheap-polluter prior (v8, one defect): measure()
        used to fill any remaining budget with every skill at relevance
        >=0.05, so no-skill tasks spuriously selected (HELD5 negatives top
        relevance 0.095/0.157) and leftover budget was spent on the only
        skills cheap enough to fit it — ultra-cheap outliers (120-145
        tokens vs median 316), whose small trigger union also inflates
        hits/total relevance. Fix: effective floor =
        max(min_relevance, 0.18, 0.40*top_relevance*scale) with
        scale=min(1, max_per_cluster/capacity) relaxing the relative part
        as budget grows (absolute 0.18 never relaxes: abstention is
        budget-independent), and selection score shrunk by a cheap prior
        (min(1, cost/median_cost))**0.25 so a cheap skill must win on
        relevance, not on fitting leftover budget. Parameters chosen on
        tuning-exposed HELD4/HELD5/ALL90 only; frozen HELD6 (first/only
        evaluation) tied flat_new exactly — floor precision/cost win
        (+.039/+.042/+.068 prec, -34/-89/-173 cost vs pre-v8), quantum
        machinery still unproven. abstention_floor=False restores exact
        pre-v8 selection.

        Evidence gate: one generic token (task/train/window/local) could
        clear the floor via name-token bonus + trigger union and select a
        skill on a single ambiguous word. Pool admission therefore needs
        at least two distinct matched evidence tokens (task tokens in the
        trigger union or name tokens) or an exact trigger phrase in the
        task. Soft-dependency admission is unchanged. Fresh held-out
        (36q, frozen first): recall 0.569->0.708, precision 0.597->0.736
        @600; exposed sets recall unchanged, precision up.
        Exact-trigger bypass is restricted: multiword triggers, or a
        distinctive single-word skill-name token (length>=7), word-boundary
        matched; generic short single words never bypass alone and
        substring traps do not fire. Fresh held-out2 (24q, frozen first):
        recall 0.750->0.875, precision 0.729->0.854 @600.
        evidence_gate=False restores exact pre-gate pool admission."""
        lam={"quality":0.0,"balanced":0.15,"token":0.45}.get(mode)
        if lam is None: raise ValueError(f"unknown mode {mode}")
        median_cost=statistics.median(x.cost_tokens for x in self.skills.values())
        capacity=budget_tokens/median_cost if median_cost else 0.0
        relax=max(0.0,min(1.0,capacity-max_per_cluster)) if budget_aware_cap else 0.0
        cap_effective=max_per_cluster+round(relax*max(0,max_skills-max_per_cluster))
        interference=0.88**(1.0-relax)
        granted=set(granted_permissions); selected=[]; spent=0; rejected=[]
        cands=[c for c in self.superposition(task) if c.probability>0]
        top_relevance=max((c.relevance for c in cands),default=0.0)
        if abstention_floor:
            scale=min(1.0,max_per_cluster/capacity) if capacity>0 else 1.0
            floor=max(min_relevance,0.18,0.40*top_relevance*scale)
        else:
            floor=min_relevance
        if evidence_gate:
            words=self._tokens(task)
            def has_evidence(c):
                matched=words&(self._trigger_union[c.skill.name]|self._name_tokens[c.skill.name])
                raw={self._stem(w) for w in re.findall(r"[a-z0-9]+",task.lower())}
                cues={"trag","eintragen","anlegen","leg","ablegen","speicher","speichern","schreib","schreiben","aktualisieren","sortieren","oeffne","oeffnen","starten","deploy","verbinden","pruef","pruefen","schau","check","checken","generieren","frag","fragen","einrichten","bau","einbauen","extrahieren","mach","machen","umwandeln","konvertier","konvertieren","schneide","schneiden","kuerzen","nutz","nutzen","verwenden","erstellen","loeschen","aendern","such","suchen","lesen","laden","hochladen","veroeffentlichen","pausieren","konfigurieren","installieren","reparieren","fix","seite","datenbank","eintrag","projekt","build","domain","deployment","api","schluessel","key","bot","tonspur","video","format","clip","datei","file","page","database","entry","project","status","kosten","embedding","suche","search","zusammenfassung","write","save","update","sort","open","start","connect","generate","ask","setup","extract","make","convert","cut","trim","use","create","delete","change","read","upload","publish","pause","configure","install","add","put","store","record","log"}
                # Incidental-mention cue (character): the generic nouns
                # charakter/character are weak evidence -- "ich mag gojo
                # als charakter" matched {gojo, charakter} and cleared
                # the floor although it is an opinion, not a task. Weak
                # nouns count toward the >=2 evidence requirement only
                # with a task cue (brand cue lexicon above, or a
                # character-task object below). Exact multiword trigger
                # phrases still bypass unchanged; relevance unchanged.
                # Fresh held-out (32q, frozen first): recall 0.765
                # unchanged, precision 0.406->0.591 @1000, negative
                # abstention 4/15->11/15; exposed sets recall unchanged,
                # negatives improve or equal. Weak nouns as exact
                # single-word triggers likewise bypass only with a task
                # cue (own-prompt7): EN incidental mentions selected
                # character-image via the exact 'character' bypass.
                weak={"charakter","character"}
                char_cues=cues|{"3d","rotierbar","drehbar","drehen","viewer","modell","model","figur","figure","webgl","toon","shading","vrm","blender","rigging","animieren","render","rendern","anzeigen","darstellen","pose"}
                effective=matched if (raw & char_cues) else matched-weak
                def exact_trigger(t):
                    # Bypass only for a multiword trigger, or a distinctive
                    # single-word trigger that is a skill-name token of
                    # length>=7 (character/discord/blender/windows).
                    # Generic short words (train/task/when/local/prompt)
                    # count as one evidence token, never a bypass alone;
                    # word boundaries close substring traps (training,
                    # multitasking, discordant, windowsill).
                    tl=t.lower()
                    if not re.search(r"\b"+re.escape(tl)+r"\b",task.lower()): return False
                    if len(t.split())>=2: return True
                    if tl in weak and not (raw & char_cues): return False
                    stem=self._stem(tl)
                    if stem not in self._name_tokens[c.skill.name]: return False
                    if len(t)>=7: return True
                    # Brand-context: a 6-char name token bypasses only with
                    # a task-context cue (below), when it is unique across
                    # registry name tokens and not a generic word
                    # (notion/vercel/gemini/ffmpeg yes; design/memory/
                    # visual/system/router/plugin/motion no). Brand alone
                    # and substring traps still abstain. Fresh held-out
                    # (24q, frozen first): recall 0.583->0.917, precision
                    # 0.350->0.440 @1000; one incidental-mention negative
                    # regressed (negatives abstain 8/12->7/12), recorded.
                    generic={"design","visual","memory","engine","skills","review","native","global","images","motion","plugin","recent","photos","driven","method","router","system","webapp","stitch"}
                    # Task-context cue required, not merely >=2 tokens:
                    # incidental mentions ("ich mag notion als app") must
                    # not select. Cue = DE/EN action verb (imperative/
                    # infinitive forms; third-person "nutzt" excluded) or
                    # task object. Fresh held-out (32q, frozen first):
                    # recall 0.875 unchanged, negative abstention
                    # 4/16->12/16, precision up; exposed sets unchanged.
                    return (len(t)==6 and tl not in generic and bool(raw & cues)
                            and sum(1 for toks in self._name_tokens.values() if stem in toks)==1)
                exact=any(exact_trigger(t) for t in c.skill.triggers if t)
                return len(effective)>=2 or exact
            pool=[c for c in cands if c.relevance>=floor and has_evidence(c)]
        else:
            pool=[c for c in cands if c.relevance>=floor]
        by_name={c.skill.name:c for c in cands}
        def admit_soft(skill):
            # Soft dependency admission: a selected specialist admits its
            # owner/router to the pool at relevance>=min_relevance (below
            # the abstention floor is ok). Admission is not selection: the
            # owner still faces own permissions/conflicts/cluster/budget,
            # and the specialist is never rejected if the owner cannot fit.
            for d in skill.soft_depends_on:
                c=by_name.get(d)
                if c is None or c.relevance<min_relevance: continue
                if d in {x.skill.name for x in selected+pool}: continue
                if d in {n for n,_ in rejected}: continue
                c.reasons.append(f"soft-admitted-by:{skill.name}"); pool.append(c)
        while pool and len(selected)<max_skills:
            def score(c):
                s=c.skill; f=1.0
                for x in selected:
                    if x.skill.name in s.depends_on or s.name in x.skill.depends_on: f*=1.20
                    elif s.name in x.skill.soft_depends_on: f*=1.20  # soft dep: boost only, never forced
                    elif x.skill.cluster==s.cluster and s.cluster!="general": f*=interference
                cheap=(min(1.0,s.cost_tokens/median_cost)**0.25) if abstention_floor and median_cost else 1.0
                return c.probability*f*cheap/(1.0+lam*s.cost_tokens/400.0)
            pool.sort(key=lambda c:-score(c)); c=pool.pop(0); s=c.skill
            same=[x for x in selected if x.skill.cluster==s.cluster]
            if len(same)>=cap_effective:
                best=max(x.relevance for x in same)
                if not (len(same)<4 and c.relevance>=max(0.45,0.75*best)):
                    rejected.append((s.name,"cluster-cap")); continue
                c.reasons.append("cluster-margin-pass")
            if not set(s.permissions)<=granted: rejected.append((s.name,"permission")); continue
            if any(x.skill.name in s.conflicts_with or s.name in x.skill.conflicts_with for x in selected):
                rejected.append((s.name,"conflict")); continue
            deps=[self.skills[d] for d in s.depends_on if d not in {x.skill.name for x in selected}]
            if any(not set(d.permissions)<=granted for d in deps):
                rejected.append((s.name,"dependency-permission")); continue
            cost=s.cost_tokens+sum(d.cost_tokens for d in deps)
            if spent+cost>budget_tokens: rejected.append((s.name,"budget")); continue
            for d in deps: selected.append(Candidate(d,0,0,reasons=[f"entangled-by:{s.name}"])); spent+=d.cost_tokens
            c.reasons.append(f"mode={mode}"); selected.append(c); spent+=s.cost_tokens
            admit_soft(s)
        result={"task":task,"selected":[c.skill.name for c in selected],"spent_tokens":spent,
                "budget_tokens":budget_tokens,"mode":mode,"rejected":rejected,"cluster_cap_effective":cap_effective,"cap_relaxation":round(relax,3),"budget_capacity":round(capacity,3),"relevance_floor":round(floor,4),"top_relevance":round(top_relevance,4),"abstained":not selected,
                "trace":[{"skill":c.skill.name,"p":round(c.probability,4),"reasons":c.reasons} for c in selected]}
        self.trace.append(result); return result
    def adapt(self,outcomes,*,task_id=None):
        """outcomes: name->success bool; bounded feedback, never invented.

        Atomic: every entry is validated before any feedback changes, so a
        poisoned batch (unknown skill, non-bool outcome) applies nothing.
        With task_id, replaying the same outcome set is an idempotent
        no-op; reusing the id for different outcomes is an error.
        """
        task_id=self._validate_task_id(task_id)
        if not isinstance(outcomes,dict) or not outcomes:
            raise ValueError("outcomes must be a non-empty object")
        for name,ok in outcomes.items():
            if name not in self.skills: raise ValueError(f"unknown skill {name}")
            if not isinstance(ok,bool): raise ValueError(f"outcome for {name} must be a bool")
        fingerprint=frozenset(outcomes.items())
        if task_id is not None:
            seen=self._adapted_tasks.get(task_id)
            if seen is not None:
                if seen!=fingerprint: raise ValueError(f"task_id {task_id} already adapted with different outcomes")
                return dict(self.feedback)
        updated=dict(self.feedback)
        for name,ok in outcomes.items():
            updated[name]=max(-1.0,min(1.0,updated.get(name,0.0)+(0.2 if ok else -0.2)))
        self.feedback=updated
        if task_id is not None: self._adapted_tasks[task_id]=fingerprint
        return dict(self.feedback)
    @classmethod
    def from_json(cls,text,**kw):
        raw=json.loads(text)
        if not isinstance(raw,list): raise ValueError("skill registry must be a list")
        skills=[]
        for r in raw:
            if not isinstance(r,dict): raise ValueError("skill entries must be objects")
            r=dict(r)
            for k in ("triggers","permissions","depends_on","conflicts_with","soft_depends_on"):
                if k in r:
                    if not isinstance(r[k],list) or not all(isinstance(x,str) for x in r[k]):
                        raise ValueError(f"{k} must be a list of strings")
                    r[k]=tuple(r[k])
            skills.append(Skill(**r))
        return cls(skills,**kw)

    def adapt_from_records(self,records):
        """Real eval outcomes only. Returns (feedback, applied, skipped).

        Record shape: {'skills'|'selected'|'selected_skills': [names],
        'success': bool|None, 'task_id': optional str,
        'skill_outcomes': optional {name: bool} per-skill attribution
        overriding the record-level success for those skills}.
        Unresolved (success None, no skill_outcomes) and records naming no
        known skill are skipped and counted, never invented. The whole
        batch is validated before anything is applied (atomic): a
        non-bool success, malformed skills, or a task_id reused with
        different outcomes raises and changes nothing. Replaying a
        task_id with identical outcomes is skipped (idempotent), so
        re-importing an eval journal cannot double-count feedback.
        """
        if isinstance(records,(str,bytes,dict)): raise ValueError("records must be an iterable of objects")
        plan=[]; skipped=0; batch_tasks={}
        for r in records:
            if not isinstance(r,dict): raise ValueError("eval records must be objects")
            task_id=self._validate_task_id(r.get("task_id"))
            per_skill=r.get("skill_outcomes")
            if per_skill is not None:
                if not isinstance(per_skill,dict) or not per_skill: raise ValueError("skill_outcomes must be a non-empty object")
                for name,ok in per_skill.items():
                    if not isinstance(ok,bool): raise ValueError(f"skill_outcomes[{name}] must be a bool")
                outcomes={n:ok for n,ok in per_skill.items() if n in self.skills}
                if not outcomes: skipped+=1; continue
            else:
                ok=r.get("success")
                if ok is None: skipped+=1; continue
                if not isinstance(ok,bool): raise ValueError("success must be a bool or None")
                names=None
                for key in ("skills","selected","selected_skills"):
                    if key in r: names=r[key]; break
                if names is None: names=()
                if isinstance(names,(str,bytes)) or not all(isinstance(n,str) for n in names):
                    raise ValueError("skills must be an iterable of strings")
                outcomes={n:ok for n in dict.fromkeys(names) if n in self.skills}
                if not outcomes: skipped+=1; continue
            fingerprint=frozenset(outcomes.items())
            if task_id is not None:
                seen=self._adapted_tasks.get(task_id,batch_tasks.get(task_id))
                if seen is not None:
                    if seen!=fingerprint: raise ValueError(f"task_id {task_id} already adapted with different outcomes")
                    skipped+=1; continue
                batch_tasks[task_id]=fingerprint
            plan.append((task_id,outcomes))
        for task_id,outcomes in plan:
            self.adapt(outcomes,task_id=task_id)
        return dict(self.feedback),len(plan),skipped
    def feedback_json(self):
        return json.dumps(self.feedback,sort_keys=True)
    def load_feedback_json(self,text):
        def _reject_constant(value): raise ValueError(f"non-finite feedback value {value}")
        raw=json.loads(text,parse_constant=_reject_constant)
        # validated as a whole before assignment: a bad payload changes nothing
        self.feedback=self._validate_feedback(raw)
        return dict(self.feedback)
