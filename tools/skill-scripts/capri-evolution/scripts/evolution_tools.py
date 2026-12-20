#!/usr/bin/env python3
"""Bounded-edit lifecycle, bi-temporal claims, skill fitness (stdlib only).

Patterns adapted own words: SkillOpt MIT bounded edits/held-out gate,
Graphiti Apache-2.0 bi-temporal invalidate-not-delete, Voyager fitness.
No code copied.
"""
from __future__ import annotations
import json, math
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

def _ts(s):
    return datetime.fromisoformat(s.replace("Z","+00:00")) if s else None

@dataclass
class EditProposal:
    skill: str; summary: str; diff_chars: int; files: int = 1
    baseline: dict = field(default_factory=dict); candidate: dict = field(default_factory=dict)
    heldout_pass: bool = False; regressions: int = 0
    def validate(self, max_chars=2000, max_files=3):
        errs=[]
        if self.diff_chars>max_chars: errs.append(f"diff {self.diff_chars}>{max_chars} chars: split proposal")
        if self.files>max_files: errs.append(f"files {self.files}>{max_files}: split proposal")
        if not self.baseline: errs.append("baseline required")
        if not self.candidate: errs.append("candidate metrics required")
        if not self.heldout_pass: errs.append("held-out gate not passed")
        if self.regressions: errs.append(f"{self.regressions} PASS_TO_PASS regressions")
        # candidate must not be worse on primary metric if present
        for k in ("pass_rate","recall","precision"):
            if k in self.baseline and k in self.candidate and self.candidate[k] < self.baseline[k]:
                errs.append(f"{k} regressed {self.baseline[k]}->{self.candidate[k]}")
        return errs
    def decision(self):
        e=self.validate(); return ("promote" if not e else "hold", e)

@dataclass
class Claim:
    id: str; text: str; source: str; valid_at: str; known_at: str
    invalid_at: str|None=None; superseded_by: str|None=None; evidence: str="reported"
    def active_at(self, when):
        w=_ts(when); return _ts(self.valid_at)<=w and (self.invalid_at is None or w<_ts(self.invalid_at))
    def invalidate(self, at, by):
        if self.invalid_at: raise ValueError("already invalidated; append new claim")
        self.invalid_at=at; self.superseded_by=by

class ClaimStore:
    def __init__(self,path): self.path=Path(path)
    def load(self):
        return [Claim(**json.loads(l)) for l in self.path.read_text().splitlines() if l.strip()] if self.path.exists() else []
    def append(self,claim):
        claims=self.load()
        if any(c.id==claim.id for c in claims): raise ValueError("duplicate claim id")
        with self.path.open("a") as f: f.write(json.dumps(asdict(claim))+"\n")
    def supersede(self,old_id,new_claim,at):
        claims=self.load(); old=[c for c in claims if c.id==old_id]
        if not old: raise KeyError(old_id)
        old[0].invalidate(at,new_claim.id)
        # rewrite is append-log compaction: invalidated rows preserved, never deleted
        self.path.write_text("".join(json.dumps(asdict(c))+"\n" for c in claims))
        self.append(new_claim)

@dataclass
class Fitness:
    skill: str; uses:int=0; successes:int=0; failures:int=0; tokens:int|None=None; verdicts:int=0; positive_verdicts:int=0
    def record(self,success,tokens=None,verdict=None):
        # tokens=None = unknown (fitness.json stores null): total stays unknown, never invented.
        # A known count only starts a total on a fresh record; after unknown uses it stays None.
        if tokens is None: self.tokens=None
        elif self.tokens is None and self.uses==0: self.tokens=max(0,tokens)
        elif self.tokens is not None: self.tokens+=max(0,tokens)
        self.uses+=1
        if success: self.successes+=1
        else: self.failures+=1
        if verdict is not None:
            self.verdicts+=1
            if verdict: self.positive_verdicts+=1
    @property
    def wilson_lower(self):
        if not self.uses: return 0.0
        p=self.successes/self.uses; z=1.96; n=self.uses
        return max(0.0,(p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n))
    @property
    def tokens_per_success(self):
        return self.tokens/self.successes if self.successes and self.tokens else None  # 0 = unknown, never invented
    def tier(self):
        if self.uses<3: return "unproven"
        if self.wilson_lower>=0.6: return "proven"
        if self.wilson_lower>=0.35: return "mixed"
        return "revise-or-retire"

class FitnessStore:
    def __init__(self,path): self.path=Path(path)
    def load(self):
        if not self.path.exists(): return {}
        return {k:Fitness(**v) for k,v in json.loads(self.path.read_text()).items()}
    def record(self,skill,success,tokens=None,verdict=None):
        d=self.load(); f=d.setdefault(skill,Fitness(skill)); f.record(success,tokens,verdict)
        self.path.write_text(json.dumps({k:asdict(v) for k,v in d.items()},indent=1,sort_keys=True))
        return f
    def report(self):
        return {k:{"uses":v.uses,"successes":v.successes,"wilson_lower":round(v.wilson_lower,3),
                    "tokens_per_success":v.tokens_per_success,"tier":v.tier()} for k,v in sorted(self.load().items())}
