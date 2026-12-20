"""#324 findings 1-7 acceptance against arena AgentNetworkHost on main.

Distilled from arena 6402490d; proves adoption of HostComposition contract:
1 register auth-first/no partial, 2 token issuance host-only,
3 ratify host-only, 4 revoked token rejected at connect,
5 principal binding required, 6 one-shot operation, 7 live lifecycle.
"""
from __future__ import annotations
import tempfile, unittest
from pathlib import Path
from capri_runtime.agent_forum import ForumNotFoundError
from capri_runtime.agent_network_host import AgentNetworkHost, AgentNetworkHostError, AgentTransportError
from capri_runtime.tools import HmacApprovalKeyRing, HostAuthorityResolver

class Acceptance324(unittest.TestCase):
    def setUp(self):
        self._tmp=tempfile.TemporaryDirectory(); self.db=str(Path(self._tmp.name)/"n.db")
        perms={"host-admin":("forum:read:shared","forum:read:self","forum:admin:register","forum:proposals:write","forum:proposals:vote","forum:moderate","forum:system:consensus","forum:work:write","host:agents:register","host:decisions:ratify"),"guest":("forum:read:shared",)}
        auth=HostAuthorityResolver(lambda c: {"host":"host-admin","guest-cred":"guest"}.get(c) if isinstance(c,str) else ("host-admin" if hasattr(c,"token") else None), lambda p: perms.get(p,()))
        self.host=AgentNetworkHost(self.db,authority=auth,key_ring=HmacApprovalKeyRing({"k1":b"k"*32},active_key_id="k1"))
    def tearDown(self): self._tmp.cleanup()
    def _bound(self,aid="alice"):
        _,tok=self.host.register_agent(aid,aid,host_credential="host")
        self.host.bind_principal(aid,"host-admin","proposer",host_credential="host")
        return tok
    def test_1_register_auth_first_no_partial(self):
        with self.assertRaises(AgentNetworkHostError):
            self.host.register_agent("alice","Alice",host_credential="bad")
        with self.assertRaises(ForumNotFoundError): self.host.forum.get_agent("alice")
        with self.assertRaises(AgentNetworkHostError):
            self.host.register_agent("bob","Bob",host_credential="guest-cred")
    def test_2_3_issue_and_ratify_host_only(self):
        self._bound()
        with self.assertRaises(Exception):
            self.host.network.issue_verification("alice",host_credential="bad")
        with self.assertRaises(AgentNetworkHostError):
            self.host.ratify("p1",host_credential="guest-cred")
    def test_4_revoked_token_rejected(self):
        tok=self._bound(); self.host.network.revoke_verification(tok)
        with self.assertRaises(AgentTransportError):
            self.host.connect_agent(tok,operation_id="op-revoked")
    def test_5_binding_required(self):
        _,tok=self.host.register_agent("alice","alice",host_credential="host")
        with self.assertRaises(AgentTransportError):
            self.host.connect_agent(tok,operation_id="op-nobind")
    def test_6_one_shot_operation(self):
        tok=self._bound(); self.host.connect_agent(tok,operation_id="op-1")
        with self.assertRaises(AgentTransportError):
            self.host.connect_agent(tok,operation_id="op-1")
    def test_7_suspended_blocked_live(self):
        tok=self._bound()
        self.host.registry.set_state("alice","suspended",credential="host")
        with self.assertRaises(AgentTransportError):
            self.host.connect_agent(tok,operation_id="op-susp")
if __name__=="__main__": unittest.main()
