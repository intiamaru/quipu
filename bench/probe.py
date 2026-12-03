"""Latency + per-phase timing probe for retrieve() on a built graph."""
import json, sys, time
sys.path.insert(0, 'bench')
from run import EmbCache, connect, TENANT, gname
from datasets import load
from quipu.embed import to_pgvector
ds = sys.argv[1] if len(sys.argv) > 1 else 'musique'
n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
configs = [json.loads(x) for x in sys.argv[3:]] or [{"mode": "dense"}, {"mode": "hybrid"}, {"mode": "graph"}]
qs, _ = load(ds, n)
ec = EmbCache("BAAI/bge-base-en-v1.5"); qv = ec.get([q['question'] for q in qs], 'query')
c = connect(); g = gname(ds, "BAAI/bge-base-en-v1.5")
msgs = []
c.add_notice_handler(lambda d: msgs.append(d.message_primary))
for opts in configs:
    ts = []
    for q, v in zip(qs, qv):
        with c.transaction():
            c.execute("SELECT quipu.use_tenant(%s)", (TENANT,))
            c.execute("SET LOCAL client_min_messages = debug")
            t = time.time()
            c.execute("SELECT external_id FROM quipu.retrieve(%s,%s,%s::vector,%s)", (g, q['question'], to_pgvector(v), json.dumps({**opts, "k": 5}))).fetchall()
            ts.append(round((time.time() - t) * 1000))
    print(opts, ts, 'median', sorted(ts)[len(ts) // 2])
    for m in [m for m in msgs if 'quipu ppr' in m][-3:]:
        print('   ', m)
    msgs.clear()
