#!/bin/sh
# Overnight benchmark: resumes builds, then runs every eval. Idempotent; safe to re-run.
#   nohup sh bench/night.sh > bench/cache/night.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
VOL=1d1b1ef863c3feda8a0d26010caaf1cdf770c90f4cf558c15acdef447f6c432d   # quipu-pg data volume
if ! docker ps --format '{{.Names}}' | grep -q '^quipu-pg$'; then
  docker start quipu-pg 2>/dev/null || docker run -d --name quipu-pg --shm-size=1g \
    -e POSTGRES_PASSWORD=quipu -e POSTGRES_USER=quipu -e POSTGRES_DB=quipu -p 127.0.0.1:5434:5432 \
    -v $VOL:/var/lib/postgresql/data pgvector/pgvector:pg17 postgres -c shared_buffers=2GB \
    -c effective_cache_size=5GB -c maintenance_work_mem=1GB -c work_mem=64MB -c max_wal_size=8GB \
    -c checkpoint_timeout=30min -c random_page_cost=1.1
  until psql -qt postgresql://quipu:quipu@localhost:5434/quipu -c 'select 1' >/dev/null 2>&1; do sleep 1; done
fi
echo "== $(date) builds"
$PY bench/run.py build musique --resume
$PY bench/run.py build hotpotqa --resume
BASE=bm25,dense,hybrid,hipporag2,graph,graph_fuse
for d in 2wikimultihopqa musique hotpotqa; do
  echo "== $(date) retrieval $d"
  $PY bench/run.py eval $d --n 1000 --workers 8 --configs $BASE
done
for d in 2wikimultihopqa musique hotpotqa; do
  echo "== $(date) llm-filter + rerank $d"
  $PY bench/run.py eval $d --n 1000 --workers 12 --configs hipporag2_llm,graph_llm,dense_rerank,graph_rerank
done
for d in 2wikimultihopqa musique hotpotqa; do
  echo "== $(date) QA $d (500 questions)"
  $PY bench/run.py eval $d --n 500 --workers 12 --qa --tag _qa --configs dense,hipporag2_llm,graph_llm
done
echo "== $(date) idle-DB latency"
for d in musique 2wikimultihopqa hotpotqa; do
  $PY bench/probe.py $d 50 '{"mode":"dense"}' '{"mode":"hybrid"}' '{"mode":"graph"}' '{"mode":"graph","fuse":true}'
done
$PY bench/report.py > bench/RESULTS.md
echo "== $(date) done"
