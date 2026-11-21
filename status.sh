#!/bin/bash
# What is running and what has finished but not been read. See common/status.py.
#   ./status.sh                 ./status.sh --all --days 14
#   watch -c -n 60 './status.sh --color always'
# Login-node safe: squeue, sacct, log tails and the small result JSONs only.
cd "$(dirname "$(readlink -f "$0")")"
PY=/home/jacksonmicha_umass_edu/.conda/envs/abr_env/bin/python
[[ -x "$PY" ]] || PY=python
exec "$PY" -m common.status "$@"
