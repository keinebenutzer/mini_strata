#!/bin/sh
# update.sh is kept so that the command people know still works: ./setup.sh --update does the work
# (get the newest code with git pull, then engine, packages and settings - the model files stay untouched).
# The 0.2.16 layout removed the old update.sh; UPDATE.bat is the same shim on Windows.
cd "$(dirname "$0")" || exit 1
exec ./setup.sh --update "$@"
