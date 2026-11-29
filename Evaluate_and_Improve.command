#!/bin/bash
# Double-click (or select + Cmd+O): measures baseline accuracy and every improvement, then starts the app.
cd "$(dirname "$0")"
caffeinate -i bash run_all.sh   # keeps the Mac awake while it runs
