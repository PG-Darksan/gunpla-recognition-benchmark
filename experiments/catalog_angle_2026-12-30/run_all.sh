#!/bin/bash
# 分析を全部やり直す（約1分）。NOBG=1 は背景2種を読まない
set -e; cd "$(dirname "$0")"; rm -f out/{angle,count4,count6}.pkl out/{stats,fifth,bg}.json; D() { docker run --rm --cpus 3 -u $(id -u):$(id -g) -v $PWD:/a -e NOBG=$1 -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 linker-cpu sh -c "$2"; }
D 1 "cd /a/src; python angle.py 200 > /a/out/angle.txt 2>&1; python table.py > /a/out/table.txt 2>&1; python stats.py > /a/out/stats.txt 2>&1" &
D 1 "python /a/src/fifth.py 200 > /a/out/fifth.txt 2>&1" & D "" "python /a/src/bg.py 200 > /a/out/bg.txt 2>&1" &
D "" "python /a/src/count.py 200 4 > /a/out/count4.txt 2>&1" & D "" "python /a/src/count.py 200 6 > /a/out/count6.txt 2>&1" & wait
grep -l Traceback out/*.txt && { echo 失敗; exit 1; }; ls out/{angle,count4,count6}.pkl out/{stats,fifth,bg}.json
