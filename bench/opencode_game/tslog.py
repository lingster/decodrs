"""Follow a server log and prefix each new line with the wall-clock time.

usage: tslog.py SERVER_LOG OUT   (run in the background; stats.py reads OUT)
"""
import sys, time
src, dst = sys.argv[1], sys.argv[2]
with open(src, errors="replace") as f, open(dst, "a") as o:
    f.seek(0, 2)
    while True:
        line = f.readline()
        if not line:
            time.sleep(0.05); continue
        o.write(f"{time.time():.3f} {line}"); o.flush()
