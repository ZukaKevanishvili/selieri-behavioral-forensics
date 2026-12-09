"""Count running extract_features workers, optionally matching a shard.

pgrep does not see Windows processes from Git Bash and silently returns 0,
which let the relauncher loop start workers without bound.
"""
import sys

import psutil

needle = sys.argv[1] if len(sys.argv) > 1 else None
n = 0
for p in psutil.process_iter(['name']):
    try:
        if p.info['name'] != 'python.exe':
            continue
        cl = ' '.join(p.cmdline())
        if 'extract_features' not in cl:
            continue
        if needle is None or needle in cl:
            n += 1
    except Exception:
        pass
print(n)
