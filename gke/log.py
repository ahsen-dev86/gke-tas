import sys
import time

_T0 = time.time()


def log(*msg):
    m = (time.time() - _T0) / 60
    print(f"[{time.strftime('%H:%M:%S')} +{m:6.1f}m]", *msg, flush=True)
    sys.stdout.flush()
