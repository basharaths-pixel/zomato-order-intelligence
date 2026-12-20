from collections import deque
from threading import Lock
import numpy as np
class Monitor:
    def __init__(self):
        self.calls=0; self.errors=0; self.latency={}; self.flags=deque(maxlen=100); self.lock=Lock()
    def record(self,endpoint,ms,error=False):
        with self.lock:
            self.calls+=1; self.errors+=int(error); self.latency.setdefault(endpoint,deque(maxlen=1000)).append(ms)
    def flag(self,value):
        with self.lock: self.flags.append(bool(value))
    def snapshot(self):
        with self.lock:
            return {"requests":self.calls,"errors":self.errors,"flag_share_last_100":sum(self.flags)/len(self.flags) if self.flags else None,"latency_ms":{k:dict(zip(["p50","p95","p99"],np.percentile(v,[50,95,99]).round(3).tolist())) for k,v in self.latency.items() if v}}
