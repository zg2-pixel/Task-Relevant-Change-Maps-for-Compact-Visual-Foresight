# run a list of jobs n at a time, one log per job, one line per finished job in status.log
# run: python action/launch.py jobs.json <log dir> 6
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

jobs, logdir, n = json.load(open(sys.argv[1])), sys.argv[2], int(sys.argv[3])
env = dict(os.environ, OMP_NUM_THREADS=str(max(1, 18 // n)))


def run(j):
    t0 = time.time()
    with open(os.path.join(logdir, j["name"] + ".log"), "w") as f:
        r = subprocess.run(j["cmd"], cwd=j["cwd"], stdout=f, stderr=subprocess.STDOUT, env=env)
    with open(os.path.join(logdir, "status.log"), "a") as f:
        f.write("%s %s exit %d %.0fs\n" % (time.strftime("%H:%M:%S"), j["name"], r.returncode, time.time() - t0))


with open(os.path.join(logdir, "status.log"), "a") as f:
    f.write("%s start %d jobs, %d at a time\n" % (time.strftime("%H:%M:%S"), len(jobs), n))
with ThreadPoolExecutor(n) as ex:
    list(ex.map(run, jobs))
with open(os.path.join(logdir, "status.log"), "a") as f:
    f.write("%s all done\n" % time.strftime("%H:%M:%S"))
