import sys, time, os
from concurrent.futures import ThreadPoolExecutor
import requests

RAW = sys.argv[1] if len(sys.argv) > 1 else "/data4/ex-cc/human-brain/data/raw/s3"
URL = "https://storage.googleapis.com/h01-release/data/20210729/c3/synapses/exported/export%012d"
N = 166
RANGES = 16

def fetch_range(url, s, e, tries=6):
    for a in range(tries):
        try:
            r = requests.get(url, headers={"Range": f"bytes={s}-{e}"}, timeout=300)
            if r.status_code == 206 and len(r.content) == e - s + 1:
                return r.content
        except Exception:
            pass
        time.sleep(2 + 2 * a)
    raise IOError(f"range failed {s}-{e}")

def total_size(url):
    r = requests.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
    return int(r.headers["Content-Range"].split("/")[1])

def dl(i):
    f = os.path.join(RAW, "export%012d" % i)
    if os.path.exists(f) and os.path.getsize(f) > 150_000_000:
        return i, True
    url = URL % i
    sz = total_size(url)
    chunk = sz // RANGES + 1
    parts = list(range(RANGES))
    with ThreadPoolExecutor(RANGES) as ex:
        datas = list(ex.map(lambda p: fetch_range(url, p * chunk, min((p + 1) * chunk, sz) - 1), parts))
    tmp = f + ".part"
    with open(tmp, "wb") as fh:
        for d in datas:
            fh.write(d)
    assert os.path.getsize(tmp) == sz
    os.rename(tmp, f)
    return i, True

def dl_safe(i):
    try:
        return dl(i)
    except Exception as e:
        print(f"shard {i} FAILED: {e}", flush=True)
        return i, False

todo = [i for i in range(N)
        if not (os.path.exists(os.path.join(RAW, "export%012d" % i))
                and os.path.getsize(os.path.join(RAW, "export%012d" % i)) > 150_000_000)]
print(f"{len(todo)} shards to download", flush=True)
t0 = time.time()
done = 0
fails = 0
with ThreadPoolExecutor(2) as ex:
    for i, ok in ex.map(dl_safe, todo):
        done += 1
        fails += (not ok)
        el = time.time() - t0
        print(f"shard {i} {'done' if ok else 'FAILED'} ({done}/{len(todo)}) "
              f"elapsed {el/60:.1f} min eta {(el/done)*(len(todo)-done)/60:.1f} min",
              flush=True)
print(f"ALL DONE, {fails} failures", flush=True)
