import urllib.request, json, sys
base="https://huggingface.co/api/datasets/roneneldan/TinyStories/parquet/default/train"
try:
    urls=json.load(urllib.request.urlopen(base, timeout=60))
    print("shards", len(urls)); open("shards.json","w").write(json.dumps(urls))
    for i,u in enumerate(urls[:2]):
        urllib.request.urlretrieve(u, f"train-{i}.parquet"); print("got", i, flush=True)
except Exception as e:
    print("ERR", e)
