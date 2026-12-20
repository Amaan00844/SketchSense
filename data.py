import subprocess, json, pathlib, urllib.parse, concurrent.futures, time
labels = 'airplane apple bicycle sailboat book car cat clock cloud cup eye fish flower guitar house lightning moon star tree umbrella'.split()
def download(label):
    path = pathlib.Path('data', label+'.json')
    if path.exists(): return
    url='https://storage.googleapis.com/quickdraw_dataset/full/simplified/'+urllib.parse.quote(label)+'.ndjson'
    for attempt in range(4):
        try:
            drawings=[]
            rows=subprocess.check_output(['curl','-fsSL','--max-time','60','--range',f'0-{2000000*(attempt+1)}',url]).splitlines()
            for row in rows[:-1]:
                sample=json.loads(row)
                if sample['recognized']:
                    drawings.append(sample['drawing'])
                if len(drawings)==1000: break
            assert len(drawings)==1000
            path.write_text(json.dumps(drawings))
            print(label,flush=True)
            return
        except Exception:
            if attempt==3: raise
            time.sleep(2**attempt)
if __name__=='__main__':
    pathlib.Path('data').mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(download,labels))
