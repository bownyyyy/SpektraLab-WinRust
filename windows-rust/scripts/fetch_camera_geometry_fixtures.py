"""Download just three CC0 RAW acceptance samples to ignored target/. Verify the repository's per-file
license and matching SHA-256 before trusting downloaded bytes. No customer file or catalog is read."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from urllib.request import urlopen
from urllib.parse import quote,urlsplit
import json,re
ROOT=Path(__file__).resolve().parents[1]/'target/raw-camera-geometry';ROOT.mkdir(parents=True,exist_ok=True)
PINS={'3217':'d14e7823411f247ae3b95df30e68c7cc32f7e1d54b2e10396f406ed985579686','3219':'cfb015a89d7af92306328868e6d87ac7974c427612608016821dfb336e8e3faa','4096':'350f4ad0839383b3e7bcb0feb2dda827fc81e97ab59917df2a1d824bb979234d'}
def fetch(url):
 assert urlsplit(url).scheme=='https' and urlsplit(url).hostname=='raw.pixls.us'
 with urlopen(quote(url,safe=':/%'),timeout=100) as f:return f.read()
def one(row):
 ident=re.search(r'/getfile.php/(\d+)/',row[7])[1];h=PINS[ident];license='https://creativecommons.org/publicdomain/zero/1.0/'
 assert license in row[5] and h in row[7] and 'sha256' in row[7] and row[0]=='Panasonic'
 url=re.search("href='([^']+)'",row[7])[1];side=re.search("href='([^']+)'",row[8])[1];f=ROOT/(ident+'.RW2')
 raw=f.read_bytes() if f.exists() else fetch(url);assert sha256(raw).hexdigest()==h,f
 if not f.exists():f.write_bytes(raw)
 (ROOT/(ident+'-published-exif.txt')).write_bytes(fetch(side))
 return dict(id=ident,camera=row[1],catalog_label=row[2],raw_url=url,published_exif_url=side,license=license,sha256=h,bytes=len(raw))
if __name__=='__main__':
 rows=json.loads(fetch('https://raw.pixls.us/json/getrepository.php'))['data'];rows=[r for r in rows if any('/getfile.php/'+s+'/' in r[7] for s in PINS)];assert len(rows)==3
 with ThreadPoolExecutor(3) as pool:items=list(pool.map(one,rows))
 (ROOT/'source.json').write_text(json.dumps(items,indent=2),encoding='utf8');print(items)
