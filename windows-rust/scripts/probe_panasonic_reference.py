"""Independent geometry readback for the public test corpus. Native Windows, optional reference build.
Does not install anything. --build-libraw fetches only the public pinned source into target/, checks the
canonical upstream ZIP and SpektraLab's per-file lock, then invokes MinGW on listed source files only.
No third-party installation/setup script is executed. Not an execution of macOS/Core Image."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,io,json,re,struct,subprocess,zipfile,sys
from urllib.request import urlopen
R=Path(__file__).resolve().parents[1]/'target/raw-camera-geometry'
S='42f89c165763272a5482a254c446337f8048e0df';L=R/'libraw-42f89c16';Z='95a5c092fd12c16359b8a13afac58bf1b4aaad50e27d2c9221f275c496b79ca2'
H=lambda b:hashlib.sha256(b).hexdigest()
def fields(p):
 with p.open('rb') as f:
  order=f.read(2);assert order in (b'II',b'MM');e='<' if order==b'II' else '>';m,off=struct.unpack(e+'HI',f.read(6));assert m==0x55;f.seek(off);n,=struct.unpack(e+'H',f.read(2));assert n<4096;t={}
  for _ in range(n):
   tag,ft,num,val=struct.unpack(e+'HHI4s',f.read(12))
   if num==1 and ft in (3,4):t[tag]=struct.unpack(e+('H' if ft==3 else 'I'),val[:2] if ft==3 else val)[0]
  def frame(tags):
   top,left,bottom,right=[t[i]for i in tags];return dict(left=left,top=top,width=right-left,height=bottom-top)
  return dict(mosaic=[t[2],t[3]],active=frame(range(4,8)),camera=frame(range(47,51)),ifd0_orientation=t[274])
def build():
 L.mkdir(exist_ok=True);lock=(Path(__file__).resolve().parents[2]/'engine/third_party/libraw-pin/SHA256SUMS').read_text(encoding='utf-8')
 files=dict(line.split('  ',1)[::-1] for line in lock.splitlines() if line.strip());assert len(files)==227
 if not all((L/n).is_file() and H((L/n).read_bytes())==h for n,h in files.items()):
  data=urlopen('https://codeload.github.com/LibRaw/LibRaw/zip/'+S,timeout=120).read();assert H(data)==Z
  with zipfile.ZipFile(io.BytesIO(data))as z:
   for n,h in files.items():
    p=(L/n).resolve();assert p.is_relative_to(L.resolve());b=z.read('LibRaw-'+S+'/'+n);assert H(b)==h;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
 out=R/'libraw-probe-build';out.mkdir(exist_ok=True);mk=(L/'Makefile.mingw').read_text();section=mk.split('LIB_OBJECTS=',1)[1].split('LR_INCLUDES=',1)[0]
 wanted=re.findall(r'object/([\w]+)\.o',section);sources=dict(re.findall(r'^object/(\w+)\.o:\s+(src/[\w/]+\.cpp)',mk,re.M));assert len(wanted)>55 and all(n in sources for n in wanted)
 # Pinned Makefile.mingw misspells only this source; use the actual pinned Makefile.am path without altering the library.
 assert sources['sony_arw6']=='src/decoders/sony_arw6c.cpp' and 'src/decoders/sony_arw6.cpp' in (L/'Makefile.am').read_text(); sources['sony_arw6']='src/decoders/sony_arw6.cpp'
 def obj(n):
  dest=out/(n+'.o');src=L/sources[n];assert src.relative_to(L).as_posix() in files
  subprocess.run(['g++','-w','-O0','-std=gnu++17','-I'+str(L),'-DLIBRAW_NOTHREADS','-DLIBRAW_NODLL','-c',str(src),'-o',str(dest)],check=True);return dest
 with ThreadPoolExecutor(6)as ex:objs=list(ex.map(obj,wanted))
 c=out/'geom.cpp';c.write_text('#include "libraw/libraw.h"\n#include <cstdio>\nint main(int argc,char**argv){for(int i=1;i<argc;++i){LibRaw r; int rc=r.open_file(argv[i]);if(rc)return 2;auto&s=r.imgdata.sizes;auto&x=s.raw_inset_crops[0];std::printf("%d %d %d %d %d %d %d %d %d %d %d %s\\n",(int)s.raw_width,(int)s.raw_height,(int)s.left_margin,(int)s.top_margin,(int)s.width,(int)s.height,(int)x.cleft,(int)x.ctop,(int)x.cwidth,(int)x.cheight,s.flip,LibRaw::version());}}',encoding='utf8')
 exe=out/'geom.exe';subprocess.run(['g++','-std=gnu++17','-DLIBRAW_NOTHREADS','-DLIBRAW_NODLL','-I'+str(L),str(c),*map(str,objs),'-lws2_32','-o',str(exe)],check=True)
 return exe
if __name__=='__main__':
 rows=json.loads((R/'source.json').read_text());results=[]
 for s in rows:
  p=R/(s['id']+'.RW2');assert H(p.read_bytes())==s['sha256'];results.append(dict(id=s['id'],**fields(p)))
 if '--build-libraw' in sys.argv:
  exe=build();raw=subprocess.check_output([str(exe),*[str(R/(s['id']+'.RW2'))for s in rows]],text=True).splitlines()
  for it,row in zip(results,raw):
   vals=row.split();n=list(map(int,vals[:11]));it['pinned_libraw']=dict(version=vals[11],mosaic=n[:2],left_top_margins=n[2:4],visible=n[4:6],slot0_l_t_w_h=n[6:10],flip=n[10])
   v=it['pinned_libraw'];cam=it['camera'];assert n[:2]==it['mosaic'] and n[6:10]==[cam[k]for k in ('left','top','width','height')];assert n[2]<=n[6] and n[3]<=n[7] and n[6]+n[8]<=n[2]+n[4] and n[7]+n[9]<=n[3]+n[5];assert n[10]==0 and it['ifd0_orientation']==1
 (R/'source-geometry.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=1))
