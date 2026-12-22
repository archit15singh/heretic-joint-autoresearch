"""Run both campaigns with the exact published source versions in separate folders."""
import hashlib, io, subprocess, sys, urllib.request, zipfile
from pathlib import Path

def fetch(rev, files, folder):
    url='https://codeload.github.com/archit15singh/heretic-joint-autoresearch/zip/'+rev
    data=urllib.request.urlopen(url,timeout=60).read()
    print(rev,hashlib.sha256(data).hexdigest(),flush=True)
    with zipfile.ZipFile(io.BytesIO(data)) as src:
        for f in files.split():
            (folder/f).write_bytes(src.read('heretic-joint-autoresearch-'+rev+'/'+f))

def run(folder,rev,audit):
    folder.mkdir()
    fetch(rev,'launch.py worker.py protocol.py modifier.py',folder)
    fetch(audit,'audit.py check_outputs.py',folder)
    subprocess.run([sys.executable,'-u','launch.py'],cwd=folder,check=True)
    report=subprocess.check_output([sys.executable,'audit.py','.'],cwd=folder,text=True)
    (folder/'report.txt').write_text(report)
    print(report)
    if folder.name=='digits':
        fetch(rev,'summary.py',folder)
        subprocess.run([sys.executable,'summary.py'],cwd=folder,check=True)

if __name__=='__main__':
    run(Path('formatting'),'0ed929c30ed7c1697b3152c91b664173c5254479','5479ca9b3e3fe04180489c93626330709bc2d06c')
    version='109a13256f6b62dce5f526c76e32a8cfefe98339'
    run(Path('digits'),version,version)
