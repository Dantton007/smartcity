"""Prepara sete classes de RealWaste sem redistribuir as imagens originais."""
import argparse
import hashlib
import io
import json
import random
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from PIL import Image, ImageOps

URL = 'https://archive.ics.uci.edu/static/public/908/realwaste.zip'
MAPA = {'cardboard':'cardboard','food organics':'organic','vegetation':'organic',
        'glass':'glass','metal':'metal','miscellaneous trash':'trash','paper':'paper','plastic':'plastic'}
RAIZ = Path(__file__).resolve().parent


def preparar(zip_path, destino, limite=350):
    destino = Path(destino)
    if destino.exists():
        raise FileExistsError(f'{destino} já existe. Use outra pasta ou renomeie a anterior antes de preparar.')
    with zipfile.ZipFile(zip_path) as z, tempfile.TemporaryDirectory(dir=destino.parent) as temp:
        grupos = {v:[] for v in MAPA.values()}
        for item in sorted(z.infolist(), key=lambda i:i.filename):
            p = Path(item.filename)
            classe = MAPA.get(p.parent.name.casefold())
            if classe and p.suffix.lower() in {'.jpg','.jpeg','.png'}:
                grupos[classe].append(item)
        rng = random.Random(42); vistos=set(); total={}; registros=[]
        for classe, itens in sorted(grupos.items()):
            rng.shuffle(itens); n=0
            for item in itens:
                dados=z.read(item); h=hashlib.sha256(dados).hexdigest()
                if h in vistos: continue
                with Image.open(io.BytesIO(dados)) as im:
                    foto=ImageOps.exif_transpose(im).convert('RGB').resize((128,128),Image.Resampling.LANCZOS)
                p=Path(temp)/classe/f'{h[:24]}.jpg'; p.parent.mkdir(exist_ok=True)
                foto.save(p,quality=92); vistos.add(h); n+=1
                registros.append({'arquivo':str(p.relative_to(temp)),'origem':item.filename,'sha256_original':h})
                if limite and n>=limite: break
            if n<20: raise ValueError(f'Classe {classe} insuficiente: {n} imagens')
            total[classe]=n
        (Path(temp)/'origem.json').write_text(json.dumps({'fonte':URL,'semente':42,'limite_por_classe':limite,'contagens':total,'imagens':registros},ensure_ascii=False,indent=2))
        shutil.copytree(temp,destino)
    return total


def main():
    p=argparse.ArgumentParser(); p.add_argument('--zip',type=Path,help='Arquivo RealWaste baixado previamente'); p.add_argument('--limite',type=int,default=350,help='0 = todas as imagens elegíveis'); p.add_argument('--destino',type=Path,default=RAIZ/'imagens'); a=p.parse_args()
    if a.limite<0 or (0<a.limite<20): p.error('Use 0 ou pelo menos 20 imagens por classe.')
    a.destino.parent.mkdir(parents=True,exist_ok=True)
    if a.destino.exists(): p.error(f'{a.destino} já existe; não será sobrescrito.')
    if a.zip: print(preparar(a.zip,a.destino,a.limite)); return
    with tempfile.TemporaryDirectory() as temp:
        arquivo=Path(temp)/'realwaste.zip'; print('Baixando RealWaste (aprox. 657 MB; arquivo temporário)...',flush=True)
        with urllib.request.urlopen(URL,timeout=180) as r, arquivo.open('wb') as f: shutil.copyfileobj(r,f)
        print('Preparando imagens...',flush=True); print(preparar(arquivo,a.destino,a.limite))


if __name__=='__main__': main()
