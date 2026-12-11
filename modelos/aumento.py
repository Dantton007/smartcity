import numpy as np
from PIL import Image, ImageOps


def aumentar(imagem, rng):
    """Recorte, rotação, espelhamento e variação da borda/fundo sintético."""
    h,w=imagem.shape[:2]
    im=Image.fromarray(np.uint8(np.clip(imagem,0,1)*255))
    margem=max(1,int(min(h,w)*.08)); x=int(rng.integers(0,margem+1)); y=int(rng.integers(0,margem+1))
    im=im.crop((x,y,w-(margem-x),h-(margem-y)))
    if rng.random()<.5: im=ImageOps.mirror(im)
    cor=tuple(int(v) for v in rng.integers(65,230,3))
    im=im.rotate(float(rng.uniform(-14,14)),resample=Image.Resampling.BILINEAR,fillcolor=cor)
    escala=float(rng.uniform(.84,.96)); nw,nh=max(1,int(w*escala)),max(1,int(h*escala))
    fundo=Image.new('RGB',(w,h),cor); fundo.paste(im.resize((nw,nh),Image.Resampling.BILINEAR),((w-nw)//2,(h-nh)//2))
    return np.asarray(fundo,dtype=np.float32)/255


def ampliar_treino(x,y,semente=42):
    rng=np.random.default_rng(semente)
    novas=np.stack([aumentar(im,rng) for im in x])
    return np.concatenate([x,novas]),np.concatenate([y,y])
