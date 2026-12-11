import argparse
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

RAIZ=Path(__file__).resolve().parents[1]
PACOTES=['numpy','pandas','scikit-learn','matplotlib','Pillow','tensorflow-cpu','torch','torchvision','streamlit','altair','pytest']


def main():
    p=argparse.ArgumentParser(); p.add_argument('--fixar',action='store_true',help='Atualiza requirements.txt com as versões deste ambiente'); a=p.parse_args()
    linhas=[f'{nome}=={version(nome)}' for nome in PACOTES]
    texto='\n'.join(linhas)+'\n'
    (RAIZ/'requirements-lock.txt').write_text(texto)
    (RAIZ/'ambiente-completo.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    (RAIZ/'ambiente-python.txt').write_text(sys.version+'\n')
    if a.fixar:
        (RAIZ/'requirements.txt').write_text('# Versões do ambiente de entrega; para outro hardware consulte README.\n'+texto)
    print(texto)
    print('Versões registradas sem remover ou instalar bibliotecas. Builds +cu/+cpu foram preservados.')


if __name__=='__main__': main()
