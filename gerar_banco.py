"""Gera o banco de perfis CPTu sintéticos rotulados.

Uso: python gerar_banco.py --n 1000 --semente 2026 --nucleos 0   (0 = todos os núcleos)

Saídas em saida/: perfis_cptu.npz, perfis.csv, camadas.csv, log_execucao.txt
"""
import argparse

from cptu_sim.banco import gerar_banco


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1000, help="número de perfis (padrão 1000)")
    ap.add_argument("--semente", type=int, default=2026)
    ap.add_argument("--nucleos", type=int, default=0, help="0 = todos")
    ap.add_argument("--saida", default="saida")
    a = ap.parse_args()
    print(f"Gerando {a.n} perfis CPTu (semente {a.semente})...")
    gerar_banco(a.n, a.semente, a.saida, nucleos=a.nucleos or None)
    print(f"Pronto. Arquivos em {a.saida}/")


if __name__ == "__main__":
    main()
