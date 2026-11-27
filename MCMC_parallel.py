## Implement MCMC in the scDIAGRAM
## In parallel form with multiple cpu workers
## The functions are in scdiagram/mcmc.py

import argparse
from functools import partial
from multiprocessing import Pool

import numpy as np
import pandas as pd

from scdiagram.mcmc import MCMCConfig, process_cell, save_results


def parse_args():
    parser = argparse.ArgumentParser(description='Implement MH algorithm')
    parser.add_argument('--file', type=str, default=None)
    parser.add_argument('--chr', type=int, default=7)
    parser.add_argument('--start', type=int)
    parser.add_argument('--end', type=int)
    parser.add_argument('--step', type=int, default=1)
    parser.add_argument('--terminate', type=int, default=10000)
    parser.add_argument('--out_file', type=str, default='single-cell_res.out')
    parser.add_argument('--contact_thre', type=float, default=99.9)
    parser.add_argument('--before', type=int, default=1)
    parser.add_argument('--species', type=str, default='mm')
    parser.add_argument('--resolution', type=int, default=100000)
    parser.add_argument('--binary', type=int, default=0)
    parser.add_argument('--input_version', type=str, default='v1')
    parser.add_argument('--reference', type=str, default='reference/mm10_chr_size.txt')
    parser.add_argument('--ncpus', type=int, default=40)
    parser.add_argument('--output_dir', type=str, default='.')
    parser.add_argument('--output_prefix', type=str, default='MCMC_res')
    parser.add_argument('--centro_pos', type=str, default='reference/centro_pos.txt')
    return parser.parse_args()


def main():
    args = parse_args()
    print(args)

    print('Preparation. Compute the variance ...')

    # Number of bins of the chromosome
    chr_data = pd.read_table(args.reference, header=None)
    length = chr_data.iloc[args.chr - 1, 1]
    L = length // args.resolution + 1

    # Centromere position (human only)
    before_pos = end_pos = None
    if args.species == 'hg':
        centro_pos = pd.read_table(args.centro_pos, header=None, index_col=0)
        before_pos = centro_pos.iloc[args.chr - 1, 0]
        end_pos = centro_pos.iloc[args.chr - 1, 1]

    # List of cells
    cell_ls = []
    if args.input_version == "v2":
        with open(args.file, 'rt') as f:
            for line in f:
                cell_ls.append(line[:-1])
        LL = len(cell_ls)
    else:
        Mat = np.load(args.file)
        LL = Mat.shape[0]

    cfg = MCMCConfig(
        input_version=args.input_version, file=args.file, cell_ls=cell_ls,
        L=L, resolution=args.resolution, contact_thre=args.contact_thre,
        binary=args.binary, species=args.species, before=args.before,
        before_pos=before_pos, end_pos=end_pos,
        start=args.start, end=args.end, step=args.step,
        terminate=args.terminate, out_file=args.out_file, chr=args.chr,
    )

    with Pool(processes=args.ncpus) as pool:
        results = pool.map(partial(process_cell, cfg=cfg), range(LL))
    print("Program finished!")

    # One file of change points and one file of log-likelihoods per K
    save_results(results, np.arange(args.start, args.end, args.step),
                 args.output_dir, args.output_prefix)


if __name__ == "__main__":
    main()
