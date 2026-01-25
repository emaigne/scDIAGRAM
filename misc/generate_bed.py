import numpy as np

file = 'DistAB/chr1/A1_A6chr1_real_sc.npy'

data = np.load(file)
print(data.shape)
print(data[:5])
species = 'mm'
resolution = 100000

start = 0
c = 1
if species == 'hg':
    centro_pos = pd.read_table('reference/centro_pos.txt',header=None,index_col=0)
    before_pos = centro_pos.iloc[args.chr-1, 0]
    end_pos = centro_pos.iloc[args.chr-1, 1]
    
if species=='mm':
    start += 3000000
elif species=='hg' and before==False:
    start += end_pos*100000

outfile = 'A1_A6_outAB.bed'

L = data.shape[0]

with open(outfile,'a') as f:
    print('chrom', 'start', 'end', 'AB', 'real',file=f)

for i in range(L):
    a = data[i]
    if a>0:
      a1 = 'A'
    else:
      a1 = 'B'
    with open(outfile,'a') as f:
      print(f'chr{c}', start+i*100000, start+(i+1)*100000, a1, a, file=f)