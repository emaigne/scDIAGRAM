import pandas as pd

cpg_file = 'reference/hg19.CpG.100000.txt'
CpG = pd.read_table(cpg_file, header=None)
chr1 = f'chr{chr}'


chr_ls = [i for i in range(1,23)]

resolution = 100000
outfile = f'centro_pos_{resolution}.txt'
for s in chr_ls:
    c1 = f'chr{s}'
    data1 = CpG.loc[CpG[0]==c1,:]
    data2 = data1.loc[data1[2]==0,:]
    #print(data2[1])
    count = 0
    a = data2.iloc[0,1]
    b = data2.iloc[-1,1]
    while True:
      a1 = data2.iloc[count+1,1]
      if a1-a == 100000:
        af = a
        break
      else:
        a = a1
      count += 1
    count = 0
    while True:
      b1 = data2.iloc[-2-count,1]
      if b-b1 == 100000:
        bf = b
        break
      else:
        b = b1
      count += 1
    print(af//resolution, bf//resolution)
    with open(outfile,'a') as f:
      print(f'chr{s}', af//resolution, bf//resolution, file=f)