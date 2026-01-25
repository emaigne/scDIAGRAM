library(Biostrings)
library(GenomicRanges)

# 1. 读取基因组 (示例：第一条染色体)
pf_genome <- readDNAStringSet("./PlasmoDB-9.0_Pfalciparum3D7_Genome.fasta")
names(pf_genome)
chr1_seq <- pf_genome[[1]] # 获取DNA序列
chr1_seq <- pf_genome[[14]]
chr1_seq <- pf_genome[[7]] 

# 2. 定义计算函数 (滑动窗口)
calculate_cpg_density <- function(dna_seq, window_size = 1000, step_size = 1000) {
  seq_length <- length(dna_seq)
  starts <- seq(1, seq_length - window_size + 1, by = step_size)
  ends <- starts + window_size - 1
  
  densities <- sapply(1:length(starts), function(i) {
    window_seq <- subseq(dna_seq, start = starts[i], end = ends[i])
    # 计算CpG数量: 统计"CG"二核苷酸的出现次数
    cpg_count <- countPattern("CG", window_seq)
    cpg_count / window_size # 返回密度
  })
  
  return(data.frame(start = starts, end = ends, cpg_density = densities))
}

# 3. 对第一条染色体进行计算
results_chr1 <- calculate_cpg_density(chr1_seq)
head(results_chr1)

write.table(results_chr1,file="PlasmoDB_chr14_CpG.txt",sep = '\t',row.names = FALSE)
