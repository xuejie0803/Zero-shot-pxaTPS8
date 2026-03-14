import esm, torch, math
from torch.nn import functional as F
import pandas as pd
from Bio import SeqIO

# 加载预训练模型
model, alphabet = esm.pretrained.esm1b_t33_650M_UR50S()
model.eval().to('cuda:0' if torch.cuda.is_available() else 'cpu')
batch_converter = alphabet.get_batch_converter()

# 从 FASTA 文件读取序列
fasta_file = "your_sequence.fasta"  # 修改为对应的 FASTA 文件路径
with open(fasta_file, "r") as f:
    sequences = list(SeqIO.parse(f, "fasta"))

# 处理每个序列
for seq_record in sequences:
    sequence = str(seq_record.seq)
    seq_name = seq_record.id  # 获取序列名称

    # 检查序列是否为空
    if len(sequence) == 0:
        print(f"Error: Sequence {seq_name} is empty.")
        continue

    # 将序列转换为模型的输入
    data = [("seq", sequence)]
    _, _, tokens = batch_converter(data)
    tokens = tokens.to('cuda:0' if torch.cuda.is_available() else 'cpu')

    # 获取氨基酸字母表
    AA_list = ["A", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y"]

    # 用于存储所有突变的结果
    mutation_results = []

    # 遍历序列的所有氨基酸位置
    for position in range(len(sequence)):  # 使用 len(sequence) 确保索引不会超出范围
        original_aa = sequence[position]

        # 创建突变掩码
        mutated_tokens = tokens.clone()
        mutated_tokens[0, position] = alphabet.mask_idx  # 使用掩码替换当前氨基酸

        # 使用模型预测
        with torch.no_grad():
            logits = model(mutated_tokens, repr_layers=[12])['logits'].cpu()

        # 计算概率
        logits_at_position = logits[0, position, :]
        probabilities = F.softmax(logits_at_position, dim=-1)

        # 获取原始氨基酸的概率
        original_prob = probabilities[alphabet.get_idx(original_aa)].item()

        # 对每种突变计算得分并保存结果
        for aa in AA_list:
            aa_prob = probabilities[alphabet.get_idx(aa)].item()
            if original_prob > 0 and aa_prob > 0:  # 避免除零或 log(0)
                score = -math.log(aa_prob / original_prob)
            else:
                score = float('inf')  # 如果概率为 0，则分数设置为无穷大
            mutation_results.append({
                'Position': position + 1,  # 显示为 1-based 索引
                'Original_AA': original_aa,
                'Mutation': aa,
                'Original_Prob': original_prob,
                'Mutation_Prob': aa_prob,
                'Score': score
            })

    # 将结果存储到 DataFrame
    df = pd.DataFrame(mutation_results)

    # 输出文件名根据序列名称动态生成
    output_file = f"{seq_name}_mutations.csv"
    df.to_csv(output_file, index=False)

    print(f"Mutation results for {seq_name} saved to {output_file}")
