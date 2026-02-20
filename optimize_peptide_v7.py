"""
肽段优化脚本 v8：智能突变预算版
功能：
1. 解决随机锁死位点效率低的问题。
2. 引入 "Mutation Budget" (突变预算) 机制。
3. 自动寻找对亲和力贡献最大的前 N 个位点进行突变。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import argparse
from pathlib import Path
import json
from tqdm import tqdm
import copy
import types
import warnings

# 过滤警告
warnings.filterwarnings("ignore", category=UserWarning)

# 依赖检查
try:
    from munis.model import EnsembleMunisModel, MunisModel
    from munis.seqs import SEQUENCES, MIN_LEN
    import esm
except ImportError:
    print("错误: 未找到 munis 或 esm 库。请确保环境配置正确。")
    exit(1)

# ================= 1. 基础补丁 (Monkey Patch) - 保持不变 =================
def fix_munis_loading():
    original_load = MunisModel.load_from_checkpoint
    @classmethod
    def patched_load(cls, checkpoint_path, *args, **kwargs):
        kwargs["strict"] = False
        return original_load(checkpoint_path, *args, **kwargs)
    MunisModel.load_from_checkpoint = patched_load

fix_munis_loading()

# ================= 2. 可微分 Soft Embedding - 保持不变 =================
class SoftEmbedding(nn.Module):
    def __init__(self, original_embedding: nn.Embedding):
        super().__init__()
        self.weight = original_embedding.weight
        self.padding_idx = original_embedding.padding_idx
        self.num_embeddings = original_embedding.num_embeddings
        self.embedding_dim = original_embedding.embedding_dim

    def forward(self, input):
        if input.dtype == torch.float32:
            return torch.matmul(input, self.weight)
        else:
            return F.embedding(input, self.weight, self.padding_idx)

# ================= 3. 核心修复：处理 Soft Input - 保持不变 =================
def custom_esm_forward(self, tokens, repr_layers=[], need_head_weights=False, return_contacts=False):
    if tokens.ndim == 2:
        padding_mask = tokens.eq(self.padding_idx)
        return self.forward_internal_logic(tokens, padding_mask, repr_layers, need_head_weights, return_contacts)
    
    padding_mask = tokens[:, :, self.padding_idx] > 0.5
    return self.forward_internal_logic(tokens, padding_mask, repr_layers, need_head_weights, return_contacts)

def esm_forward_internal_logic(self, x, padding_mask, repr_layers=[], need_head_weights=False, return_contacts=False):
    x = self.embed_tokens(x)
    if self.token_dropout: x.masked_fill_((x == 0), 0.0)
    if padding_mask is not None: x = x * (1 - padding_mask.unsqueeze(-1).type_as(x))
    x = x.transpose(0, 1)
    if not repr_layers: repr_layers = []
    representations = {}
    for layer_idx, layer in enumerate(self.layers):
        x, attn = layer(x, self_attn_padding_mask=padding_mask, need_head_weights=need_head_weights)
        if (layer_idx + 1) in repr_layers: representations[layer_idx + 1] = x.transpose(0, 1)
    x = self.emb_layer_norm_after(x)
    x = x.transpose(0, 1)
    if (len(self.layers)) in repr_layers: representations[len(self.layers)] = x
    return {"representations": representations, "logits": None, "contacts": None}

def custom_flank_encoding(self, prot, prot_type):
    if prot.ndim == 2: 
        lengths = (prot != self.prot_embedding.padding_idx).sum(dim=1).cpu()
        x = self.prot_embedding(prot)
    else: 
        pad_probs = prot[:, :, self.prot_embedding.padding_idx]
        lengths = (1.0 - pad_probs).sum(dim=1).long().cpu()
        x = self.prot_embedding(prot)

    if hasattr(self, 'type_embedding'):
        x = x + self.type_embedding(prot_type)

    lengths = torch.clamp(lengths, min=1)
    lengths = lengths.cpu()
    x_packed = torch.nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
    self.lstm.flatten_parameters()
    output, _ = self.lstm(x_packed)
    output, _ = torch.nn.utils.rnn.pad_packed_sequence(output, batch_first=True)
    return output

def patch_model_for_gradient(model):
    for name, child in model.named_children():
        if isinstance(child, nn.Embedding):
            setattr(model, name, SoftEmbedding(child))
        else:
            patch_model_for_gradient(child)
            
    if hasattr(model, 'lm'):
        model.lm.forward_internal_logic = types.MethodType(esm_forward_internal_logic, model.lm)
        model.lm.forward = types.MethodType(custom_esm_forward, model.lm)

    if hasattr(model, 'flank_encoding'):
        model.flank_encoding = types.MethodType(custom_flank_encoding, model)

# ================= 4. 优化器类 (智能预算版 v8) =================
class PSSMOptimizer:
    def __init__(self, model, mhc_name, device="cpu", alphabet=None, min_peptide_len=8, max_peptide_len=12, length=9):
        self.model = model
        self.device = device
        self.alphabet = alphabet
        self.min_peptide_len = min_peptide_len
        self.max_peptide_len = max_peptide_len
        self.length = length
        
        # MHC 清洗
        original_name = mhc_name
        mhc_name = mhc_name.replace("*", "")
        if len(mhc_name.split(":")) > 2: mhc_name = ":".join(mhc_name.split(":")[:2])
        self.mhc_name = mhc_name
        
        if mhc_name not in SEQUENCES:
            candidates = [k for k in SEQUENCES.keys() if mhc_name[:5] in k][:5]
            raise ValueError(f"Invalid MHC: {original_name}. Candidates: {candidates}")
        
        self.mhc_seq = SEQUENCES[mhc_name][:MIN_LEN]
        self.mhc_toks = self.alphabet.encode(self.mhc_seq)
        
        # Mask indices
        self.valid_mask_indices = []
        for i, tok in enumerate(self.alphabet.all_toks):
            if '<' not in tok and tok not in ['.', '-', 'X', 'B', 'U', 'Z', 'O']:
                self.valid_mask_indices.append(i)
        
        self.optimization_history = {"scores": [], "sequences": []}
        self.grad_mask = None
        self.initial_indices = None # 用于计算相似度惩罚

    def initialize_pssm(self, peptide=None, length=9, mutate_indices=None):
        vocab_size = len(self.alphabet.all_toks)
        
        if peptide:
            # Hot Start: 高置信度初始化
            # logits += 6.0 意味着初始 softmax 概率接近 0.99
            logits = torch.randn(len(peptide), vocab_size, device=self.device) * 0.01
            toks = self.alphabet.encode(peptide)
            self.initial_indices = torch.tensor(toks, device=self.device, dtype=torch.long)
            
            for i, t in enumerate(toks): 
                logits[i, t] += 6.0 
            length = len(peptide)
        else:
            # Cold Start
            logits = torch.randn(length, vocab_size, device=self.device)
            self.initial_indices = None

        full_mask = torch.ones(vocab_size, device=self.device) * -1e9
        full_mask[self.valid_mask_indices] = 0
        logits = logits + full_mask.unsqueeze(0)

        self.pssm = logits.detach().requires_grad_(True)
        self.peptide_length = length
        self.optimizer = torch.optim.Adam([self.pssm], lr=0.1)
        
        # 处理强制锁定的位点 (Hard Constraints)
        self.grad_mask = torch.ones(length, 1, device=self.device)
        if mutate_indices is not None:
            self.grad_mask.fill_(0.0)
            for idx in mutate_indices:
                if 0 <= idx < length:
                    self.grad_mask[idx] = 1.0
            print(f"🔒 锚点锁定模式: 仅允许索引 {mutate_indices} 更新")
        else:
            print("🔓 全局梯度流动: 所有位点均参与计算 (由 Penalty 控制突变范围)")

    def get_peptide_string(self, pssm_logits):
        indices = pssm_logits.argmax(dim=-1).cpu().tolist()
        return "".join([self.alphabet.all_toks[i] for i in indices if '<' not in self.alphabet.all_toks[i]])

    def to_one_hot(self, indices_list):
        idx_tensor = torch.tensor(indices_list, dtype=torch.long, device=self.device)
        return F.one_hot(idx_tensor, num_classes=len(self.alphabet.all_toks)).float()

    def forward_pass(self, pssm_logits, hard=True):
        peptide_soft = F.gumbel_softmax(pssm_logits, tau=0.5, hard=hard, dim=-1)
        
        max_len = 15
        pad_len = max(0, max_len - self.peptide_length)
        
        prefix_idxs = [self.alphabet.cls_idx] + self.mhc_toks + [self.alphabet.mask_idx]
        suffix_idxs = [self.alphabet.eos_idx] + [self.alphabet.padding_idx] * pad_len
        
        lm_seq = torch.cat([self.to_one_hot(prefix_idxs), peptide_soft, self.to_one_hot(suffix_idxs)], dim=0).unsqueeze(0)
        prot_seq = torch.cat([peptide_soft, self.to_one_hot([self.alphabet.padding_idx] * pad_len)], dim=0).unsqueeze(0)
        prot_type = torch.tensor([[1] * self.peptide_length + [0] * pad_len], dtype=torch.long, device=self.device)

        logits = self.model(lm_seq, prot_seq, prot_type)
        if logits.dim() == 3: logits = logits.mean(dim=0)
        return torch.sigmoid(logits.squeeze())

    def calculate_mutation_penalty(self, max_mutations):
        """
        计算软约束惩罚：
        如果预期突变数 > max_mutations，则产生 Loss。
        """
        if self.initial_indices is None:
            return 0.0
            
        # 1. 获取当前 PSSM 的概率分布 (Softmax)
        current_probs = torch.softmax(self.pssm, dim=-1)
        
        # 2. 获取原始氨基酸在当前分布中的概率
        # gather: 提取 initial_indices 对应位置的概率值
        original_probs = current_probs.gather(1, self.initial_indices.unsqueeze(-1)).squeeze()
        
        # 3. 计算“保留概率”的期望值
        expected_kept = original_probs.sum()
        
        # 4. 计算“突变数量”的期望值
        expected_mutations = self.peptide_length - expected_kept
        
        # 5. 如果期望突变数超过限制，应用 ReLU 惩罚
        # 例如：限制 3 个，当前期望突变 3.5 个 -> 惩罚 0.5
        penalty = F.relu(expected_mutations - max_mutations)
        
        return penalty, expected_mutations

    def optimize(self, initial_peptide=None, num_iterations=100, lr=0.1, 
                 mutate_indices=None, max_mutations=None, penalty_weight=2.0):
        
        pep_len = len(initial_peptide) if initial_peptide else self.length
        self.initialize_pssm(initial_peptide, pep_len, mutate_indices)
        
        for param_group in self.optimizer.param_groups: param_group['lr'] = lr

        print(f"\n{'='*60}\n🧬 开始优化 (Smart Mutation V8)\n{'='*60}")
        print(f"Target MHC   : {self.mhc_name}")
        if initial_peptide:
            print(f"Initial Seq  : {initial_peptide}")
            if max_mutations:
                print(f"Constraint   : 最多允许 {max_mutations} 个突变 (Soft Constraint)")
        
        best_score, best_seq = -1.0, ""
        
        pbar = tqdm(range(num_iterations))
        for i in pbar:
            self.optimizer.zero_grad()
            
            # 1. 亲和力 Loss
            score = self.forward_pass(self.pssm)
            affinity_loss = -score 
            
            # 2. 突变约束 Loss (Regularization)
            reg_loss = torch.tensor(0.0, device=self.device)
            mut_count_tensor = torch.tensor(0.0)
            
            if max_mutations is not None and initial_peptide is not None:
                penalty, mut_count_tensor = self.calculate_mutation_penalty(max_mutations)
                reg_loss = penalty * penalty_weight
            
            # 3. 总 Loss
            total_loss = affinity_loss + reg_loss
            total_loss.backward()
            
            # 4. 应用硬性 Mask (如果指定了 mutate_indices)
            if self.grad_mask is not None:
                self.pssm.grad.mul_(self.grad_mask)
            
            self.optimizer.step()
            
            current_score = score.item()
            current_seq = self.get_peptide_string(self.pssm)
            
            if current_score > best_score:
                best_score = current_score
                best_seq = current_seq
            
            # 记录历史
            self.optimization_history["scores"].append(current_score)
            self.optimization_history["sequences"].append(current_seq)
            
            # 进度条显示
            status = {"Score": f"{current_score:.4f}", "Best": f"{best_score:.4f}"}
            if max_mutations:
                status["MutExp"] = f"{mut_count_tensor.item():.2f}" # 期望突变数
            pbar.set_postfix(status)

        print(f"\n✨ 最佳结果: {best_seq} (Score: {best_score:.4f})")
        return {
            "best_peptide": best_seq, 
            "best_score": best_score, 
            "initial_peptide": initial_peptide,
            "mhc": self.mhc_name,
            "history": self.optimization_history
        }

# ================= 5. 主管道 =================
class PeptideOptimizationPipeline:
    def __init__(self, device="cpu", length=9):
        self.device = device
        self.length = length
        _, self.alphabet = esm.pretrained.esm2_t6_8M_UR50D()
        
        # ⚠️ 请确保路径正确
        checkpoints = [f"models/no-flanks/model{i}.ckpt" for i in range(1, 6)]
        print(f"加载模型: {checkpoints} ...")
        valid_checkpoints = [ckpt for ckpt in checkpoints if Path(ckpt).exists()]
        
        if not valid_checkpoints:
             print("❌ 警告: 未找到模型文件，请检查 models/no-flanks/modelX.ckpt")
             # 这里不抛出异常是为了让脚本能跑通逻辑测试，但在生产环境应报错
        
        self.model = EnsembleMunisModel(valid_checkpoints)
        self.model.eval()
        self.model.to(device)
        
        for param in self.model.parameters(): param.requires_grad = False
        for child in self.model.models: patch_model_for_gradient(child)
        print("✓ 模型准备就绪")

    def run(self, mhc, **kwargs):
        optimizer = PSSMOptimizer(self.model, mhc, self.device, self.alphabet, length=self.length)
        return optimizer.optimize(**kwargs)

def parse_indices(indices_str):
    if not indices_str: return None
    try:
        return [int(x.strip()) for x in indices_str.split(",")]
    except ValueError:
        print("Error: Indicies format error.")
        return None

def main():
    parser = argparse.ArgumentParser(description="Munis Peptide Optimizer v8 (Smart Budget)")
    parser.add_argument("--mhc", type=str, default="HLA-A*02:01")
    parser.add_argument("--initial_peptide", type=str, default=None)
    parser.add_argument("--num_iterations", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=0.1)
    parser.add_argument("--output", type=str, default="./results")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    # 互斥参数
    parser.add_argument("--mutate_indices", type=str, default=None, 
                        help="Hard Constraint: 指定仅突变这些索引 (e.g. '0,8')")
    parser.add_argument("--max_mutations", type=float, default=None,
                        help="Soft Constraint: 允许的最大突变数量 (e.g. 3)。自动寻找最佳位点。")
    
    parser.add_argument("--penalty_weight", type=float, default=2.0,
                        help="当突变数量超过限制时，惩罚项的权重。权重越大，约束越严格。")
    
    parser.add_argument("--length", type=int, default=9,
                        help="抗原肽的长度 (默认 9)。如果 initial_peptide 提供了，则以其长度为准。")

    args = parser.parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    mutate_indices = parse_indices(args.mutate_indices)

    pipeline = PeptideOptimizationPipeline(device=args.device, length=args.length)
    
    result = pipeline.run(
        mhc=args.mhc, 
        initial_peptide=args.initial_peptide, 
        num_iterations=args.num_iterations, 
        lr=args.learning_rate,
        mutate_indices=mutate_indices,
        max_mutations=args.max_mutations,
        penalty_weight=args.penalty_weight
    )
    
    with open(Path(args.output) / "optimized_result_v8.json", "w") as f: 
        json.dump(result, f, indent=2)
    print(f"结果已保存")

if __name__ == "__main__":
    main()