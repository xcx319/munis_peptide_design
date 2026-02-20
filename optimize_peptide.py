"""
肽段优化脚本：无侧翼 (No-Flanks) 纯净版
基于 Munis (No-Flanks) 模型的梯度优化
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

# 过滤一些不必要的警告
warnings.filterwarnings("ignore", category=UserWarning)

from munis.model import EnsembleMunisModel, MunisModel
from munis.seqs import SEQUENCES, MIN_LEN
import esm

# ================= 1. 基础补丁 (Monkey Patch) =================
def fix_munis_loading():
    original_load = MunisModel.load_from_checkpoint
    @classmethod
    def patched_load(cls, checkpoint_path, *args, **kwargs):
        kwargs["strict"] = False
        return original_load(checkpoint_path, *args, **kwargs)
    MunisModel.load_from_checkpoint = patched_load

fix_munis_loading()

# ================= 2. 可微分 Soft Embedding =================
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

# ================= 3. 核心修复：处理 Soft Input =================

# --- A. ESM2 Forward (3D Input) ---
def custom_esm_forward(self, tokens, repr_layers=[], need_head_weights=False, return_contacts=False):
    if tokens.ndim == 2:
        padding_mask = tokens.eq(self.padding_idx)
        return self.forward_internal_logic(tokens, padding_mask, repr_layers, need_head_weights, return_contacts)
    
    # 3D Soft Input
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

# --- B. Munis LSTM Encoding (3D Input) ---
def custom_flank_encoding(self, prot, prot_type):
    """
    即使是 No-Flanks 模型，Munis 依然使用 LSTM 处理肽段本身。
    所以这个补丁必须保留，用于计算肽段的 Length。
    """
    if prot.ndim == 2: 
        lengths = (prot != self.prot_embedding.padding_idx).sum(dim=1).cpu()
        x = self.prot_embedding(prot)
    else: 
        # Soft input 长度计算
        pad_probs = prot[:, :, self.prot_embedding.padding_idx]
        lengths = (1.0 - pad_probs).sum(dim=1).long().cpu()
        x = self.prot_embedding(prot)

    if hasattr(self, 'type_embedding'):
        x = x + self.type_embedding(prot_type)

    lengths = torch.clamp(lengths, min=1)
    x_packed = torch.nn.utils.rnn.pack_padded_sequence(
        x, lengths, batch_first=True, enforce_sorted=False
    )
    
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

# ================= 4. 优化器类 (去除了 Flank 逻辑) =================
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
        
        # 屏蔽特殊字符
        self.valid_mask_indices = []
        for i, tok in enumerate(self.alphabet.all_toks):
            if '<' not in tok and tok not in ['.', '-', 'X', 'B', 'U', 'Z', 'O']:
                self.valid_mask_indices.append(i)
        
        self.optimization_history = {"scores": [], "sequences": []}

    def initialize_pssm(self, peptide=None, length=9):
        length = self.length
        vocab_size = len(self.alphabet.all_toks)
        if peptide:
            logits = torch.randn(len(peptide), vocab_size, device=self.device) * 0.1
            toks = self.alphabet.encode(peptide)
            for i, t in enumerate(toks): logits[i, t] += 5.0
            length = len(peptide)
        else:
            logits = torch.randn(length, vocab_size, device=self.device)

        full_mask = torch.ones(vocab_size, device=self.device) * -1e9
        full_mask[self.valid_mask_indices] = 0
        logits = logits + full_mask.unsqueeze(0)

        self.pssm = logits.detach().requires_grad_(True)
        self.peptide_length = length
        self.optimizer = torch.optim.Adam([self.pssm], lr=0.1) 
        print(f"✓ PSSM 初始化完成: Length={length}")

    def get_peptide_string(self, pssm_logits):
        indices = pssm_logits.argmax(dim=-1).cpu().tolist()
        return "".join([self.alphabet.all_toks[i] for i in indices if '<' not in self.alphabet.all_toks[i]])

    def to_one_hot(self, indices_list):
        idx_tensor = torch.tensor(indices_list, dtype=torch.long, device=self.device)
        return F.one_hot(idx_tensor, num_classes=len(self.alphabet.all_toks)).float()

    def forward_pass(self, pssm_logits, hard=True):
        """纯净的前向传播 (No Flanks)"""
        peptide_soft = F.gumbel_softmax(pssm_logits, tau=0.5, hard=hard, dim=-1)
        max_len = 15
        pad_len = max(0, max_len - self.peptide_length)
        
        # 1. LM Input: [CLS] MHC [MASK] PEPTIDE [EOS] [PAD]
        prefix_idxs = [self.alphabet.cls_idx] + self.mhc_toks + [self.alphabet.mask_idx]
        suffix_idxs = [self.alphabet.eos_idx] + [self.alphabet.padding_idx] * pad_len
        lm_seq = torch.cat([self.to_one_hot(prefix_idxs), peptide_soft, self.to_one_hot(suffix_idxs)], dim=0).unsqueeze(0)

        # 2. Prot Input: PEPTIDE + PAD (不再包含 Left/Right Flanks)
        # 即使是 no-flanks 模型，通常也会把 padding 补齐
        pad_idxs = [self.alphabet.padding_idx] * pad_len
        prot_seq = torch.cat([peptide_soft, self.to_one_hot(pad_idxs)], dim=0).unsqueeze(0)

        # 3. Prot Type
        # Peptide 部分为 1，Padding 部分为 0
        prot_type_list = [1] * self.peptide_length + [0] * pad_len
        prot_type = torch.tensor([prot_type_list], dtype=torch.long, device=self.device)

        logits = self.model(lm_seq, prot_seq, prot_type)
        if logits.dim() == 3: logits = logits.mean(dim=0)
        return torch.sigmoid(logits.squeeze())

    def optimize(self, initial_peptide=None, num_iterations=100, lr=0.1, **kwargs):
        pep_len = len(initial_peptide) if initial_peptide else self.max_peptide_len
        self.initialize_pssm(initial_peptide, pep_len)
        for param_group in self.optimizer.param_groups: param_group['lr'] = lr

        print(f"\n{'='*60}\n🧬 开始优化 (No-Flanks Mode)\n{'='*60}")
        print(f"MHC: {self.mhc_name}")
        
        best_score, best_seq = -1.0, ""
        
        pbar = tqdm(range(num_iterations))
        for i in pbar:
            self.optimizer.zero_grad()
            score = self.forward_pass(self.pssm)
            loss = -score 
            loss.backward()
            self.optimizer.step()
            
            current_score = score.item()
            current_seq = self.get_peptide_string(self.pssm)
            if current_score > best_score:
                best_score = current_score
                best_seq = current_seq
            
            self.optimization_history["scores"].append(current_score)
            self.optimization_history["sequences"].append(current_seq)
            pbar.set_postfix({"Score": f"{current_score:.4f}", "Best": f"{best_score:.4f}"})

        print(f"\n✨ 最佳结果: {best_seq} (Score: {best_score:.4f})")
        return {"best_peptide": best_seq, "best_score": best_score, "history": self.optimization_history}

# ================= 5. 主管道 =================
class PeptideOptimizationPipeline:
    def __init__(self, device="cpu", length=9):
        self.device = device
        self.length = length
        _, self.alphabet = esm.pretrained.esm2_t6_8M_UR50D()
        
        # ⚠️ 关键修改：加载 no-flanks 模型
        checkpoints = [f"models/no-flanks/model{i}.ckpt" for i in range(1, 6)]
        print(f"加载无侧翼 (No-Flanks) 模型: {checkpoints} ...")
        
        self.model = EnsembleMunisModel(checkpoints)
        self.model.eval()
        self.model.to(device)
        
        for param in self.model.parameters(): param.requires_grad = False
        
        # Patch Sub-models
        for child in self.model.models:
             patch_model_for_gradient(child)
             
        print("✓ 模型准备就绪")

    def run(self, **kwargs):
        optimizer = PSSMOptimizer(self.model, kwargs.get("mhc"), self.device, self.alphabet, length=self.length)
        run_kwargs = copy.deepcopy(kwargs)
        if "mhc" in run_kwargs: del run_kwargs["mhc"]
        return optimizer.optimize(**run_kwargs)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mhc", type=str, default="HLA-A*02:01")
    parser.add_argument("--initial_peptide", type=str, default=None)
    parser.add_argument("--num_iterations", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=0.1)
    parser.add_argument("--output", type=str, default="./results")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--length", type=int, default=9)

    args = parser.parse_args()
    Path(args.output).mkdir(exist_ok=True)

    pipeline = PeptideOptimizationPipeline(device=args.device, length=args.length)
    result = pipeline.run(mhc=args.mhc, initial_peptide=args.initial_peptide, num_iterations=args.num_iterations, lr=args.learning_rate)
    
    out_path = Path(args.output) / "optimized_result.json"
    with open(out_path, "w") as f: json.dump(result, f, indent=2)
    print(f"结果已保存至: {out_path}")

if __name__ == "__main__":
    main()