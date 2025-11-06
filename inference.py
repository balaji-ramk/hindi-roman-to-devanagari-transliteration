import os
import argparse
import math
import torch
import torch.nn as nn
from datasets import load_dataset


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() *
                        -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x):
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)

class SmallTransformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size,
                 d_model=128, nhead=2, num_layers=4,
                 dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.src_embed = nn.Embedding(src_vocab_size, d_model, padding_idx=0)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model, padding_idx=0)
        self.pos_enc   = PositionalEncoding(d_model, dropout)
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.out_proj = nn.Linear(d_model, tgt_vocab_size)

    def generate_square_subsequent_mask(self, sz, device):
        return torch.triu(torch.ones(sz, sz, device=device), diagonal=1).bool()

    def forward(self, src, tgt, src_key_padding_mask, tgt_key_padding_mask):
        device = src.device
        src_emb = self.pos_enc(self.src_embed(src)).transpose(0,1)  # [S,B,D]
        tgt_emb = self.pos_enc(self.tgt_embed(tgt)).transpose(0,1)  # [T,B,D]
        tgt_mask = self.generate_square_subsequent_mask(tgt_emb.size(0), device)
        out = self.transformer(
            src_emb, tgt_emb,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )  # [T,B,D]
        return self.out_proj(out).transpose(0,1)  # [B,T,V_tgt]


def build_vocabs_from_parquet(parquet_path, max_len=64):
    ds = load_dataset("parquet", data_files=parquet_path, split="train")
    src_chars = set(); tgt_chars = set()
    for ex in ds:
        s, t = ex["english word"], ex["native word"]
        if 1 < len(s) <= max_len and 1 < len(t) <= max_len:
            src_chars.update(s)
            tgt_chars.update(t)
    src2i = {c: i+3 for i, c in enumerate(sorted(src_chars))}
    tgt2i = {c: i+3 for i, c in enumerate(sorted(tgt_chars))}
    for d in (src2i, tgt2i):
        d["<pad>"], d["<bos>"], d["<eos>"] = 0, 1, 2
    return src2i, tgt2i

def load_vocab_from_model(model_path):
    """Load vocabulary from the model's corresponding vocab file."""
    vocab_path = model_path.replace(".pt", "_vocab.pth")
    if os.path.exists(vocab_path):
        bundle = torch.load(vocab_path, map_location="cpu")
        print(f"Loaded vocab from {vocab_path}")
        if "languages" in bundle:
            print(f"Model trained on languages: {', '.join(bundle['languages'])}")
        return bundle["src2i"], bundle["tgt2i"]
    else:
        raise FileNotFoundError(
            f"Vocabulary file not found: {vocab_path}\n"
            f"Make sure the model was trained with the updated train.py script."
        )


def load_or_build_vocab(parquet_path, vocab_dir="vocab"):
    """Legacy function for backward compatibility."""
    os.makedirs(vocab_dir, exist_ok=True)
    vocab_path = os.path.join(vocab_dir, "vocab.pth")
    if os.path.exists(vocab_path):
        bundle = torch.load(vocab_path, map_location="cpu")
        print(f"Loaded vocab from {vocab_path}")
        return bundle["src2i"], bundle["tgt2i"]
    else:
        print("Building vocab from Parquet, this may take a moment...")
        src2i, tgt2i = build_vocabs_from_parquet(parquet_path)
        torch.save({"src2i": src2i, "tgt2i": tgt2i}, vocab_path)
        print(f"Saved vocab to {vocab_path}")
        return src2i, tgt2i


def greedy_decode(model, src_ids, src_mask, tgt2i, i2tgt, max_len=64):
    """
    Greedy decoding for transliteration.
    
    Args:
        model: The trained model
        src_ids: Source token IDs [1, src_len]
        src_mask: Source padding mask [1, src_len]
        tgt2i: Target vocabulary (char to index)
        i2tgt: Inverse target vocabulary (index to char)
        max_len: Maximum decoding length
    """
    device = src_ids.device
    bos_id = tgt2i["<bos>"]
    eos_id = tgt2i["<eos>"]
    pad_id = tgt2i["<pad>"]
    
    ys = torch.tensor([[bos_id]], device=device)
    
    for _ in range(max_len):
        tgt_mask = ys == pad_id
        out = model(src_ids, ys, src_mask, tgt_mask)
        next_id = int(out[0, -1].argmax())
        ys = torch.cat([ys, torch.tensor([[next_id]], device=device)], dim=1)
        if next_id == eos_id:
            break

    chars = []
    for idx in ys[0].tolist()[1:]:
        if idx == eos_id:
            break
        chars.append(i2tgt.get(idx, ""))
    return "".join(chars)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive transliteration inference")
    parser.add_argument("--model_path", default="hin_xlit_small.pt",
                        help="Path to trained model")
    parser.add_argument("--parquet_path", default=None,
                        help="(Legacy) Path to parquet for vocab building")
    parser.add_argument("--vocab_dir", default="vocab",
                        help="(Legacy) Directory for vocab cache")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to run inference on")
    args = parser.parse_args()

    # Try to load vocab from model file first (new method)
    try:
        src2i, tgt2i = load_vocab_from_model(args.model_path)
    except FileNotFoundError as e:
        print(f"Warning: {e}")
        if args.parquet_path:
            print("Falling back to legacy vocab loading...")
            src2i, tgt2i = load_or_build_vocab(args.parquet_path, args.vocab_dir)
        else:
            print("Error: No vocabulary found and no parquet_path provided.")
            print("Please provide --parquet_path for legacy models.")
            exit(1)
    
    i2tgt = {i: c for c, i in tgt2i.items()}

    model = SmallTransformer(
        src_vocab_size=len(src2i),
        tgt_vocab_size=len(tgt2i),
        d_model=128, nhead=2, num_layers=4, dim_feedforward=512, dropout=0.1
    ).to(args.device)
    model.load_state_dict(torch.load(args.model_path, map_location=args.device))
    model.eval()

    print("\n" + "="*60)
    print("Interactive Transliteration")
    print("="*60)
    print("Type romanized text (or 'quit' to exit)")
    print()
    
    while True:
        try:
            text = input("> ").strip()
            if not text or text.lower() in ("quit", "exit", "q"):
                break
            
            # Encode input
            ids = [src2i.get(c, src2i["<pad>"]) for c in text]
            src_ids = torch.tensor([[src2i["<bos>"]] + ids + [src2i["<eos>"]]],
                                   device=args.device)
            src_mask = src_ids == src2i["<pad>"]
            
            # Decode
            with torch.no_grad():
                out = greedy_decode(model, src_ids, src_mask, tgt2i, i2tgt)
            
            print("→", out)
            print()
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")
            continue
