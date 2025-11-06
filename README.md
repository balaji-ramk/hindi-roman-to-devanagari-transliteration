# Indic Language Transliteration - Roman to Native Scripts

A character-level sequence-to-sequence transliteration model supporting multiple Indic languages, organized into three linguistic clusters.

## Acknowledgements
Greatly inspired by AI4Bharat's IndicXlit model (cited below). I tried replicating their architecture, but with a slightly simpler approach, reducing number of hidden layers, etc. to lower the parameter count. I also tried to do this blind, only referenced their paper for the theory and explanation, and tried to replicate the training and inference code on my own. This was largely a learning experiment, and I suggest to most people that they use [AI4Bharat/IndicXlit](https://github.com/AI4Bharat/IndicXlit) for any serious use-cases.

### Key Differences
| Aspect | My Model | AI4Bharat's Model | Justification |
|-------|----------|------------------|---------------|
| Architecture | Simpler, fewer layers | Larger, more complex | Wanted to reduce parameters for efficiency and learning |
| Language Support | Clustered multilingual | Single multilingual model | Grouped by linguistic/script similarity for better performance |
| Direction | Roman → Native only | Bidirectional | Roman → Native felt more practical as most people are exposed to QWERTY keyboards |

## Language Clusters

The project supports three language clusters based on linguistic and script similarities:

### Cluster 1: Indo-Aryan (Devanagari and related)
`asm` (Assamese), `ben` (Bengali), `gom` (Konkani), `guj` (Gujarati), `hin` (Hindi), `mai` (Maithili), `mar` (Marathi), `nep` (Nepali), `pan` (Punjabi)

### Cluster 2: Dravidian
`kan` (Kannada), `mal` (Malayalam), `mni` (Manipuri), `ori` (Oriya), `san` (Sanskrit), `sin` (Sinhala), `tam` (Tamil), `tel` (Telugu)

### Cluster 3: Perso-Arabic Script
`kas` (Kashmiri), `snd` (Sindhi), `urd` (Urdu)

## Use of LLMs
I have tried to minimize the use of LLMs while coding this out, as I wanted this to be a learning endeavour. The primary use of LLMs was in Document Question-Answering (DQA), using a locally run Qwen2.5 Instruct 1M. This is because it makes reading the paper easier to begin with, and lets me have a grasp of a summary before I go into the paper myself.
Further, I also used the same for explaining to me certain tasks, but I tried to replicate the code myself rather than copy-pasting.

Please let me know if you have any advice or thoughts on this, as I would love to leverage LLMs in a way that makes me more efficient, but doesn't hinder the learning process.

## How to Run

### Quick Start

1. **Clone this repo and move into the directory:**
   ```bash
   git clone https://github.com/balaji-ramk/hindi-roman-to-devanagari-transliteration.git
   cd hindi-roman-to-devanagari-transliteration
   ```

2. **Prepare the data:**
   
   Download data for a specific cluster:
   ```bash
   # Cluster 1: Indo-Aryan languages
   python prepare_data.py --cluster cluster1
   
   # Cluster 2: Dravidian languages
   python prepare_data.py --cluster cluster2
   
   # Cluster 3: Perso-Arabic script languages
   python prepare_data.py --cluster cluster3
   ```
   
   Or download specific languages:
   ```bash
   python prepare_data.py --languages hin,ben,tam
   ```

3. **Train the model:**
   
   Train on Cluster 1 (Indo-Aryan):
   ```bash
   python train.py --languages asm,ben,gom,guj,hin,mai,mar,nep,pan \
                   --save_path cluster1_model.pt \
                   --epochs 10 --batch_size 64
   ```
   
   Train on Cluster 2 (Dravidian):
   ```bash
   python train.py --languages kan,mal,mni,ori,san,sin,tam,tel \
                   --save_path cluster2_model.pt \
                   --epochs 10 --batch_size 64
   ```
   
   Train on Cluster 3 (Perso-Arabic):
   ```bash
   python train.py --languages kas,snd,urd \
                   --save_path cluster3_model.pt \
                   --epochs 10 --batch_size 64
   ```
   
   Or train on a single language (e.g., Hindi only):
   ```bash
   python train.py --languages hin --save_path hin_model.pt
   ```

4. **Run inference:**
   ```bash
   python inference.py --model_path cluster1_model.pt
   ```
   
   The vocabulary is automatically loaded from the model's corresponding `_vocab.pth` file.

### Arguments for `prepare_data.py`

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--languages` | str | hin | Comma-separated language codes (e.g., 'hin,ben,tam') |
| `--output_dir` | str | data | Directory to save the parquet files |
| `--max_samples` | int | None | Maximum samples per split (for testing) |
| `--cluster` | str | None | Download predefined cluster: cluster1, cluster2, cluster3, or all |

### Arguments for `train.py`

| Argument | Type | Default | Description |
|---------|------|---------|-------------|
| `--languages` | str | hin | Comma-separated language codes (e.g., 'asm,ben,gom,guj,hin,mai,mar,nep,pan') |
| `--batch_size` | int | 64 | Batch size for training |
| `--epochs` | int | 10 | Number of epochs |
| `--lr` | float | 1e-3 | Learning rate |
| `--d_model` | int | 128 | Embedding dimension |
| `--nhead` | int | 2 | Number of attention heads |
| `--layers` | int | 4 | Number of transformer layers |
| `--ffn_dim` | int | 512 | Feedforward layer size |
| `--dropout` | float | 0.1 | Dropout rate |
| `--max_len` | int | 64 | Max token length |
| `--save_path` | str | hin_xlit_small.pt | Path to save the model |

### Arguments for `inference.py`

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--model_path` | str | hin_xlit_small.pt | Path to trained model |
| `--parquet_path` | str | None | (Legacy) Path to parquet for vocab building |
| `--vocab_dir` | str | vocab | (Legacy) Directory for vocab cache |
| `--device` | str | cuda/cpu | Device to run inference on |

## Project Structure

```
.
├── train.py              # Training script with multi-language support
├── inference.py          # Interactive inference script
├── prepare_data.py       # Data download and preparation script
├── data/                 # Directory for parquet files (created by prepare_data.py)
│   ├── hin_train.parquet
│   ├── hin_valid.parquet
│   └── ...
├── vocab/                # Legacy vocabulary cache directory
├── hin_xlit_small.pt     # Trained model weights
└── hin_xlit_small_vocab.pth  # Vocabulary file (auto-generated during training)
```

## Results
\[TO BE ADDED]

## Future Work
\[TO BE ADDED]

## References & Citations
- [AI4Bharat IndicXlit (Model)](https://github.com/AI4Bharat/IndicXlit) - Model architecture and training methods greatly inspired from here. [Paper](https://arxiv.org/abs/2205.03018).
- [AI4Bharat Aksharantar (Dataset)](https://huggingface.co/datasets/ai4bharat/Aksharantar) - Multilingual transliteration dataset covering 20 Indic languages with 26M+ transliteration pairs.

```bibtex
@article{Madhani2022AksharantarTB,
  title={Aksharantar: Towards building open transliteration tools for the next billion users},
  author={Yash Madhani and Sushane Parthan and Priyanka A. Bedekar and Ruchi Khapra and Vivek Seshadri and Anoop Kunchukuttan and Pratyush Kumar and Mitesh M. Khapra},
  journal={ArXiv},
  year={2022},
  volume={abs/2205.03018}
}
```

(I'm not too sure how to cite in a readme.md for github, have pasted the citation anyway)
