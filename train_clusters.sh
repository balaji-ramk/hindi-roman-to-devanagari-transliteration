#!/bin/bash
# Helper script to train all three language clusters

echo "=========================================="
echo "Training Clustered Transliteration Models"
echo "=========================================="
echo ""

# Default parameters
EPOCHS=10
BATCH_SIZE=64
D_MODEL=128
NHEAD=2
LAYERS=4
FFN_DIM=512

# Parse command line arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    --epochs)
      EPOCHS="$2"
      shift 2
      ;;
    --batch_size)
      BATCH_SIZE="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1"
      echo "Usage: $0 [--epochs N] [--batch_size N]"
      exit 1
      ;;
  esac
done

echo "Training parameters:"
echo "  Epochs: $EPOCHS"
echo "  Batch size: $BATCH_SIZE"
echo ""

# Train Cluster 1: Indo-Aryan
echo "=========================================="
echo "Training Cluster 1: Indo-Aryan Languages"
echo "=========================================="
python train.py \
  --languages asm,ben,gom,guj,hin,mai,mar,nep,pan \
  --save_path cluster1_indo_aryan.pt \
  --epochs $EPOCHS \
  --batch_size $BATCH_SIZE \
  --d_model $D_MODEL \
  --nhead $NHEAD \
  --layers $LAYERS \
  --ffn_dim $FFN_DIM

if [ $? -ne 0 ]; then
  echo "Error training Cluster 1"
  exit 1
fi

echo ""
echo "Cluster 1 training complete!"
echo ""

# Train Cluster 2: Dravidian
echo "=========================================="
echo "Training Cluster 2: Dravidian Languages"
echo "=========================================="
python train.py \
  --languages kan,mal,mni,ori,san,sin,tam,tel \
  --save_path cluster2_dravidian.pt \
  --epochs $EPOCHS \
  --batch_size $BATCH_SIZE \
  --d_model $D_MODEL \
  --nhead $NHEAD \
  --layers $LAYERS \
  --ffn_dim $FFN_DIM

if [ $? -ne 0 ]; then
  echo "Error training Cluster 2"
  exit 1
fi

echo ""
echo "Cluster 2 training complete!"
echo ""

# Train Cluster 3: Perso-Arabic
echo "=========================================="
echo "Training Cluster 3: Perso-Arabic Script"
echo "=========================================="
python train.py \
  --languages kas,snd,urd \
  --save_path cluster3_perso_arabic.pt \
  --epochs $EPOCHS \
  --batch_size $BATCH_SIZE \
  --d_model $D_MODEL \
  --nhead $NHEAD \
  --layers $LAYERS \
  --ffn_dim $FFN_DIM

if [ $? -ne 0 ]; then
  echo "Error training Cluster 3"
  exit 1
fi

echo ""
echo "Cluster 3 training complete!"
echo ""

# Summary
echo "=========================================="
echo "All clusters trained successfully!"
echo "=========================================="
echo ""
echo "Models saved:"
echo "  - cluster1_indo_aryan.pt (+ cluster1_indo_aryan_vocab.pth)"
echo "  - cluster2_dravidian.pt (+ cluster2_dravidian_vocab.pth)"
echo "  - cluster3_perso_arabic.pt (+ cluster3_perso_arabic_vocab.pth)"
echo ""
echo "To test inference:"
echo "  python inference.py --model_path cluster1_indo_aryan.pt"
echo "  python inference.py --model_path cluster2_dravidian.pt"
echo "  python inference.py --model_path cluster3_perso_arabic.pt"
echo ""

