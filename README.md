# Sign Language Recognition — Sign Language MNIST

Nhận diện 24 chữ cái ASL (A–Y, trừ J/Z) từ ảnh xám 28×28. Ba hướng được so sánh trên cùng một pipeline đánh giá:

1. **CNN**: baseline CNN nhỏ từ scratch + transfer learning từ backbone pretrained (ResNet50, ConvNeXt-Tiny, ViT-B/16) ở chế độ frozen probe và fine-tune.
2. **Transformer**: Vision Transformer nhỏ train từ scratch (patch 4×4, 6 lớp encoder).
3. **Concept-based**: CBM (concept bottleneck), CEM (concept embedding model), DCR-lite (deep concept reasoner với luật khả vi). Concept được lấy từ đặc tả bàn tay ASL (16 concept nhị phân) trong `src/concepts/spec.py`.

## Cấu trúc

```
data/                      # dataset (không commit)
src/
  data.py                  # load CSV, split stratified 85/15, augmentation, normalization
  train.py                 # harness train/eval thống nhất, log ra results/experiments.csv
  predict.py               # inference từ checkpoint
  concepts/spec.py         # 16 concept ASL + bảng letter -> concept vector
  models/cnn.py            # SmallCNN baseline
  models/backbones.py      # ResNet50 / ConvNeXt-Tiny / ViT-B/16 transfer
  models/vit.py            # CompactViT
  models/concepts.py       # CBM / CEM / DCR-lite
results/experiments.csv    # log mọi thí nghiệm
run_experiments.sh         # chạy toàn bộ ma trận thí nghiệm
```

## Chạy

```bash
# train một mô hình
python3 src/train.py --model cnn --epochs 25 --augment --save --name cnn_baseline

# inference
python3 src/predict.py --ckpt results/checkpoints/cnn_baseline.pt --limit 5

# toàn bộ thí nghiệm
bash run_experiments.sh
```

## Ghi chú về concept labels

Sign MNIST chỉ có nhãn chữ cái, không có nhãn concept. Bộ concept 16 chiều được gán theo mô tả chuẩn của bảng chữ cái ASL (mức lớp), dùng làm pseudo-label để giám sát concept bottleneck. Đây là giới hạn cần lưu ý: concept chưa được gán/kiểm chứng ở mức từng ảnh, nên giải thích concept phản ánh đặc tả chữ cái dự kiến hơn là bằng chứng trực tiếp từ pixel. Các mô hình concept vẫn được đánh giá bằng accuracy, macro-F1 và concept accuracy trên cùng test set.
