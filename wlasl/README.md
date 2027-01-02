# WLASL100 — dữ liệu & tiền xử lý keypoint

Bước 1–2 trong plan video. Dùng **official split** từ `nslt_100.json` (train/val/test theo `video_id`), metadata gốc `WLASL_v0.3.json`, danh sách lớp `wlasl_class_list.txt`.

## Nguồn dữ liệu

- Metadata: tải từ repo chính thức `dxli94/WLASL` vào `meta/`.
- Video: tải bản đã tiền xử lý `wlasl-processed` trên Kaggle (12k video `.mp4` có sẵn) về `meta/wlasl-processed.zip`, giải nén video vào `videos/<video_id>.mp4`.
- Video nào thiếu trong bản processed: `download_missing.py` dùng `yt-dlp` tải từ YouTube theo URL gốc.

## Pipeline

```bash
# 1. Tạo manifest WLASL100 + kiểm tra tỷ lệ video có sẵn
python3 wlasl/build_manifest.py

# 2. Trích keypoint (MediaPipe Holistic) -> keypoints/<video_id>.npy, shape (T, 155)
python3 wlasl/extract_keypoints.py --num-frames 16
```

## Định dạng keypoint

`(T, 155)` float32, chuẩn hoá theo tâm vai và khoảng cách hai vai:
- tay trái 21×3, tay phải 21×3
- pose thân trên: mũi, 2 vai, 2 khuỷu, 2 cổ tay, 2 hông (9×3)
- cờ hiện diện bàn tay trái/phải (2)

Video không có bàn tay sẽ có hand block = 0 và flag = 0 để model học bỏ qua.

## Ghi chú

- Bản processed trên Kaggle có ~12k/21k video; các video thiếu có thể tải bằng yt-dlp nhưng nhiều link YouTube đã chết. Tỷ lệ thực tế theo từng split được in ra khi chạy `build_manifest.py`.
- Metric đánh giá: top-1 / top-5, báo cả instance-level và class-level (macro), kèm per-class.
