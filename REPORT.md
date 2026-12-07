# Cao Duy Minh (2A202603988) · Lab N20 · Train tốt hơn, chứng minh trung thực

## 1. Bài toán và dữ liệu

- **Model:** `yolo26n.pt` (Ultralytics 8.4.226, pretrained COCO), phát hiện vật thể.
- **Dữ liệu:** `construction-ppe` (ảnh công trường, 12 lớp: helmet, gloves, vest, boots, goggles, Person, no_helmet, no_goggle, no_gloves, no_boots, forklift, no_vest), nguồn Ultralytics, license **CC BY 4.0**. Tải bằng `tools/prepare_data.py --source construction-ppe`.
- **Chia dữ liệu:** `prepare_data.py` chia lại 600 / 200 / 200 ảnh (train / val / test); log ghi "1000 groups (1000 images) -> train 600, val 200, test 200", mỗi ảnh là một nhóm riêng nên không ảnh nào nằm ở hai split. Bộ này không có video hay buổi chụp lặp nên chia theo ảnh là đủ.
- **Metric:** mAP50-95 (chính) và recall (phụ, trung bình các lớp), kèm mAP50 và precision. Mọi số lấy từ `runs/<run>/eval_val.json` (val) hoặc `eval_test.json` (test).
- **Người dùng và lỗi đắt hơn:** giám sát an toàn lao động trên công trường. Bỏ sót một vi phạm (người không đội mũ, không mặc áo phản quang) nguy hiểm hơn một cảnh báo nhầm, nên mục 6 chọn ngưỡng theo recall.

## 2. Baseline

- Cấu hình: `yolo26n`, 20 epoch, `imgsz=416`, batch 16, workers 4, `seed` theo tên run, **optimizer=AdamW lr0=0.002** đặt tay (log ghi `optimizer: AdamW(lr=0.002, ...)`). LR đỉnh thực tế sau warmup là 0.0016 vì lịch linear đã giảm ngay trong lúc warmup (`runs/base_s0/results.csv`, cột `lr/pg0`).
- Thiết bị: MacBook **M1 Pro (MPS)**, PyTorch 2.15.0. Một run mất khoảng **7.8 phút** khi máy rảnh (base_s0). Các run seed 1 và 2 chậm hơn (10 đến 19 phút) vì máy bị tiến trình khác chiếm tải, không do cấu hình.
- Val của base_s0: **mAP50-95 0.4087**, mAP50 0.6196, precision 0.8732, recall 0.5598. Ba seed của baseline: 0.4087 / 0.4191 / 0.4157.
- Lệnh chạy lại: `./run_grid.sh stage1`, hoặc riêng baseline: `python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml epochs=20 imgsz=416 batch=16 optimizer=AdamW lr0=0.002 workers=4 seed=0` rồi `python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml`.
- **Lệch so với ví dụ của README (30 epoch, imgsz 640):** tôi đo trước 1 epoch trên máy này: 30.5 giây/epoch ở imgsz 416, đã gồm val (cột `time` của `results.csv` lượt đo). Để toàn bộ lab (nhiều run, nhiều seed) vừa ngân sách khoảng 2 giờ máy, tôi dùng 20 epoch ở 416 thay vì 30 epoch ở 640. Đây là một hạn chế (mục 8): model chưa hội tụ hẳn.

## 3. Chẩn đoán

![Đường cong train và val của base_s0](runs/base_s0/n20_curves.png)

- **Chưa hội tụ (underfit nhẹ), không overfit.** Ở base_s0, train box loss giảm từ 1.89 xuống 1.43; val box loss giảm từ 2.28 xuống 1.38 và từ epoch 12 luôn thấp hơn train; val mAP50-95 vẫn tăng đến epoch cuối (0.406 ở epoch 19, 0.409 ở epoch 20; `plots.py` báo "still climbing, more epochs should pay"). Val loss không tăng lại nên không có dấu hiệu overfit. LR không quá cao: loss giảm đều, không dao động.
- **Lỗi theo lớp** (`runs/base_s0/eval_val_perclass.json`, `model.val` trên base_s0, mAP50-95 từng lớp): Person 0.710 và vest 0.582 tốt nhất; goggles 0.306, no_helmet 0.285, no_gloves 0.290 yếu; **no_goggle 0.001** (68 instance trong val, recall 0.0: model gần như không bao giờ dự đoán đúng lớp này). Các lớp "no_*" và vật nhỏ (goggles, gloves, boots) khó hơn.
- **Ảnh lỗi trên val** (cùng 16 ảnh; nhãn thật rồi dự đoán của base_s0):

![Nhãn thật trên val, base_s0](figures/base_s0_val_labels.jpg)
![Dự đoán trên val, base_s0](figures/base_s0_val_pred.jpg)

  Trong ảnh dự đoán, các hộp `no_goggle` (màu vàng chanh ở ảnh nhãn) vắng hoàn toàn; nhiều hộp `no_helmet`, `no_vest` bị bỏ sót hoặc đổi thành `helmet`, `vest` khi người bị che hoặc ở xa; hộp goggles, gloves nhỏ bị lệch hoặc trùng nhiều hộp.
- **Giả thuyết kiểm được:**
  - H1: lịch linear decay làm LR rơi sớm khi model chưa hội tụ; giữ LR cao rồi giảm ở cuối (WSD) sẽ tốt hơn.
  - H2: ánh sáng và màu trên công trường biến thiên rộng (trong nhà, ngoài trời, ngược sáng), nên `hsv_v`, `hsv_s` lớn hơn giúp tổng quát hóa.
  - H3: fine-tune toàn bộ ngay từ đầu làm hỏng đặc trưng pretrained với 600 ảnh; LP-FT (đóng băng backbone trước) sẽ tốt hơn.

## 4. Thí nghiệm

Hai metric: **mAP50-95** (chính) và **recall** (phụ), cả hai trên val 200 ảnh. Mỗi kỹ thuật đổi một yếu tố so với baseline, cùng seed 0 (riêng LP-FT xem ghi chú). Phút lấy từ `run.json`. Seed 1 và 2 chỉ chạy cho baseline và cấu hình chốt (hsv).

| Run | Thay đổi so với baseline | Giả thuyết kiểm | Metric chính trên val (mAP50-95) | Metric phụ trên val (recall) | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | — (AdamW lr0=0.002, linear) | — | 0.4087 | 0.5598 | 7.8 | mốc so sánh |
| wsd_s0 | `--schedule wsd --decay 0.2` | H1 | 0.4087 | 0.5594 | 7.6 | bằng baseline (mAP +0.0000, recall -0.0004): lịch LR không phải nút thắt |
| hsv_s0 | `hsv_v=0.6 hsv_s=0.9` | H2 | 0.4115 | 0.5616 | 7.8 | nhỉnh nhất (+0.0028 mAP, +0.0018 recall), nằm trong nhiễu của một seed |
| lpft_s0 | `--lpft 5 --freeze-layers 10` (5 epoch đóng băng, 15 epoch sau với lr0 x0.1) | H3 | 0.3776 | 0.5296 | 8.4 | **tệ hơn** (-0.0311 mAP, -0.0302 recall) |
| base_s1 | seed 1 | — | 0.4191 | 0.5685 | 19.3 | ghép cặp với hsv_s1 |
| hsv_s1 | seed 1 | H2 | 0.4185 | 0.5737 | 10.1 | mAP -0.0005, recall +0.0053 |
| base_s2 | seed 2 | — | 0.4157 | 0.5686 | 18.4 | ghép cặp với hsv_s2 |
| hsv_s2 | seed 2 | H2 | 0.4201 | 0.5641 | 17.8 | mAP +0.0044, recall -0.0045 |

Giải thích ngắn:
- **wsd:** với 20 epoch, linear và WSD cho cùng mAP đến 4 chữ số; cls loss cuối của wsd_s0 (train 0.867, val 0.840) hơi thấp hơn baseline (0.883, 0.846) nhưng không đổi thành mAP. H1 bị bác bỏ trong phạm vi thí nghiệm này.
- **hsv:** chỉ tăng nhẹ, đúng chiều giả thuyết, nhưng không vượt nhiễu giữa các seed (mục 5). Val 200 ảnh không đủ để đo riêng điều kiện ánh sáng.
- **lpft:** tệ rõ nhất. Kỹ thuật này đổi **nhiều thứ cùng lúc** (đóng băng 5 epoch, rồi 15 epoch với lr0 nhỏ 10 lần là 0.0002), nên cái làm tụt có thể là LR nhỏ và ít epoch học đầy đủ chứ không riêng việc đóng băng. Với model chưa hội tụ như mục 3, mất 5 epoch học là thiệt hại lớn. Tôi không tách thêm run, nên chỉ kết luận "LP-FT cấu hình này không giúp trong ngân sách 20 epoch".
- Chi phí: mọi run khoảng 8 phút khi máy rảnh, không kỹ thuật nào đắt hơn baseline đáng kể. Tôi không dùng `model.tune()`.

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: hsv

Chọn hsv theo val ở seed 0 (mAP50-95 cao nhất và recall cao nhất; không dùng test), rồi chạy thêm seed 1 và 2 cho cả baseline và hsv (3 cặp cùng seed). Output `compare.py` (kèm `runs/compare_*.json`):

```text
metric: map50_95 (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.4087  B 0.4115  B-A +0.0028
  seed 1:  A 0.4191  B 0.4185  B-A -0.0005
  seed 2:  A 0.4157  B 0.4201  B-A +0.0044
mean B-A +0.0022   [min, max] of 3 paired differences [-0.0005, +0.0044] (too few seeds for a CI)   sign-flip p = 0.500 (smallest possible with n=3: 0.250)
verdict: not enough evidence either way: the interval crosses 0 (this is NOT 'the same')

metric: recall (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.5598  B 0.5616  B-A +0.0017
  seed 1:  A 0.5685  B 0.5737  B-A +0.0053
  seed 2:  A 0.5686  B 0.5641  B-A -0.0045
mean B-A +0.0008   [min, max] of 3 paired differences [-0.0045, +0.0053] (too few seeds for a CI)   sign-flip p = 0.750 (smallest possible with n=3: 0.250)
verdict: not enough evidence either way: the interval crosses 0 (this is NOT 'the same')
```

Kiểm thêm: mAP50 hiệu +0.0011 / +0.0024 / +0.0030 (hsv hơn trên cả 3 cặp, nhưng p nhỏ nhất có thể với 3 seed là 0.25 nên chưa phải bằng chứng). Precision: hiệu trung bình -0.0065, khoảng [-0.0370, +0.0099] cắt 0 (ở seed 1, precision hsv thấp hơn 0.037).

Đọc đúng mức: khoảng hiệu mAP50-95 là [-0.0005, +0.0044] **cắt 0**, recall [-0.0045, +0.0053] cũng cắt 0. Câu đúng là "**chưa đủ bằng chứng** rằng hsv tốt hơn baseline", không phải "hai cấu hình bằng nhau". Hướng chung hơi dương (trung bình +0.0022 mAP), nhưng nhỏ hơn nhiều so với độ dao động giữa các seed của riêng baseline (0.4087 đến 0.4191, chênh 0.0104). Không có chuyện đổi cái này lấy cái kia: recall trung bình không giảm (+0.0008). Kết luận của tôi: hsv là một lợi ích nhỏ có thể có, không phải cải thiện đã chứng minh.

![mAP50-95 val từng run](runs/val_bars.png)

## 6. Ngưỡng

- **Quy tắc:** bài này có ngưỡng confidence riêng. Tôi chạy `tools/calibrate.py` trên **val** của hsv_s0 và chọn quy tắc **recall >= 0.6** (`--rule recall --target 0.6`), vì ở mục 1 bỏ sót vi phạm an toàn đắt hơn cảnh báo nhầm.
- **Kết quả trên val (hsv_s0):** ngưỡng **0.2002** cho precision 0.75 và recall 0.60 (`runs/hsv_s0/threshold.json`, `chosen.conf = 0.2002`). Quy tắc F1 (tham khảo) cho 0.36 với P 0.88, R 0.56. Mặc định thư viện 0.25 cho P 0.80, R 0.59, tức là chưa đạt mục tiêu recall 0.6.
- Hạ ngưỡng từ 0.25 xuống 0.20 đổi khoảng 5 điểm precision lấy khoảng 1 điểm recall: đổi nhỏ, nên đây là lựa chọn theo ưu tiên của người dùng chứ không phải một cải thiện lớn. Người dùng ở mục 1 nên dùng ngưỡng này (hoặc thấp hơn nếu chấp nhận nhiều cảnh báo nhầm hơn). Lưu ý recall này là trung bình 12 lớp và có thể bị kéo xuống bởi `no_goggle` (recall 0 ở base_s0, mục 3; chưa kiểm riêng cho hsv_s0), nên ngưỡng không cứu được lớp đó.

![Precision, recall, F1 theo ngưỡng trên val của hsv_s0](runs/hsv_s0/threshold.png)

## 7. Test (một lần)

Model chốt: **hsv_s0** (cấu hình hsv, seed 0), ngưỡng chốt trên val **0.2002**. Số lượt đo test theo `runs/TEST_LOG.txt`: **1 lần** (dòng `2026-12-07 13:48:49	hsv_s0	threshold=0.2002`), đo bằng `python tools/evaluate.py runs/hsv_s0 --data data/construction-ppe/data.yaml --split test --final` (script tự đọc ngưỡng từ `threshold.json`). Kết quả trong `runs/hsv_s0/eval_test.json` (`"run": "hsv_s0"`, `"threshold": 0.2002`):

| Split | mAP50-95 | mAP50 | Precision (ở 0.2002) | Recall (ở 0.2002) |
|---|---:|---:|---:|---:|
| val hsv_s0 | 0.4115 | 0.6207 | 0.7536 | 0.6005 |
| test hsv_s0 | 0.4268 | 0.6326 | 0.7403 | 0.6169 |

Test cao hơn val 0.015 mAP50-95. Tôi không đọc đó là "model tốt hơn": mỗi split chỉ 200 ảnh, và độ dao động giữa các seed trên val là khoảng 0.01, nên chênh 0.015 giữa hai split khác ảnh là cùng cỡ nhiễu. Thường test thấp hơn val vì cấu hình được chọn trên val (winner's curse); ở đây hiệu ứng đó, nếu có, nhỏ hơn nhiễu lấy mẫu của tập ảnh. Precision và recall ở ngưỡng 0.2002 trên test (0.74, 0.62) gần với val (0.75, 0.60), nên ngưỡng chọn trên val dùng được trên test. Test chỉ đo một model nên không dùng để so hsv với baseline.

## 8. Hạn chế và bước tiếp

- **Ngân sách epoch và độ phân giải thấp hơn ví dụ README** (20 epoch ở 416 thay vì 30 epoch ở 640) vì đo trước 30.5 giây/epoch trên M1 Pro; đường cong mục 3 cho thấy model còn tăng ở epoch cuối, nên thứ hạng giữa các kỹ thuật có thể đổi nếu train lâu hơn. Riêng LP-FT bị thiệt vì chỉ còn 15 epoch với LR nhỏ.
- **Chỉ 3 seed, val 200 ảnh đã được dùng để chọn kỹ thuật và ngưỡng**, nên khác biệt 0.002 đến 0.004 mAP nằm trong nhiễu; wsd và lpft chỉ có 1 seed. Một nguồn dữ liệu, một split. Số phút mỗi run không đều (7.6 đến 19.3) do máy bị tải.
- LP-FT đổi nhiều yếu tố cùng lúc (đóng băng, LR, số epoch), nên không tách được nguyên nhân.
- Lớp `no_goggle` gần như không được phát hiện (AP50-95 0.001 trên val của base_s0): với dữ liệu này model chưa dùng được để cảnh báo thiếu kính bảo hộ.
- **Nếu có thêm 20 giờ GPU hoặc 500 ảnh có nhãn:** (1) train 60 đến 100 epoch ở 640 để model hội tụ rồi chạy lại cả 4 cấu hình với 5 seed (đủ để dùng CI bootstrap); (2) bổ sung ảnh cho các lớp `no_*` và goggles, đặc biệt `no_goggle`; (3) thử model lớn hơn (`yolo26s`).

## 9. Cách chạy lại

Môi trường: macOS, MacBook M1 Pro (MPS), Python 3.12.2, torch 2.15.0, ultralytics 8.4.226. Mã tự viết: [`run_grid.sh`](run_grid.sh) (gọi `tools/train.py` và `tools/evaluate.py` với đúng tham số ở mục 4; thư mục `tools/` giữ nguyên bản của lab).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTORCH_ENABLE_MPS_FALLBACK=1
python tools/prepare_data.py --source construction-ppe          # chia 600/200/200
./run_grid.sh stage1          # base_s0, wsd_s0, hsv_s0, lpft_s0 (kèm đo val)
./run_grid.sh seed1 hsv       # base_s1, hsv_s1
./run_grid.sh seed2 hsv       # base_s2, hsv_s2
python tools/compare.py --a "runs/base_s*" --b "runs/hsv_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/hsv_s*" --metric recall
python tools/plots.py runs/base_s0 runs/base_s1 runs/base_s2 runs/hsv_s0 runs/hsv_s1 runs/hsv_s2 runs/wsd_s0 runs/lpft_s0 --bars --out runs/val_bars.png
python tools/calibrate.py runs/hsv_s0 --rule recall --target 0.6
python tools/evaluate.py runs/hsv_s0 --data data/construction-ppe/data.yaml --split test --final
python verify.py
```
