# Dương Ngọc Tuyên (2A202603511) · Lab N20

## 1. Bài toán và dữ liệu

**Bài toán:** phát hiện vật thể (object detection) đồ bảo hộ lao động trên công trường, 12 lớp: `helmet, gloves, vest,
boots, goggles, Person, no_helmet, no_goggle, no_gloves, no_boots, forklift, no_vest`. **Metric chính:** mAP50-95 trên
val; **metric phụ:** recall trên val.

**Dữ liệu:** `construction-ppe` của Ultralytics (bản 11/2026, 1,000 ảnh, CC BY 4.0, ghi công: *Ultralytics
Construction-PPE Dataset, Ultralytics team, November 2026*). Bản gốc chỉ có train 800 / val 200, không có test, nên tôi
gộp lại rồi chia mới bằng `tools/prepare_data.py --source construction-ppe` (seed 0, tỷ lệ 60/20/20):

| Split | Ảnh | Box | `no_goggle` |
|---|---:|---:|---:|
| train | 600 | 8,872 | 202 |
| val | 200 | 2,994 | 68 |
| test | 200 | 2,997 | 77 |

**Chống rò rỉ:** tên ảnh là mã hash, không có thông tin video hay buổi chụp nên tôi chia theo từng ảnh. Tôi kiểm tra
`manifest.jsonl`: 1,000/1,000 ảnh có sha256 khác nhau (không có ảnh trùng). README dataset ghi ảnh gồm cả ảnh người
chụp lẫn ảnh sinh (generated), nên có thể có ảnh gần giống nhau giữa các split; đây là giới hạn (mục 8).

**Người dùng:** cán bộ an toàn lao động giám sát camera công trường. Lỗi đắt hơn là **bỏ sót** người thiếu đồ bảo hộ
(`no_helmet`, `no_vest`, …): bỏ sót có thể dẫn tới tai nạn, còn báo nhầm chỉ tốn vài giây để người xem bỏ qua. Vì thế
ngoài mAP tôi theo dõi recall, và chọn ngưỡng ưu tiên recall (mục 6).

## 2. Baseline

- Model `yolo26n.pt` (pretrained COCO, 2.4M tham số), `epochs=30`, `imgsz=640`, `batch=16`, `workers=4`, seed 0/1/2.
- **Optimizer và LR thật sự:** đặt tay `optimizer=AdamW lr0=0.002`. Log ghi đúng
  `optimizer: AdamW(lr=0.002, momentum=0.937) with parameter groups 114 weight(decay=0.0), 126 weight(decay=0.0005), 126 bias(decay=0.0)`.
  Lịch mặc định linear có warmup 3 epoch, nên **LR đỉnh thật là 0.00185** (epoch 3, cột `lr/pg0` trong `results.csv`)
  rồi giảm tuyến tính về khoảng 0.0001 ở epoch 30.
- Thiết bị: NVIDIA RTX 3050 Laptop GPU 4 GB, Windows 11, Python 3.12.10, torch 2.5.1+cu121, ultralytics 8.4.226.
  Khoảng **6.2–6.5 phút/run** (gồm cả val mỗi epoch), dùng 2.8 GB VRAM.

| Run | mAP50-95 | mAP50 | Precision | Recall | Phút |
|---|---:|---:|---:|---:|---:|
| base_s0 | 0.5155 | 0.7301 | 0.872 | 0.655 | 6.17 |
| base_s1 | 0.5126 | 0.7358 | 0.859 | 0.674 | 6.53 |
| base_s2 | 0.5171 | 0.7371 | 0.849 | 0.674 | 6.52 |

Baseline rất ổn định giữa các seed: mAP50-95 dao động 0.513–0.517 (khoảng rộng 0.0045).

```bash
python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 optimizer=AdamW lr0=0.002 batch=16 workers=4 seed=0
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --preview
```

## 3. Chẩn đoán

![Đường cong train/val của base_s0](runs/base_s0/n20_curves.png)

**Đường cong (base_s0):** train box loss và val box loss **cùng giảm đến epoch cuối** (1.70→1.15 và 1.76→1.12), val loss
không quay đầu tăng nên **không overfit**. mAP50-95 vẫn còn leo (+0.010 trong 7 epoch cuối, best ở epoch 29/30):
model **chưa hội tụ / underfit** trong 30 epoch. mAP tăng nhanh trong 10 epoch đầu (0.09→0.45) rồi leo chậm (+0.06 từ
epoch 10 đến 30) trong khi LR giảm tuyến tính ngay sau warmup (epoch 3); đến epoch 30 LR đã gần 0 mà đường mAP vẫn chưa
phẳng. Không có dấu hiệu pipeline hỏng: loss giảm đều từ epoch 1, ảnh dự đoán khớp nhãn ở các lớp dễ (Person, vest).

**Lỗi trên val theo lớp** (AP50-95 / recall của base_s0, từ `python scripts/per_class_ap.py runs/base_s0`):

| Lớp | AP50-95 | Recall | | Lớp | AP50-95 | Recall |
|---|---:|---:|---|---|---:|---:|
| Person | 0.795 | 0.914 | | no_vest | 0.522 | 0.629 |
| vest | 0.689 | 0.844 | | no_boots | 0.477 | 0.523 |
| helmet | 0.623 | 0.745 | | no_gloves | 0.367 | 0.507 |
| goggles | 0.594 | 0.917 | | no_helmet | 0.349 | 0.526 |
| forklift | 0.592 | 0.771 | | **no_goggle** | **0.053** | **0.132** |
| boots | 0.560 | 0.681 | | gloves | 0.562 | 0.674 |

![Ma trận nhầm lẫn chuẩn hoá của base_s0 trên val](figures/base_s0_confusion_normalized.png)

| Dự đoán của base_s0 (val batch 0) | Nhãn thật |
|---|---|
| ![](figures/base_s0_val_batch0_pred.jpg) | ![](figures/base_s0_val_batch0_labels.jpg) |

Ví dụ cụ thể trong ảnh val trên:
- Ảnh xe nâng (`…-381.jpg`, góc trên trái): nhãn có `no_goggle` và `no_vest` trên người đứng cạnh xe nâng, model chỉ ra
  `no_helmet 0.4` và **bỏ sót cả hai**: người nhỏ trong khung hình, vùng mắt chỉ vài pixel.
- Nhiều ảnh có nhãn `no_goggle` (vùng mắt, ô vàng ở ảnh nhãn) nhưng ảnh dự đoán không có box nào: ma trận nhầm lẫn cho thấy
  **53% `no_goggle` bị coi là nền**, 30% `no_gloves`, 22% `no_helmet`.
- `no_helmet` bị nhầm thành `helmet` 13%, `no_boots` thành `boots` 26%: model phân biệt "có/không" đồ bảo hộ kém ở vùng nhỏ
  (đầu, bàn chân).

**Giả thuyết kiểm được:**
- **H1, chưa hội tụ:** loss và mAP còn đi lên ở epoch 30. Train lâu hơn (60 epoch) sẽ tăng mAP val.
- **H2, lịch LR:** lịch linear hạ LR từ sớm. Giữ LR đỉnh lâu hơn rồi hạ nhanh ở cuối (WSD) sẽ tận dụng tốt hơn cùng 30 epoch.
- **H3, vật nhỏ:** lớp yếu nhất là vật nhỏ (mắt, tay, đầu ở xa). Tăng `imgsz` 640→800 sẽ giúp các lớp này nhiều nhất.
- **Đối chứng (dự đoán là thất bại):** vì đây là underfit chứ không phải overfit/quên đặc trưng, LP-FT (đóng băng backbone)
  sẽ **không** giúp mà còn làm giảm mAP.

## 4. Thí nghiệm

Mọi run: `yolo26n.pt`, `data/construction-ppe`, `optimizer=AdamW lr0=0.002`, `batch=16`, `workers=4`; mỗi kỹ thuật đổi
**một** yếu tố so với `base`. Metric chính là mAP50-95 trên val, metric phụ là recall trên val (recall trung bình các lớp tại điểm F1
lớn nhất, theo cách Ultralytics báo `mr`). Phút là thời gian thực của cả run (train + val mỗi epoch).

| Run | Thay đổi so với baseline | Giả thuyết kiểm | mAP50-95 val | Recall val | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | — | — | 0.5155 | 0.655 | 6.17 | baseline |
| base_s1 | — (seed 1) | — | 0.5126 | 0.674 | 6.53 | baseline |
| base_s2 | — (seed 2) | — | 0.5171 | 0.674 | 6.52 | baseline |
| wsd_s0 | `--schedule wsd --decay 0.2` | H2 lịch LR | 0.5162 | 0.690 | 6.37 | mAP không đổi (+0.0007), recall +0.035; không đủ để chọn |
| ep60_s0 | `epochs=60` | H1 chưa hội tụ | 0.5311 | 0.703 | 11.79 | +0.016 mAP, best epoch 50/60, đường cong phẳng: H1 đúng, tốn gấp 1.9 lần |
| lpft_s0 | `--lpft 10 --freeze-layers 10` (10 epoch đóng băng + 20 epoch mở, LR giai đoạn 2 = 0.0002) | đối chứng | 0.4900 | 0.626 | 6.07 | −0.026 mAP: thất bại đúng như dự đoán |
| img800_s0 | `imgsz=800` | H3 vật nhỏ | 0.5442 | 0.709 | 20.11 | +0.029 mAP, tốt nhất trên val, tốn gấp 3.3 lần |
| img800_s1 | `imgsz=800` (seed 1) | H3 | 0.5469 | 0.715 | 49.76* | xác nhận: +0.034 so với base_s1 |
| img800_s2 | `imgsz=800` (seed 2) | H3 | 0.5430 | 0.701 | 19.33 | xác nhận: +0.026 so với base_s2 |

\* `img800_s1` có một lần máy treo khoảng 30 phút ở epoch 15 (epoch 14 kết thúc ở giây 591, epoch 15 ở giây 2366 trong
`results.csv`); chi phí thật của một run `imgsz=800` là khoảng 20 phút như `img800_s0` và `img800_s2`.

![Đường cong của baseline và 4 kỹ thuật (seed 0)](figures/techniques_s0_curves.png)

**Vì sao có tác dụng / không:**
- **WSD (H2, không xác nhận):** trong pha giữ LR 0.002 (epoch 3–24), mAP *thấp hơn* baseline; chỉ khi LR hạ trong pha
  cooldown 6 epoch cuối, mAP mới tăng vọt (khoảng +0.035) và về ngang baseline. Vậy cái giúp là *việc hạ LR*, không phải thời gian ở LR cao; với
  30 epoch, đổi hình dạng lịch không tạo thêm mAP. Recall cao hơn 0.035 nhưng chỉ có 1 seed, và độ dao động recall giữa
  các seed baseline đã là 0.019, nên tôi không coi đó là bằng chứng.
- **60 epoch (H1, xác nhận):** mAP leo tới epoch 50 rồi phẳng; val box loss của chính run này vẫn giảm
  (1.22 ở epoch 30, 1.12 ở epoch 50, 1.09 ở epoch 60), không overfit. Lợi +0.016 nhưng gấp đôi thời gian.
- **LP-FT (đối chứng, thất bại như dự đoán):** giai đoạn 1 (10 epoch đóng băng 10 layer đầu) đạt khoảng 0.45; giai đoạn 2
  với LR = 0.1 × lr0 = 0.0002 chỉ nhích lên 0.49 rồi đứng yên. Với model đang underfit, cần *nhiều* cập nhật hơn chứ
  không phải bảo vệ đặc trưng pretrained; LR giai đoạn 2 quá nhỏ và 10 epoch đóng băng làm mất ngân sách học.
- **imgsz 800 (H3, xác nhận):** AP50-95 theo lớp của img800_s0 so với base_s0 (`scripts/per_class_ap.py`) tăng nhiều
  nhất ở vật nhỏ: `no_helmet` +0.067, `boots` +0.057, `helmet` +0.049, `gloves` +0.046, `no_boots` +0.043; `no_goggle`
  0.053→0.076 (recall 0.13→0.25); còn vật lớn `forklift` lại giảm −0.043 và `no_vest` −0.006. Đúng hướng giả thuyết
  "mất chi tiết vật nhỏ". **Chi phí:** 800 px cần 4.39 GB, vượt 4 GB VRAM nên Windows phải mượn RAM hệ thống: khoảng
  40 s/epoch (gồm val) so với 12 s ở 640, tức 20 phút/run so với 6.

**Tổng chi phí GPU:** 132.7 phút thời gian thực cho 9 run trong bảng (khoảng 103 phút nếu bỏ 30 phút máy treo), cộng
7.6 phút cho 2 run learning curve ở mục 8.

## 5. So sánh công bằng

Cấu hình chốt là `img800` (mAP50-95 val tốt nhất ở seed 0). Ghép cặp với baseline trên **3 seed** (0, 1, 2), cùng seed
nghĩa là cùng thứ tự dữ liệu và cùng khởi tạo head:

```text
$ python tools/compare.py --a "runs/base_s*" --b "runs/img800_s*" --metric map50_95
metric: map50_95 (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.5155  B 0.5442  B-A +0.0287
  seed 1:  A 0.5126  B 0.5469  B-A +0.0343
  seed 2:  A 0.5171  B 0.5430  B-A +0.0259
mean B-A +0.0296   [min, max] of 3 paired differences [+0.0259, +0.0343] (too few seeds for a CI)   sign-flip p = 0.250 (smallest possible with n=3: 0.250)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)

$ python tools/compare.py --a "runs/base_s*" --b "runs/img800_s*" --metric recall
metric: recall (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.6552  B 0.7088  B-A +0.0535
  seed 1:  A 0.6735  B 0.7150  B-A +0.0414
  seed 2:  A 0.6738  B 0.7012  B-A +0.0274
mean B-A +0.0408   [min, max] of 3 paired differences [+0.0274, +0.0535] (too few seeds for a CI)   sign-flip p = 0.250 (smallest possible with n=3: 0.250)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)

$ python tools/compare.py --a "runs/base_s*" --b "runs/img800_s*" --metric precision
  seed 0:  A 0.8721  B 0.8329  B-A -0.0392
  seed 1:  A 0.8594  B 0.8619  B-A +0.0024
  seed 2:  A 0.8490  B 0.8724  B-A +0.0234
mean B-A -0.0045   [min, max] of 3 paired differences [-0.0392, +0.0234] (too few seeds for a CI)   sign-flip p = 1.000 (smallest possible with n=3: 0.250)
verdict: not enough evidence either way: the interval crosses 0 (this is NOT 'the same')
```

(mAP50 cũng vậy: +0.035, +0.038, +0.030, khoảng [+0.030, +0.038].)

![val mAP50-95 của baseline và img800, 3 seed](runs/val_bars.png)

**Đọc kết quả:**
- **mAP50-95:** cả 3 cặp đều dương, khoảng min–max [+0.026, +0.034] **không cắt 0**, và hiệu nhỏ nhất (+0.026) lớn gấp
  khoảng 6 lần độ dao động giữa các seed baseline (khoảng rộng 0.0045). Hướng cải thiện nhất quán.
- **Recall (metric thứ hai):** cũng dương ở cả 3 cặp, [+0.027, +0.054]. Mức tăng mAP không phải đổi bằng recall.
- **Precision:** khoảng [−0.039, +0.023] cắt 0: **chưa đủ bằng chứng** theo chiều nào (không có nghĩa là "bằng nhau").
  Ở seed 0 precision giảm 0.039, nên không thể nói img800 tốt hơn trên mọi mặt.
- **Mức tin:** 3 seed cho p nhỏ nhất có thể là 0.25, nên đây chưa phải chứng minh thống kê. Tôi tin vào *hướng* (img800
  tốt hơn khoảng +0.03 mAP50-95 trên dữ liệu này) vì cả 3 cặp cùng dấu, khoảng hiệu cách xa 0 so với độ dao động seed, và
  phân tích theo lớp khớp cơ chế của giả thuyết (vật nhỏ tăng, vật lớn không). Tôi không tin con số +0.03 là chính xác,
  vì val chỉ 200 ảnh và cùng val đã dùng để chọn img800.

Baseline: base
Cấu hình chốt: img800

## 6. Ngưỡng

Chọn trên **val** cho run chốt `img800_s1` (run có mAP50-95 val cao nhất trong 3 seed của img800) bằng
`tools/calibrate.py` (precision/recall trung bình 12 lớp theo ngưỡng confidence):

| Quy tắc | Ngưỡng | Precision val | Recall val |
|---|---:|---:|---:|
| F1 lớn nhất | 0.35 | 0.88 | 0.70 |
| Mặc định thư viện | 0.25 | 0.81 | 0.74 |
| **recall ≥ 0.75 (chọn)** | **0.21** | **0.79** | **0.75** |

![Precision, recall, F1 theo ngưỡng trên val của img800_s1](runs/img800_s1/threshold.png)

**Lý do chọn recall ≥ 0.75:** người dùng ở mục 1 là cán bộ an toàn, bỏ sót người thiếu đồ bảo hộ đắt hơn báo nhầm. Quy
tắc F1 (0.35) cho precision cao nhưng recall chỉ 0.70, tức bỏ sót gần 1/3 đối tượng. Với mục tiêu recall 0.75, ngưỡng
0.21 đổi khoảng 9 điểm precision để lấy thêm 5 điểm recall so với F1; nghĩa là khoảng 1/5 cảnh báo là nhầm, chấp nhận
được khi có người xem lại. **Người dùng nên dùng ngưỡng 0.21** (lưu trong `runs/img800_s1/threshold.json`, `chosen.conf =
0.2102`). Ngưỡng này là trung bình cho 12 lớp; với hệ thống thật nên chọn ngưỡng riêng cho các lớp `no_*` (mục 8).

## 7. Test (một lần)

Model chốt `img800_s1` + ngưỡng chốt 0.2102 (chọn trên val ở mục 6), đo trên test 200 ảnh / 2,997 box **sau khi mọi lựa
chọn đã xong**:

```bash
python tools/evaluate.py runs/img800_s1 --data data/construction-ppe/data.yaml --split test --final
```

| | mAP50-95 | mAP50 | Precision @0.21 | Recall @0.21 |
|---|---:|---:|---:|---:|
| val (`img800_s1`) | 0.5469 | 0.7739 | 0.787 | 0.752 |
| **test** | **0.5586** | **0.7717** | **0.776** | **0.750** |

Số lượt đo test theo `runs/TEST_LOG.txt`: **1 lần** (`2026-12-04 13:53:23  img800_s1  threshold=0.2102`).

Test **không khác val nhiều**: mAP50-95 cao hơn 0.012, mAP50 thấp hơn 0.002, precision và recall tại ngưỡng chốt lệch
dưới 0.012. Recall test 0.750 vẫn đạt mục tiêu 0.75 đặt trên val, nên ngưỡng chuyển sang dữ liệu mới tốt. Mức lệch nhỏ
này nằm trong dao động do chọn ảnh (val và test chỉ 200 ảnh mỗi tập, cùng một nguồn và cùng cách chia ngẫu nhiên). Vì
test lấy từ cùng phân phối với train, số này **chưa** nói được gì về camera công trường thật (mục 8).

## 8. Hạn chế và bước tiếp

**Learning curve (bonus):** cùng cấu hình baseline seed 0, chỉ đổi số ảnh train (tập con lồng nhau 150 ⊂ 300 ⊂ 600, lấy
ngẫu nhiên từ train, val giữ nguyên 200 ảnh):

| Run | Ảnh train | mAP50-95 val | Recall val | Phút |
|---|---:|---:|---:|---:|
| lc150_s0 | 150 | 0.4181 | 0.566 | 3.58 |
| lc300_s0 | 300 | 0.4775 | 0.631 | 4.03 |
| base_s0 | 600 | 0.5155 | 0.655 | 6.17 |

![Learning curve: mAP50-95 và recall theo số ảnh train](figures/learning_curve.png)

Mỗi lần gấp đôi dữ liệu vẫn tăng mAP (+0.059 rồi +0.038): đường cong chậm lại nhưng chưa phẳng, nên **thêm ảnh có nhãn vẫn
còn lợi**.

**Hạn chế:**
- **Ít seed:** 3 cặp seed chỉ cho thấy *hướng* và *độ dao động*; p nhỏ nhất có thể với sign-flip là 0.25, nên chưa "chứng
  minh" theo nghĩa thống kê. Các kỹ thuật `wsd`, `ep60`, `lpft` chỉ có 1 seed, nên kết luận về chúng yếu hơn.
- **Không tổ hợp:** chưa thử `imgsz=800` + `epochs=60` cùng lúc (mỗi run đổi một thứ). Cả hai đều cho thấy model chưa hội
  tụ, nên tổ hợp có thể còn tăng tiếp, nhưng chưa có số đo.
- **Val nhỏ và đã bị dùng nhiều lần:** 200 ảnh, chỉ 68 box `no_goggle`; val đã dùng để chọn kỹ thuật và ngưỡng, nên số val
  của cấu hình chốt hơi lạc quan, test (mục 7) là số khách quan hơn.
- **Một nguồn dữ liệu, có ảnh sinh:** dataset trộn ảnh chụp với ảnh generated, chia theo ảnh vì không có thông tin nguồn; ảnh
  camera công trường thật (góc cao, xa, ban đêm, mưa) có thể khó hơn nhiều.
- **`no_goggle` gần như hỏng** (AP50-95 0.05–0.08): ít ví dụ (202 box train) và nhãn "không đeo kính" là chi tiết rất nhỏ,
  dễ mơ hồ. Độ phân giải chỉ giúp một chút.
- **Chi phí đo trên máy yếu:** RTX 3050 4 GB; `imgsz=800` tràn VRAM nên mỗi epoch chậm khoảng 3.3 lần; `img800_s1` có một lần máy
  treo khoảng 30 phút ở epoch 15 (thời gian thực 49.8 phút) nên con số phút của run đó không đại diện; dùng 20 phút
  (`img800_s0`) làm chi phí thật.

**Nếu có thêm 20 giờ GPU:** (1) tổ hợp `imgsz=800` + `epochs=60`, rồi thử `yolo26s` (model lớn hơn, vì đang underfit) với 3
seed; (2) tìm LR có kế hoạch (5 giá trị `lr0`, 1 seed, 15 epoch, rồi xác nhận 2 giá trị tốt nhất với 3 seed); (3) export
ONNX/INT8 và đo ms/ảnh cùng recall `no_helmet` sau lượng tử hoá.
**Nếu có thêm 500 ảnh có nhãn:** ưu tiên ảnh có người *thiếu* đồ bảo hộ (`no_goggle`, `no_helmet`, `no_gloves`), người ở xa
(vật nhỏ), và ảnh camera thật; learning curve cho thấy dữ liệu vẫn còn lợi, và các lớp `no_*` đang thiếu ví dụ nhất.

## 9. Cách chạy lại

Thiết bị đã chạy: Windows 11, NVIDIA RTX 3050 Laptop GPU 4 GB (driver 546.30, CUDA 12.3), Python 3.12.10,
torch 2.5.1+cu121, torchvision 0.20.1, ultralytics 8.4.226. Repo ở commit `e077e8a` (ghi trong `run.json` của mỗi run).

```bash
# môi trường (Windows PowerShell)
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# (các lệnh dưới chạy trong Git Bash; "python" = .venv/Scripts/python.exe)

# dữ liệu: tải construction-ppe, gộp và chia lại 600/200/200 (seed 0)
python tools/prepare_data.py --source construction-ppe

# baseline, 3 seed
for s in 0 1 2; do
  python tools/train.py --name base_s$s data=data/construction-ppe/data.yaml epochs=30 imgsz=640 optimizer=AdamW lr0=0.002 batch=16 workers=4 seed=$s
  python tools/evaluate.py runs/base_s$s --data data/construction-ppe/data.yaml --preview
done

# kỹ thuật, seed 0 (mỗi run đổi một thứ)
C="data=data/construction-ppe/data.yaml optimizer=AdamW lr0=0.002 batch=16 workers=4 seed=0"
python tools/train.py --name wsd_s0 --schedule wsd --decay 0.2 $C epochs=30 imgsz=640
python tools/train.py --name ep60_s0 $C epochs=60 imgsz=640
python tools/train.py --name lpft_s0 --lpft 10 --freeze-layers 10 $C epochs=30 imgsz=640
python tools/train.py --name img800_s0 $C epochs=30 imgsz=800
for r in wsd_s0 ep60_s0 lpft_s0 img800_s0; do python tools/evaluate.py runs/$r --data data/construction-ppe/data.yaml --preview; done

# cấu hình chốt img800: thêm seed 1, 2
for s in 1 2; do
  python tools/train.py --name img800_s$s data=data/construction-ppe/data.yaml epochs=30 imgsz=800 optimizer=AdamW lr0=0.002 batch=16 workers=4 seed=$s
  python tools/evaluate.py runs/img800_s$s --data data/construction-ppe/data.yaml --preview
done

# so sánh ghép cặp, biểu đồ, ngưỡng trên val, test một lần
python tools/compare.py --a "runs/base_s*" --b "runs/img800_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/img800_s*" --metric recall
python tools/compare.py --a "runs/base_s*" --b "runs/img800_s*" --metric precision
python tools/plots.py runs/base_s0 runs/base_s1 runs/base_s2 runs/img800_s0 runs/img800_s1 runs/img800_s2 --bars --out runs/val_bars.png
python tools/plots.py runs/base_s0 runs/wsd_s0 runs/ep60_s0 runs/lpft_s0 runs/img800_s0 --out figures/techniques_s0_curves.png
python tools/calibrate.py runs/img800_s1 --rule recall --target 0.75
python tools/evaluate.py runs/img800_s1 --data data/construction-ppe/data.yaml --split test --final

# learning curve (bonus): tập con lồng nhau 150/300 ảnh train, val giữ nguyên
python scripts/make_lc_subsets.py
for n in 150 300; do
  python tools/train.py --name lc${n}_s0 data=data/ppe-lc$n/data.yaml epochs=30 imgsz=640 optimizer=AdamW lr0=0.002 batch=16 workers=4 seed=0
  python tools/evaluate.py runs/lc${n}_s0 --data data/construction-ppe/data.yaml
done

python verify.py
```

AP theo từng lớp ở mục 3 và 4: `python scripts/per_class_ap.py runs/base_s0 --device cpu` (và `runs/img800_s0`).
Trọng số `.pt` không nộp (bị `.gitignore` chặn); chạy lại các lệnh trên sẽ tạo lại chúng.
