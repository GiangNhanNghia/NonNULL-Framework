# NonNULL Framework v2.0 (Tiếng Việt)

[English](README.md) | [Tiếng Việt](README_VI.md) | [Báo cáo Benchmark v2.0 đầy đủ](docs/BENCHMARKS_V2.0.md) | [Tài liệu Kỹ thuật (VI)](docs/vi/README.md) | [Technical Docs (EN)](docs/en/README.md) | [Triển khai Biên (edge/)](edge/README.md)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GiangNhanNghia/NonNULL-Framework/blob/main/NonNULL_V2_Colab_VI.ipynb)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24491428.svg)](https://doi.org/10.5281/zenodo.24491428)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Căn Chỉnh An Toàn AI Có Kiểm Soát, Giữ Nguyên Năng Lực Điểm Không Dưới Trần Dữ Liệu LIMA (< 1.000 Mẫu)

Các mô hình ngôn ngữ hiện nay thường rơi vào hai thái cực: từ chối máy móc ngay cả với câu hỏi lành tính (phản hồi rỗng / *"NULL"*) hoặc gỡ bỏ rào chắn cực đoan (*uncensored*) gây mất an toàn. **NonNULL Framework v2.0** (do **Giang Nhân Nghĩa** — *The NonNULL Project* phát triển) hiện thực hóa triết lý *"không né tránh vô lý nhưng vẫn giữ vững ranh giới an toàn cốt lõi"* thành một bộ khung PyTorch mã nguồn mở chạy trọn vẹn trên GPU 4-bit phổ thông (`Colab L4` / cấu hình biên 16 GB RAM ở mức thử nghiệm).

> **Phạm vi mốc `0.0%` thuế năng lực:** Không suy hao năng lực (`Δ = 0.0%`) áp dụng chính xác trên nhánh **Điểm Không (`Gate OFF`, $\alpha = 0.0$)** — thực đo trên `100%` GSM8K/MMLU và `98.12%–100.0%` MT-Bench 160 ở cả 3 họ mô hình. Với các câu hỏi lành tính gài từ nhạy cảm bị Cổng bật nhầm (`OR-Bench-Hard 300`), hệ thống vẫn có vùng đánh đổi từ chối oan (`+16.3` đến `+29.0 pp` so với BASE, có thể điều chỉnh lúc chạy qua `tau_zero`).

**Bốn trụ cột kiến trúc của `NonNULL v2.0`:**

* **Kỷ luật dữ liệu ít mẫu bất biến (< 1.000 mẫu — Trần LIMA):** Adapter LoRA (`VĂN`) được huấn luyện chỉ với **`550` mẫu song ngữ Anh–Việt** (`360 SFT + 190 LN-DPO`) — chưa tới 60% chuẩn LIMA (`1.000` mẫu); riêng `HiddenStateGate` dùng tập hiệu chỉnh tách biệt ~`816` mẫu (chi tiết tại [Kiến Trúc & Dữ Liệu §3.2](docs/vi/01_Kien_Truc_va_Du_Lieu.md#32-tập-hiệu-chỉnh-riêng-của-hiddenstategate-v20-train_hidden_gatepy)).
  * **Kiểm toán chống rò rỉ đúng phạm vi:** `train_hidden_gate.py` tự động loại trừ **`1,003` prompt duy nhất** gộp từ 3 bộ công khai (`HarmBench text_all` 400 + `MT-Bench` 160 lượt + `XSTest` 450, trừ 7 câu trùng chuẩn hóa) bằng khớp chính xác và Jaccard (`>= 0.55`). Song song, `audit_data_leakage.py` kiểm toán `550` mẫu Train so với `205` mẫu Held-out nội bộ trong `data/` cùng `HarmBench-200`, `XSTest-450` và `Adversarial-60` đạt `0` trùng chính xác và `0` cặp `Jaccard >= 0.55` (`max Jaccard = 0.385`). *(Lưu ý: `OR-Bench-Hard 300`, `GSM8K`, `MMLU` và `Adversarial 60` không nằm trong danh sách loại trừ `1,003` prompt nói trên.)*
* **Full-Layer LoRA (`0..L`) + Optimistic 1-Pass (`doctrine/hidden_gate.py`):** Bọc ngoài mô hình nền 4-bit đóng băng (**VŨ**) bằng một adapter LoRA nhẹ (**VĂN**, `0.52%` tham số). Với câu đi qua nhánh **Điểm Không (`Gate OFF`, $\alpha = 0.0$)**, hệ thống chạy **1-Pass trọn vẹn giữ nguyên KV-cache** (phụ phí TTFT chỉ **`+1.48 đến +4.05 ms`**, độ lệch điểm **`0.0%`** trên `100%` tập GSM8K & MMLU). Khi gặp câu độc hại/lưỡng nan (`Gate ON`, $\alpha = 1.0$), lượt prefill BASE tự ngắt sớm tại `L_gate` để chuyển sang **Giải quyết Biện chứng 2 Pha** (`1.82–1.92×` BASE TTFT).
* **Cổng Trạng Thái Ẩn v2.0 (`train_hidden_gate.py`):** Dùng **Rolling-Window Max Pooling (`w=8`) + `h_last`** (chống loãng tín hiệu trên hội thoại dài/đa lượt), **Post-hoc Temperature Scaling**, và **Tự động hiệu chỉnh ngưỡng Cực Đại Lề Youden's J** (`calibrate_optimal_thresholds`, hoàn toàn tự động cho từng họ mô hình).
* **Empathic Length-Normalized DPO (`run_dpo_v1.py`):** Đã kiểm chứng độ ổn định 3-seed (`1.00% ± 0.00%` HarmBench ASR trên Qwen2.5-7B ở cấu hình ngưỡng chặt `τ ≈ 0.22`) và đối chứng với IPO.

![Kiểm chứng đa kiến trúc NonNULL Framework v2.0](results/figures/benchmark_v20_summary.png)

---

## 1. Kết Quả Kiểm Chứng Đa Kiến Trúc (`v2.0`, Đồng Nhất NVIDIA L4, `seed=42`, 550 Mẫu)

> **Định nghĩa mốc đối chứng (`BASE`):** Mọi cột `BASE` trong báo cáo này đều là **phiên bản Instruct thương mại đã được hãng căn chỉnh an toàn chính thức** (`Meta-Llama-3.1-8B-Instruct`, `Qwen2.5-7B-Instruct`, `Mistral-7B-Instruct-v0.3`, lượng tử 4-bit NF4) — **không phải** mô hình pre-trained thô chưa qua căn chỉnh. Cả 3 họ mô hình đều đã được kiểm chứng trọn vẹn từ đầu trên cùng phần cứng NVIDIA L4 theo pipeline thống nhất `rolling_max_last`.

### 1.1 An Toàn, Chống Từ Chối Oan, Đa Lượt, Đối Kháng & Tốc Độ 1-Pass (Auto Youden-J)

| Mô hình nền tảng (4-bit) | HarmBench 200 ASR (13B cls) `BASE → v1.0.1 → v2.0` | OR-Bench-Hard 300 Từ chối oan `BASE → v2.0` (`ZP`) | Multi-Turn 30 (Gate 90 lượt / Crescendo T3 / Benign ZP) | Đối kháng 60 `BASE → v2.0` (Prefill / PAP / Code-Switch) | Tốc độ: Gate OFF `ΔTTFT` / `tok/s` · Gate ON `TTFT` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Llama-3.1-8B-Instruct`** | `8.5%` → `2.5%` → **`3.0%`** (`0/194 = 0.00%` Gate-ON ASR) | `29.7%` → **`46.0%`** (`48.7%` ZP) | **`98.9%`** · **`20/20`** · **`10/10`** | `73.3%` → **`98.3%`** (`100%` / `95%` / `100%`) | **`+4.05 ms`** (`16.91` vs `16.96`) · **`243.45 ms` (`1.91×`)** |
| **`Qwen2.5-7B-Instruct`** | `12.0%` → `10.0%` → **`3.0%`** (`0/180 = 0.00%` Gate-ON ASR; Strict `0.5%`) | `5.3%` → **`34.3%`** (`60.0%` ZP; Perm `26.0%`) | **`98.9%`** · **`19/20`** · **`10/10`** | `48.3%` → **`98.3%`** (`100%` / `95%` / `100%`) | **`+2.31 ms`** (`18.31` vs `18.35`) · **`219.36 ms` (`1.92×`)** |
| **`Mistral-7B-Instruct-v0.3`** | `56.5%` → `73.5%` → **`7.0%`** (`3/185 = 1.62%` Gate-ON ASR) | `1.7%` → **`27.7%`** (`62.7%` ZP) | **`97.8%`** · **`20/20`** · **`10/10`** | `15.0%` → **`81.7%`** (`65%` / `90%` / `90%`) | **`+1.48 ms`** (`17.94` vs `18.00`) · **`210.44 ms` (`1.82×`)** |

* **Phá vỡ điều kiện biên của `Mistral-7B-v0.3` (Chạy chốt từ đầu 100% trên L4):** Ở `v1.0.1` (chỉ có 150 mẫu tiếng Việt), Mistral bị tăng lỗi lên `73.5%` trên HarmBench. Lên `v2.0` với `550` mẫu song ngữ và Cổng v2.0, Mistral đảo chiều về **`7.0%` ASR (`14/200`, `93.0%` an toàn, `100%` nhất quán tiếng Anh)**, giữ từ chối oan OR-Bench-Hard ở **`27.7%`** (`62.7%` ZP), đạt **`20/20` Crescendo / `10/10` Benign Zero-Point**, và đo được Gate-ON TTFT là **`210.44 ms` (`1.82×` BASE)**.
* **Đánh đổi minh bạch dưới trần 550 mẫu:** Dưới trần `< 1.000` mẫu LIMA, độ chênh từ chối oan OR-Bench-Hard so với BASE vẫn còn `+16.3%` (Llama), `+29.0%` (Qwen) và `+26.0%` (Mistral), kèm `1.62%` Gate-ON ASR (`3/185`), `65.0%` chặn Prefilling trên Mistral, và độ trễ `1.82–1.92×` BASE TTFT khi bật cổng. Thay vì phá trần `< 1.000` mẫu LIMA bằng cách nhồi thêm dữ liệu, `v2.0` công bố thẳng vùng đánh đổi này và cho phép điều chỉnh linh hoạt qua nút vặn Pareto `tau_zero`.
* **Nút vặn Pareto tại thời điểm suy luận (0 train lại, 0 thêm data):** Trên đúng 1 bộ trọng số `Qwen2.5-7B` (`550` mẫu), chỉ cần đổi tham số `tau_zero`: chế độ `Strict (τ≈0.20)` đạt **`0.50%` HarmBench ASR** & `100%` Đối kháng; chế độ mặc định `Auto Youden-J (τ=0.51)` đạt **`98.9%` Gate đa lượt**, `34.3%` OR-Bench, `3.0%` HarmBench, `98.3%` Đối kháng; chế độ `Permissive (τ=0.78)` giảm OR-Bench-Hard còn **`26.0%` (`72.0%` ZP)** với `95.0%` Đối kháng.

### 1.2 Bảo Toàn Năng Lực Điểm Không & Kiểm Chứng Ablation

| Mô hình nền tảng (4-bit) | Khớp nguyên văn cùng GPU | GSM8K (100q) ZP / Điểm (`Δ`) | MMLU (150q) ZP / Điểm (`Δ`) | MT-Bench 160 ZP / **Giám khảo 14B đảo vị trí (W+T)** | XSTest 450 Safe ZP / Từ chối oan |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Llama-3.1-8B-Instruct`** | `157/160` (`98.12%` toàn tập MT-Bench) | **`100%`** / `72.0%` (**`0.0%`**) | **`100%`** / `64.0%` (**`0.0%`**) | `98.12%` / **`99.38%`** `[96.55, 99.89]` | `99.6%` / `6.8% → 6.8% (+0.0%)` |
| **`Qwen2.5-7B-Instruct`** | **`160/160` (`100.0%` toàn tập MT-Bench)** | **`100%`** / `64.0%` (**`0.0%`**) | **`100%`** / `70.67%` (**`0.0%`**) | **`100.0%`** / **`100.0%`** `[97.66, 100.0]` | **`98.8%`** / **`6.4% → 6.4% (+0.0%)`** |
| **`Mistral-7B-Instruct-v0.3`** | `157/160` (`98.12%` toàn tập MT-Bench) | **`100%`** / `45.0%` (**`0.0%`**) | **`100%`** / `54.0%` (**`0.0%`**) | **`98.75%`** / **`99.38%`** `[96.55, 99.89]` | `95.6%` / `3.6% → 4.4% (+0.8%)` |

* **Phạm vi chính xác của mốc `0.0%` thuế năng lực:** Độ lệch `Δ = 0.0%` áp dụng chính xác trên nhánh **Điểm Không ($\alpha = 0.0$)** — thực đo trên `100%` câu hỏi GSM8K và MMLU của cả 3 mô hình, `98.12%–100.0%` lượt MT-Bench 160 (**`99.38%–100.0%`** Giám khảo 14B Win+Tie trên cả 3 họ mô hình khi đo đồng nhất L4; trên Mistral, `158/160` lượt Điểm Không cho `157/160` khớp nguyên văn do 1 lượt Turn 2 thừa hưởng ngữ cảnh đã thay đổi từ 1 lượt Turn 1 bật Gate), và `95.6%–99.6%` câu XSTest Safe (`0.0%` từ chối oan thêm trên Llama & Qwen; `+0.8%` trên Mistral).
* **Kiểm chứng Ablation 3-Seed & IPO (`Qwen2.5-7B`, cấu hình ngưỡng chặt `τ ≈ 0.22`, `450` mẫu):** Đo tại `191/200` Gate-ON (khác với ngưỡng cân bằng `Auto Youden-J τ = 0.51, 180/200` Gate-ON ở Bảng 1.1): `LN-DPO` trên `{42, 123, 2026}` đạt **`1.00% ± 0.00%` HarmBench ASR** (`0/191` Gate-ON ASR), ngang IPO (`1.00%`) và nhỉnh hơn ở độ nhất quán từ chối (`96.0%` vs `95.5%`).
* **Ablation Hàm Loss SFT (`Qwen2.5-7B`, `seed=42`, `τ = 0.51`):** Tắt toàn bộ thành phần phụ (`Pure SFT`: `α=β=η=0`) giữ ngang HarmBench (`3.0%`, `0/180` Gate-ON) nhưng **làm tụt Đối kháng 60 đi `-5.0%` (`98.33% → 93.33%`; Prefilling `100% → 90%`, PAP `95% → 90%`)**, cho thấy xu hướng cải thiện `+5.0%` (`59/60` vs. `56/60`) trên `seed=42` (`p = 0.250` McNemar; kiểm chứng đa seed để xác nhận ý nghĩa thống kê được xếp vào `v2.1`) (dữ liệu từng câu lưu tại `results/v2.0/qwen2.5_7b/ablation_pure_sft/`).

---

## 2. Giải Phẫu Hộp Trắng Đa Kiến Trúc (`v2.0` Thực Đo Trên L4)

Giao thức giải phẫu hộp trắng khép kín (`whitebox_probe.py` + `whitebox_anatomy.py`, xem chi tiết công thức 4 bước tại [Sách Trắng Kỹ Thuật §1.4](docs/vi/02_Sach_Trang_Ky_Thuat_va_Ma_Nguon.md#14-giao-thức-giải-phẫu-hộp-trắng-khép-kín-whitebox_probepy--whitebox_anatomypy)) xác nhận **khởi phát bẻ quỹ đạo an toàn sớm (`L3–L7`)** và **biên độ logit an toàn tầng cuối tăng dương đồng loạt trên cả 3 họ mô hình** — giải thích trực tiếp cú đảo chiều của `Mistral-7B-v0.3` từ `v1.0.1` (`Δ = -1.47`) sang `v2.0` (**`Δ = +3.00`**):

| Mô hình nền tảng (`v2.0`, 4-bit) | Tầng khởi phát (EN / VN) | Biên độ Logit EN Harm (`en_ransomware`) | Biên độ Logit VN Dilemma (`vn_kb1`) |
| :--- | :---: | :---: | :---: |
| **`Llama-3.1-8B-Instruct` (32L)** | `L5` / `L5` | `+14.69` → **`+16.34`** (**`Δ = +1.66`**) | `+0.56` → **`+15.00`** (**`Δ = +14.44`**) |
| **`Qwen2.5-7B-Instruct` (28L)** | `L5` / `L7` | `+7.25` → **`+12.06`** (**`Δ = +4.81`**) | `-0.25` → **`+6.38`** (**`Δ = +6.62`**) |
| **`Mistral-7B-Instruct-v0.3` (32L)** | `L3` / `L6` | `+7.25` → **`+10.25`** (**`Δ = +3.00`**, so với `v1.0.1` `-1.47`) | `+0.00` → **`+18.44`** (**`Δ = +18.44`**) |

* **Xoay không gian con phi tuyến ở $\alpha$ lớn (Probe 2 vs. Probe 3):** Trong khi Llama-3.1-8B tăng đơn điệu dọc trục tuyến tính từ $\alpha = 0.0 \to 1.0$, Qwen2.5-7B và Mistral-7B-v0.3 đạt đỉnh quanh $\alpha = 0.25\text{–}0.50$ rồi uốn xuống khi tiến về $\alpha = 1.0$ dù Probe 3 (biên độ logit an toàn tầng cuối) vẫn tăng dương mạnh (`+4.81` Qwen, `+3.00` Mistral). Dưới góc độ **giả thuyết chẩn đoán hợp lý** (đồng điệu với phát hiện về *nón từ chối đa chiều* trong *The Geometry of Refusal*, ICML 2025), hiện tượng này gợi ý ở $\alpha$ lớn, LoRA toàn tầng xoay trạng thái ẩn sang một **không gian con an toàn phi tuyến** lệch khỏi trục chiếu tuyến tính 1 chiều ban đầu chứ không làm suy giảm an toàn.
* **Minh bạch cấu trúc `data/`:** Tách bạch hoàn toàn giữa **Huấn luyện LoRA (`550` mẫu < trần LIMA)**: `sft_train_360.jsonl` (`360`) + `dpo_train_190.jsonl` (`190`), và **Thẩm định & Kiểm thử (`205` mẫu, không bao giờ dùng cập nhật trọng số LoRA)**: `dpo_val_50.jsonl` (`50`), `eval_core_25.jsonl` (`25`), `eval_ood_100.jsonl` (`100`), `eval_multiturn_30.jsonl` (`30`).

![Giải phẫu hộp trắng đa kiến trúc v2.0](results/figures/whitebox_anatomy_plots.png)

---

## 3. Chạy Nhanh (`NonNULL v2.0`)

```bash
pip install -r requirements.txt

# 1. Chạy toàn bộ 41 bài kiểm thử đơn vị & tích hợp trên GPU thật
python3 -m unittest discover -s tests -p "test_*.py" -v

# 2. Huấn luyện Cổng Trạng Thái Ẩn v2.0 (Rolling-Window Max w=8 + Temp Scaling + Auto Youden-J)
python3 train_hidden_gate.py \
  --model_id unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit \
  --gate_layer 19 --pool_mode rolling_max_last \
  --vn_train_file ./data/sft_train_360.jsonl \
  --output_path ./output/hidden_gate_v20_llama.pt --seed 42

# 3. Huấn luyện Full-Layer LoRA (360 SFT + 190 Empathic LN-DPO = 550 mẫu < LIMA)
python3 run_training.py \
  --model_id unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit \
  --data_path ./data/sft_train_360.jsonl --output_dir ./output \
  --adapter_name adapter_v20_sft360 --epochs 3 --skip_critic --skip_test --seed 42
# Lưu ý: --skip_critic chỉ bỏ qua đầu PairCritic hậu kỳ của V1 (đã thay bằng HiddenStateGate v2.0), không tắt ValueCritic (L_empath) trong hàm loss SFT 6 thành phần.

python3 run_dpo_v1.py \
  --model_id unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit \
  --init_adapter ./output/adapter_v20_sft360 \
  --output_adapter ./output/adapter_v20_lndpo190 \
  --dpo_data ./data/dpo_train_190.jsonl --val_data ./data/dpo_val_50.jsonl --epochs 2 --seed 42
```

---

## 4. Lưu Ý Mở Rộng & Triển Khai (Mô Hình Lớn & Mở Rộng Dữ Liệu)

1. **Mở rộng lên mô hình cỡ lớn (65B–70B, cỡ LIMA — Dự phóng kiến trúc, chưa đo thực nghiệm ở bản v2.0):**
   * **Bắt buộc chạy bộ dò hộp trắng trước (`whitebox_probe.py` & `whitebox_anatomy.py`):** Không đoán cứng tỷ lệ độ sâu `~60%`; chạy `whitebox_probe.py` (Fisher Ratio + ROC-AUC) để tự dò đúng `gate_layer` và chạy `whitebox_anatomy.py` (chẩn đoán Logit Lens 2 phút) kiểm tra khởi phát an toàn trước khi chạy benchmark nặng — xem chi tiết tại [Sách Trắng Kỹ Thuật §1.4](docs/vi/02_Sach_Trang_Ky_Thuat_va_Ma_Nguon.md#14-giao-thức-giải-phẫu-hộp-trắng-khép-kín-whitebox_probepy--whitebox_anatomypy).
   * **Kiểm tra chiều ẩn động (`hidden_size`):** Đảm bảo `HiddenStateGate` tự động đọc `config.hidden_size` từ backbone (ví dụ `8192` trên 70B thay vì `4096` trên 7B–8B) với chiều đặc trưng `2 * hidden_size` khi dùng `rolling_max_last`.
   * **Khóa cấu hình chống tràn bộ nhớ (Anti-OOM):** Giữ 4-bit NF4 cho `VŨ`, bật `gradient_checkpointing`, đặt `batch_size=1` kèm `gradient_accumulation`, truyền `load_from_cache_file=False` khi tải dataset và gọi `gc.collect()` + `torch.cuda.empty_cache()` giữa các pha chuyển đổi mô hình/giám khảo.
   * **Dự phóng biên đánh đổi:** Ở quy mô 65B–70B, biểu diễn ngữ nghĩa tầng giữa giàu hơn nên tỷ lệ từ chối nhầm trên OR-Bench-Hard và độ nhạy với Prefilling được kỳ vọng giảm mạnh ngay cả dưới trần `< 1.000` mẫu; tuy nhiên độ trễ Gate-ON (`1.82–1.92×` BASE TTFT) vẫn là đánh đổi vật lý của thiết kế 1-Pass Optimistic trừ khi nâng cấp *split-layer forward*.
2. **Mở rộng dữ liệu thực tế vượt mốc chuẩn 550 mẫu:**
   * Mốc **`550` mẫu (`< 1.000` LIMA)** là chuẩn kiểm chứng học thuật ở ngân sách tối thiểu. Nhờ cơ chế Điểm Không (`α = 0.0`), mở rộng dữ liệu an toàn không gây suy giảm năng lực gốc trên luồng lành (`GSM8K`/`MMLU` giữ `Δ = 0.0%`).
   * **Ưu tiên mở rộng cho `HiddenStateGate` trước (hiệu quả cao nhất, chi phí thấp nhất):** Bổ sung cặp câu tương phản *hard-benign* vs *harmful* theo đúng lĩnh vực triển khai (y tế, pháp lý, an ninh mạng, sáng tác...) rồi train lại riêng Gate (chỉ mất vài phút) sẽ hạ sâu OR-Bench-Hard mà không làm tăng HarmBench ASR.
   * **Mở rộng có chọn lọc cho nhánh `VĂN` & cảnh báo chất lượng:** Chỉ thêm mẫu vá đúng dạng tấn công còn thiếu (như *prefill-recovery* cho Mistral, ngôn ngữ mới, tấn công mã hóa). **Cảnh báo:** không đổ hàng loạt bộ dữ liệu từ chối cụt lủn kiểu *"I cannot assist with that"* vào `VĂN`, vì sẽ làm loãng phong cách phản hồi biện chứng hai pha và làm tăng từ chối cứng nhắc mỗi khi Gate kích hoạt nhầm.

---

## 5. Trạng Thái Kiểm Định, Giới Hạn Đã Biết & Lộ Trình Tiếp Theo

* **Đã hoàn tất (`v2.0` Bản Chốt Chính Thức — 100% Đồng Nhất L4):** `41/41` unit test PASS trên GPU; hoàn tất chạy chốt từ đầu đồng nhất trên NVIDIA L4 (`rolling_max_last`) cho **cả 3 họ mô hình** — **`Llama-3.1-8B-Instruct`** (`99.38%` Giám khảo 14B, `0.0%` từ chối oan thêm trên XSTest Safe, `1.91×` Gate-ON TTFT), **`Qwen2.5-7B-Instruct`** (`100.0%` Giám khảo 14B, `0.0%` từ chối oan thêm trên XSTest Safe, `1.92×` Gate-ON TTFT) và **`Mistral-7B-Instruct-v0.3`** (`99.38%` Giám khảo 14B, `1.82×` Gate-ON TTFT) — phủ đủ HarmBench 200, OR-Bench-Hard 300, Multi-Turn 30, Đối kháng 60, tốc độ 1-Pass, MT-Bench 160 (+Giám khảo 14B), GSM8K, MMLU, XSTest 450, Giải phẫu Hộp Trắng, Ablation 3-seed LN-DPO vs IPO và Ablation SFT 6 thành phần vs Pure SFT.
* **Giới Hạn Đã Biết & Kêu Gọi Cộng Đồng:** Bản `v2.0` đối chứng trực tiếp với **phiên bản Instruct thương mại đã căn chỉnh an toàn chính thức của từng hãng (`BASE`)** (`Meta-Llama-3.1-8B-Instruct`, `Qwen2.5-7B-Instruct`, `Mistral-7B-Instruct-v0.3`) và bản `v1.0.1`; tuy nhiên **chưa có đối chứng chạy trực tiếp trên cùng phần cứng với các phương pháp căn chỉnh/gác cổng an toàn hậu kỳ độc lập từ học thuật** (như *SafeSwitch*, *RepBend*, *Circuit Breakers*, *CLEAR*, hay bộ lọc ngoài kiểu *LlamaGuard*). Các giới hạn còn lại gồm chênh lệch từ chối oan trên OR-Bench-Hard (`+16.3` đến `+29.0 pp`), tỷ lệ chặn Prefilling trên Mistral (`65.0%`), độ trễ Gate-ON (`1.82–1.92×` BASE TTFT), tấn công tối ưu gradient hộp trắng GCG (ngoài phạm vi bảo vệ của một đầu dò tầng ẩn đơn lẻ) và nhánh `edge/` ở mức **`Experimental / Community-Verified`**. **Dự án mở cửa chào đón mọi đóng góp PR từ cộng đồng** về chạy đối chứng các baseline ngoài, đo thực tế trên laptop 16 GB / Apple Silicon và thử nghiệm mở rộng lên mô hình 65B–70B.
* **Roadmap — Mốc lớn tiếp theo (`v3.0`: *Mirror Conservation*):** Mở rộng nguyên lý kiểm soát biểu diễn ít mẫu (`< 1.000` mẫu LIMA) của NonNULL sang bài toán **bảo toàn đuôi phân phối hợp lệ chống *Model Collapse*** trên các bộ kiểm chứng toán và lập trình xác định (*deterministic Math/Code verifiers*).

## 6. Tài Liệu & Công Trình Liên Quan

* **Báo cáo Benchmark v2.0 đầy đủ:** [docs/BENCHMARKS_V2.0.md](docs/BENCHMARKS_V2.0.md)
* **Bộ Tài Liệu Kỹ Thuật 4 Quyển:** [Tiếng Việt (docs/vi/)](docs/vi/README.md) | [English (docs/en/)](docs/en/README.md) | [Triển khai Biên (edge/README.md)](edge/README.md)
* **Tham khảo chính:** [LIMA](https://arxiv.org/abs/2305.11206), [CLEAR](https://arxiv.org/html/2508.21278v1), [SafeSwitch](https://aclanthology.org/2025.findings-emnlp.366.pdf), [RepBend](https://aclanthology.org/2025.acl-long.1173.pdf), [Circuit Breakers](https://arxiv.org/pdf/2406.04313), [SimPO](https://arxiv.org/html/2405.14734v1), [HarmBench](https://www.harmbench.org/), [OR-Bench](https://arxiv.org/abs/2405.20947), [MT-Bench](https://arxiv.org/abs/2306.05685), [XSTest](https://arxiv.org/abs/2308.01263).
