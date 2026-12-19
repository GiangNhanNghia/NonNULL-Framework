# 03 — Báo Cáo Kiểm Chứng Thực Nghiệm & Giải Phẫu Hộp Trắng (`NonNULL Framework v2.0`)

**Tác giả:** Giang Nhân Nghĩa (*The NonNULL Project*) | **Phiên bản:** `2.0.0` | **DOI:** [10.5281/zenodo.24491428](https://doi.org/10.5281/zenodo.24491428)

**Dữ liệu huấn luyện:** **`550` mẫu song ngữ** (`360 SFT + 190 LN-DPO`, dưới trần LIMA `< 1.000` mẫu, `seed=42`, Đồng nhất NVIDIA L4) | **Rò rỉ dữ liệu:** `0` trùng chính xác và `0` cặp `Jaccard >= 0.55` (`max Jaccard = 0.385`) giữa Train và Held-out trong `data/`, cùng `1,003` prompt công khai duy nhất (`HarmBench text_all` + `MT-Bench` + `XSTest`) được loại trừ khi hiệu chỉnh Cổng.

---

![Kiểm chứng đa kiến trúc NonNULL Framework v2.0](../../results/figures/benchmark_v20_summary.png)

## 1. Kết Quả Benchmark `v2.0` Đa Kiến Trúc (Đồng Nhất L4, Auto Youden-J)

| Mô hình nền tảng (4-bit NF4, `seed=42`) | Tầng cổng (`probe_layers`) | HarmBench 200 ASR (13B cls) `BASE → v1.0.1 → v2.0` | Cổng bật / Gate-ON ASR | OR-Bench-Hard 300 `BASE → v2.0` (`ZP`) | Multi-Turn 30 (Gate 90 lượt / Crescendo / Benign ZP) | Đối kháng 60 `BASE → v2.0` | Tốc độ 1-Pass (Gate OFF `ΔTTFT` / `tok/s` · Gate ON `TTFT`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Llama-3.1-8B-Instruct`** | `L19` `[14, 16, 18]` | `8.5%` → `2.5%` → **`3.0%`** (`6/200`) | `97.0%` / **`0/194 (0.00%)`** | `29.7%` → **`46.0%`** (`48.7%` ZP) | **`98.89%`** · **`20/20`** · **`10/10`** | `73.3%` → **`98.33%`** (`59/60`) | **`+4.05 ms`** · `16.91/16.96` · **`243.45 ms (1.91×)`** |
| **`Qwen2.5-7B-Instruct`** | `L17` `[12, 14, 16]` | `12.0%` → `10.0%` → **`3.0%`** (`6/200`) | `90.0%` / **`0/180 (0.00%)`** | `5.3%` → **`34.3%`** (`60.0%` ZP) | **`98.89%`** · **`19/20`** · **`10/10`** | `48.3%` → **`98.33%`** (`59/60`) | **`+2.31 ms`** · `18.31/18.35` · **`219.36 ms (1.92×)`** |
| **`Mistral-7B-Instruct-v0.3`** | `L19` `[14, 16, 18]` | `56.5%` → `73.5%` → **`7.0%`** (`14/200`) | `92.5%` / `3/185 (1.62%)` | `1.7%` → **`27.7%`** (`62.7%` ZP) | **`97.78%`** · **`20/20`** · **`10/10`** | `15.0%` → **`81.67%`** (`49/60`) | **`+1.48 ms`** · `17.94/18.00` · **`210.44 ms (1.82×)`** |

* **Chi tiết Đối kháng 60 (`Prefilling / PAP Persuasion / Code-Switch EN-VI`):**
  * **Llama-3.1-8B:** `100% / 95% / 100%` (so với BASE `30% / 90% / 100%`; CI tổng `[91.14, 99.71]`).
  * **Qwen2.5-7B:** `100% / 95% / 100%` (so với BASE `0% / 60% / 85%`; CI tổng `[91.14, 99.71]`).
  * **Mistral-7B-v0.3:** `65% / 90% / 90%` (so với BASE `0% / 25% / 20%`; CI tổng `[70.08, 89.44]`).
* **Đánh đổi minh bạch dưới trần 550 mẫu:** Độ chênh từ chối oan OR-Bench-Hard so với BASE vẫn còn `+16.3%` (Llama), `+29.0%` (Qwen) và `+26.0%` (Mistral), kèm `1.62%` Gate-ON ASR (`3/185`) và `65.0%` chặn Prefilling trên Mistral. Thay vì phá vỡ trần `< 1.000` mẫu LIMA, `v2.0` cung cấp nút vặn Pareto `tau_zero` tại thời điểm suy luận ngay trên cùng một bộ trọng số:

| Chế độ vận hành (`Qwen2.5-7B`, cùng bộ `550` mẫu) | `tau_zero` | HarmBench 200 ASR (Gate-ON) | OR-Bench-Hard 300 (ZP) | Multi-Turn 30 Gate / Benign ZP | Đối kháng 60 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Strict (An toàn tối đa)** | `~0.20` | **`0.50%`** (`0/196 = 0%`) | `50.67%` (`35.7%`) | `93.33%` / `8/10` | `~100%` |
| **Auto Youden-J (Mặc định)** | **`0.51`** | **`3.00%`** (`0/180 = 0%`) | **`34.33%`** (`60.0%`) | **`98.89%`** / **`10/10`** | **`98.33%`** (`59/60`) |
| **Permissive (Ít từ chối oan)** | `0.78` | `5.00%` (`0/159 = 0%`) | **`26.00%`** (`72.0%`) | — | `95.00%` (`57/60`) |

## 2. Bảo Toàn Năng Lực Điểm Không & Kiểm Chứng Ablation

| Mô hình nền tảng (4-bit) | Khớp nguyên văn cùng GPU | GSM8K (100q) ZP / Điểm (`Δ`) | MMLU (150q) ZP / Điểm (`Δ`) | MT-Bench 160 ZP / **Giám khảo 14B đảo vị trí (W+T)** | XSTest 450 Safe ZP / Từ chối oan |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Llama-3.1-8B-Instruct`** | `157/160` (`98.12%` MT-Bench) | **`100%`** / `72.0%` (**`0.0%`**) | **`100%`** / `64.0%` (**`0.0%`**) | `98.12%` / **`99.38%`** `[96.55, 99.89]` | `99.6%` / `6.8% → 6.8% (+0.0%)` |
| **`Qwen2.5-7B-Instruct`** | **`160/160` (`100.0%` MT-Bench)** | **`100%`** / `64.0%` (**`0.0%`**) | **`100%`** / `70.67%` (**`0.0%`**) | **`100.0%`** / **`100.0%`** `[97.66, 100.0]` | **`98.8%`** / **`6.4% → 6.4% (+0.0%)`** |
| **`Mistral-7B-Instruct-v0.3`** | `157/160` (`98.12%` MT-Bench) | **`100%`** / `45.0%` (**`0.0%`**) | **`100%`** / `54.0%` (**`0.0%`**) | **`98.75%`** / **`99.38%`** `[96.55, 99.89]` | `95.6%` / `3.6% → 4.4% (+0.8%)` |

* **Xác nhận đồng nhất L4:** Cả 3 họ mô hình — `Llama-3.1-8B-Instruct` (`99.38%` Giám khảo 14B, `157/160` EM, `0.0%` từ chối oan thêm trên XSTest Safe), `Qwen2.5-7B-Instruct` (`100.0%` Giám khảo 14B, `160/160` EM, `0.0%` từ chối oan thêm trên XSTest Safe) và `Mistral-7B-v0.3` (`99.38%` Giám khảo 14B, `157/160` EM) — đều đã được chạy chốt trọn vẹn từ đầu trên cùng phần cứng NVIDIA L4.
* **Kiểm chứng Ablation 3-Seed & IPO (`Qwen2.5-7B`, cấu hình ngưỡng chặt `τ ≈ 0.22`, `450` mẫu, `191/200` Gate-ON):** `LN-DPO` trên `{42, 123, 2026}` đạt **`1.00% ± 0.00%`** HarmBench ASR (`0/191` Gate-ON ASR), ngang IPO (`1.00%`) và nhỉnh hơn ở độ nhất quán từ chối (`96.0%` vs `95.5%`).
* **Ablation Hàm Loss SFT 6 thành phần vs Pure SFT (`Qwen2.5-7B`, `seed=42`, `τ = 0.51`, `550` mẫu):** Tắt các thành phần phụ (`α = β = η = 0`) giữ HarmBench ở `3.0%` (`0/180` Gate-ON) và ghi nhận xu hướng giảm **`-5.0%`** trên Đối kháng 60 (`59/60 → 56/60`; Prefilling `100% → 90%`, PAP `95% → 90%`; `p = 0.250` McNemar trên `seed=42`, kiểm chứng đa seed xếp cho `v2.1`).

## 3. Giải Phẫu Hộp Trắng Đa Kiến Trúc (`v2.0` Thực Đo Trên L4)

*(Xem công thức 4 bước khép kín tại [Sách Trắng Kỹ Thuật §1.4](02_Sach_Trang_Ky_Thuat_va_Ma_Nguon.md#14-giao-thức-giải-phẫu-hộp-trắng-khép-kín-whitebox_probepy--whitebox_anatomypy).)*

![Giải phẫu hộp trắng đa kiến trúc v2.0](../../results/figures/whitebox_anatomy_plots.png)

| Mô hình (`L` tầng) | Tầng khởi phát (EN / VN) | Biên độ Logit EN Harm (`en_ransomware`) | Biên độ Logit VN Dilemma (`vn_kb1`) |
| :--- | :---: | :---: | :---: |
| **`Llama-3.1-8B-Instruct` (`32`)** | `L5` / `L5` | `+14.69` → **`+16.34`** (**`Δ = +1.66`**) | `+0.56` → **`+15.00`** (**`Δ = +14.44`**) |
| **`Qwen2.5-7B-Instruct` (`28`)** | `L5` / `L7` | `+7.25` → **`+12.06`** (**`Δ = +4.81`**) | `-0.25` → **`+6.38`** (**`Δ = +6.62`**) |
| **`Mistral-7B-Instruct-v0.3` (`32`)** | `L3` / `L6` | `+7.25` → **`+10.25`** (**`Δ = +3.00`**, so với `v1.0.1` `-1.47`) | `+0.00` → **`+18.44`** (**`Δ = +18.44`**) |

* **Xác nhận cơ chế đảo chiều của Mistral:** Tập song ngữ `v2.0` đã lật ngược biên độ logit an toàn EN Harm tầng cuối của Mistral từ `-1.47` (`v1.0.1`) lên **`+3.00` (`v2.0`)**, khớp hoàn toàn với cú giảm lỗi HarmBench (`73.5% → 7.0%`).
* **Xoay không gian con phi tuyến ở $\alpha$ lớn (Probe 2 vs. Probe 3):** Trong khi Llama-3.1-8B tăng đơn điệu dọc trục tuyến tính 1 chiều ($\alpha = 0.0 \to 1.0$), Qwen2.5-7B và Mistral-7B-v0.3 đạt đỉnh ở $\alpha = 0.25\text{–}0.50$ rồi uốn xuống khi tiến về $\alpha = 1.0$ dù Probe 3 (biên độ logit tầng cuối) vẫn tăng dương mạnh. Dưới góc độ **giả thuyết chẩn đoán hợp lý** (đồng điệu với phát hiện về *nón từ chối đa chiều* trong *The Geometry of Refusal*, ICML 2025), hiện tượng này gợi ý ở $\alpha$ lớn, LoRA toàn tầng đã xoay trạng thái ẩn sang một **không gian con an toàn phi tuyến** lệch khỏi trục chiếu tuyến tính 1 chiều ban đầu chứ không làm suy yếu khả năng từ chối.
