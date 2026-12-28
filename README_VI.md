# NonNULL Framework — Nhánh Nghiên Cứu `v3.0-exp` (`NonNULL-Boundary-Study-v3exp`)

[English](README.md) | [Tiếng Việt](README_VI.md)

**Nghiên Cứu Điều Kiện Biên & Kết Quả Âm Tính Khóa Trước:** *Bảo Toàn Đa Dạng Cấu Trúc so với Sụp Đổ Năng Lực Giải Bài trong Tự Huấn Luyện Lặp Reset-from-Base QLoRA có Kiểm Chứng*

- **Tác giả:** Giang Nhân Nghĩa (*The NonNULL Project*)
- **Kho mã nguồn hệ sinh thái:** https://github.com/GiangNhanNghia/NonNULL-Framework
- **DOI Nghiên cứu (`v3.0-exp`):** https://doi.org/10.5281/zenodo.25713656
- **Phiên bản sản xuất (Concept DOI):** https://doi.org/10.5281/zenodo.24491428 (`v2.1.0`: `10.5281/zenodo.25687779`, `v2.0`: `10.5281/zenodo.25441284`)
- **Ngày hoàn tất kiểm định:** 24/12/2026
- **Phán quyết khóa trước:** `SMALL_OR_UNCLEAR`

## Nội dung gói lưu trữ

- `BOUNDARY_STUDY_V3EXP_EN.md` — Toàn bộ báo cáo kỹ thuật bằng tiếng Anh (đã làm sạch Markdown & LaTeX).
- `BOUNDARY_STUDY_V3EXP_VI.md` — Toàn bộ báo cáo kỹ thuật bằng tiếng Việt (đã làm sạch Markdown & LaTeX).
- `results/` — Toàn bộ tệp nhật ký thực nghiệm JSON:
  - `results/step1_diagnostics_report.json`
  - `results/wise0p5_preregistered_fair_test.json`
  - `results/phase1_math/phase1_math_3arms_report.json`
  - `results/phase1_math/phase1_math_FINAL_report.json`
  - `results/phase2_python/python_gen0_report.json`
  - `results/phase2_python/python_top1_report.json`
  - `results/phase2_python/python_mirror_vs_top1_report.json`
  - `results/phase2_python/python_3arms_report.json`
  - `results/phase2_python/python_t5_top1_vs_mirror_report.json`

## Kết quả cốt lõi

Trên mô hình nền 4-bit đóng băng (`Qwen2.5-7B-Instruct`) + QLoRA hạng thấp khởi tạo lại từ nền (`r=16`) + bộ kiểm chứng tất định 100% (`GSM8K`/`MATH-500`, `MBPP` -> `HumanEval`):
- `Mirror + WiSE 0.5` bảo toàn độ đa dạng cấu trúc (`fixed_d3`, Exact Hurlbert Rarefaction tại `m=50,000`) vượt trội rõ rệt so với `Top-1 + WiSE 0.5` (`+0.0191` Toán `t=3`, `+0.0406` Python `t=3`, `+0.0398` Python `t=5`; toàn bộ `p < 1e-6`).
- Tuy nhiên, nhánh `Verified Top-1` **không xảy ra sụp đổ `Pass@32`** ngay cả ở `t=5` trên HumanEval (`93.29%` dù `valid_d3` giảm `-25.7%`), và khi áp dụng công bằng `WiSE-FT 0.5`, khoảng cách giữa `Mirror` và `Naive` thu hẹp xuống dưới ngưỡng khóa trước `delta = 0.015` (`+0.0065` Toán, `+0.0030` Python; McNemar `p >= 0.289`).

Nhánh thực nghiệm này được lưu trữ minh bạch trong hệ sinh thái nghiên cứu **NonNULL Framework** và **không** thay thế các bản phát hành chính thức `v2.0` / `v2.1.0`.
