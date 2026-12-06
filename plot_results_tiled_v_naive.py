import pandas as pd
import matplotlib.pyplot as plt

# Load both benchmark datasets
naive_df = pd.read_csv("naive_baseline.csv")
tiled_df = pd.read_csv("tiledGemm.csv")

# Merge on N so both series align cleanly on the x-axis
merged = pd.merge(naive_df, tiled_df, on="N", suffixes=("_naive", "_tiled"))

# Hardware cache boundaries for AMD Ryzen 7 PRO 8840HS (Zen 4)
# Working set for 3 N x N double matrices = 3 * N^2 * 8 bytes
# L1d = 32 KB -> N ~ 37 | L2 = 1 MB -> N ~ 209 | L3 = 16 MB -> N ~ 836
cache_boundaries = [
    (37, "L1d (32 KB)", "#555555"),
    (209, "L2 (1 MB)", "#777777"),
    (836, "L3 (16 MB)", "#999999"),
]

plt.style.use("seaborn-v0_8-whitegrid")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8.5), dpi=300, sharex=True)

# --- Plot 1: Raw Throughput (GFLOPS) vs Matrix Size N ---
ax1.plot(
    merged["N"], merged["gflops_naive"],
    marker="o", linewidth=2, color="#d95f02", label="Naive GEMM (i, j, k)"
)
ax1.plot(
    merged["N"], merged["gflops_tiled"],
    marker="s", linewidth=2.2, color="#1b9e77", label="Tiled GEMM (64x64, i-k-j)"
)

for n_bound, label, color in cache_boundaries:
    ax1.axvline(x=n_bound, linestyle="--", linewidth=1.1, color=color, alpha=0.8)
    ax1.text(
        n_bound * 1.04, 23.5,
        label, rotation=90, verticalalignment="top", fontsize=8.5, color=color
    )

ax1.set_xscale("log", base=2)
ax1.set_ylabel("Throughput (GFLOPS)", fontsize=11, fontweight="bold")
ax1.set_title(
    "HACKE DGEMM: Naive Baseline vs. Cache-Blocked Tiling\n"
    "(AMD Ryzen 7 PRO 8840HS | Single-Core Theoretical Peak: 81.6 GFLOPS)",
    fontsize=12, fontweight="bold", pad=12
)
ax1.legend(frameon=True, fontsize=10, loc="upper right")

# --- Plot 2: Theoretical Peak Utilization (%) vs 5% Baseline ---
ax2.plot(
    merged["N"], merged["pct_peak_naive"],
    marker="o", linewidth=2, color="#d95f02", label="Naive Utilization (%)"
)
ax2.plot(
    merged["N"], merged["pct_peak_tiled"],
    marker="s", linewidth=2.2, color="#1b9e77", label="Tiled Utilization (%)"
)

# 5% Naive Baseline Reference Line + Shaded Gain Region
ax2.axhline(
    y=5.0, linestyle="--", linewidth=1.4, color="#b2182b",
    label="5% Naive Baseline Ceiling"
)
ax2.fill_between(
    merged["N"], 5.0, merged["pct_peak_tiled"],
    where=(merged["pct_peak_tiled"] >= 5.0),
    color="#1b9e77", alpha=0.12, interpolate=True
)

for n_bound, _, color in cache_boundaries:
    ax2.axvline(x=n_bound, linestyle="--", linewidth=1.1, color=color, alpha=0.8)

ax2.set_xscale("log", base=2)
ax2.set_xticks(merged["N"])
ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
plt.xticks(rotation=45)

ax2.set_ylim(0, max(35, merged["pct_peak_tiled"].max() * 1.15))
ax2.set_xlabel("Matrix Dimension N (N x N)", fontsize=11, fontweight="bold")
ax2.set_ylabel("Peak Utilization (%)", fontsize=11, fontweight="bold")
ax2.legend(frameon=True, fontsize=10, loc="upper right")

plt.tight_layout()
plt.savefig("gemm_comparison_report.pdf")
print("Saved gemm_comparison_report.pdf successfully!")