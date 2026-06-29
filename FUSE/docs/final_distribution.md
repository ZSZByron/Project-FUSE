# Final Distribution Report

## Overview
- **Total Samples**: 4582
- **Generation**: Task 11 - Final Balancing and Output
- **Date**: 2026-06-17 21:23:31

## State Distribution Balance

### Final Counts vs Targets
- State 0: 400 samples (target: 400) ✓ [gap: +0]
- State 1: 307 samples (target: 300) ↓ [gap: -7]
- State 2: 412 samples (target: 300) ↓ [gap: -112]
- State 3: 335 samples (target: 300) ↓ [gap: -35]
- State 4: 388 samples (target: 300) ↓ [gap: -88]
- State 5: 345 samples (target: 300) ↓ [gap: -45]
- State 6: 408 samples (target: 400) ↓ [gap: -8]
- State 7: 310 samples (target: 300) ↓ [gap: -10]
- State 8: 403 samples (target: 400) ↓ [gap: -3]
- State 9: 329 samples (target: 300) ↓ [gap: -29]
- State 10: 300 samples (target: 300) ✓ [gap: +0]
- State 11: 406 samples (target: 400) ↓ [gap: -6]
- State 12: 37 samples (target: 137) ⚠️ [gap: +100]
- State 13: 45 samples (target: 145) ⚠️ [gap: +100]
- State 14: 157 samples (target: 300) ⚠️ [gap: +143]

### Statistics
- **Mean per State**: 305.5
- **Standard Deviation**: 121.7
- **Target Std ≤ 30**: ❌ FAILED

### Balance Status
- **States within ±10% of target**: 8/15
- **States within ±20% of target**: 10/15

## Emotion Distribution
- happy: 1505 samples (32.8%)
- angry: 834 samples (18.2%)
- neutral: 724 samples (15.8%)
- sad: 607 samples (13.2%)
- fear: 532 samples (11.6%)
- surprise: 380 samples (8.3%)

## Coarse Emotion Distribution
- 负面: 1723 samples (37.6%)
- 正面: 1509 samples (32.9%)
- 中性: 1350 samples (29.5%)

## Intent Distribution
- 建议: 1121 samples (24.5%)
- 投诉: 1119 samples (24.4%)
- 咨询: 1068 samples (23.3%)
- 表扬: 1035 samples (22.6%)
- 其它: 239 samples (5.2%)

## Fine Intent Distribution
- 观点-赞扬: 891 samples (19.4%) ✓
- 资讯-分享: 813 samples (17.7%) ✓
- 建议-建议: 718 samples (15.7%) ✓
- 观点-指责: 663 samples (14.5%) ✓
- 其它: 239 samples (5.2%) ✓
- 建议: 223 samples (4.9%) ✓
- 观点-批评: 204 samples (4.5%) ✓
- 建议-呼吁: 180 samples (3.9%) ✓
- 表扬: 144 samples (3.1%) ✓
- 观点-抱怨: 96 samples (2.1%) ✓
- 表达-吐槽: 89 samples (1.9%) ✓
- 资讯-推测: 89 samples (1.9%) ✓
- 投诉: 67 samples (1.5%) ✓
- 咨询: 56 samples (1.2%) ✓
- 资讯-求证: 56 samples (1.2%) ✓
- 资讯-提问: 54 samples (1.2%) ✓

## Data Sources
- smp_labeled: 3853 samples (84.1%)
- train_augmented: 729 samples (15.9%)

## Summary
- **Balance Quality**: ❌ NEEDS ATTENTION
- **Fine Intent Coverage**: ✓ COMPLETE
- **Total States Covered**: 15/15
- **Confidence Range**: 0.235 - 1.000
