#!/usr/bin/env python3
"""
SMP2017情绪标签校准脚本

对SMP2017数据的模型预测情绪标签进行置信度校准，不修改原始标签，
仅标记数据质量等级用于后续合并决策。

功能:
1. 读取 smp_labeled_with_fine.csv 中的SMP2017子集
2. 根据emo_confidence对SMP2017数据进行质量标记
3. 统计情绪分布并与SMP2020原标签分布对比
4. 生成校准报告

输出:
- 在 smp_labeled_with_fine.csv 中新增 emo_quality 列
- 生成 FUSE/_archive/logs/smp2017_calibration.md 校准报告
"""

import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path
from datetime import datetime
import logging

# 配置日志
log_file = Path('logs/calibration.log')
log_file.parent.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file, encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def main():
    """主函数：执行SMP2017情绪标签校准"""
    
    # 设置路径
    script_dir = Path(__file__).parent
    data_dir = script_dir.parent / "data" / "processed"
    output_dir = script_dir.parent / "logs"
    
    # 确保输出目录存在
    output_dir.mkdir(exist_ok=True)
    
    # 文件路径
    input_file = data_dir / "smp_labeled_with_fine.csv"
    report_file = output_dir / "smp2017_calibration.md"
    
    logger.info(f"开始SMP2017情绪标签校准")
    logger.info(f"输入文件: {input_file}")
    logger.info(f"报告文件: {report_file}")
    
    # 检查输入文件是否存在
    if not input_file.exists():
        logger.error(f"输入文件不存在: {input_file}")
        logger.info("尝试使用 smp_labeled_raw.csv 作为备选输入文件")
        input_file = data_dir / "smp_labeled_raw.csv"
        if not input_file.exists():
            logger.error(f"备选文件也不存在: {input_file}")
            sys.exit(1)
    
    # 读取数据
    try:
        df = pd.read_csv(input_file, encoding='utf-8')
        logger.info(f"成功读取文件，共 {len(df)} 行数据")
    except Exception as e:
        logger.error(f"读取文件失败: {e}")
        sys.exit(1)
    
    # 检查必要列是否存在
    required_columns = ['source', 'emo_confidence', 'pred_emotion']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        logger.error(f"缺少必要列: {missing_columns}")
        sys.exit(1)
    
    # 筛选SMP2017数据
    smp2017_df = df[df['source'] == 'smp2017'].copy()
    logger.info(f"筛选出SMP2017数据: {len(smp2017_df)} 行")
    
    if len(smp2017_df) == 0:
        logger.error("未找到SMP2017数据")
        sys.exit(1)
    
    # 1. 质量标记：根据emo_confidence划分质量等级
    def assign_quality(confidence):
        if confidence >= 0.7:
            return 'high'
        elif confidence >= 0.5:
            return 'medium'
        else:
            return 'low'
    
    smp2017_df['emo_quality'] = smp2017_df['emo_confidence'].apply(assign_quality)
    
    # 2. 统计SMP2017情绪分布
    smp2017_emotion_dist = smp2017_df['pred_emotion'].value_counts().sort_index()
    smp2017_quality_dist = smp2017_df['emo_quality'].value_counts().sort_index()
    
    # 3. 获取SMP2020原标签分布作为对比基准
    smp2020_df = df[df['source'] == 'smp2020'].copy()
    if len(smp2020_df) > 0:
        smp2020_emotion_dist = smp2020_df['smp_emotion'].value_counts().sort_index()
    else:
        smp2020_emotion_dist = pd.Series(dtype=int)
    
    # 4. 识别异常分布
    def detect_abnormal_distribution(emotion_dist, threshold=0.5):
        """检测情绪分布异常"""
        total = emotion_dist.sum()
        abnormal_emotions = []
        
        for emotion, count in emotion_dist.items():
            ratio = count / total
            if ratio > threshold:
                abnormal_emotions.append({
                    'emotion': emotion,
                    'count': count,
                    'ratio': ratio,
                    'description': f"{emotion}占比{ratio:.2%}，超过阈值{threshold:.0%}"
                })
        
        return abnormal_emotions
    
    smp2017_abnormal = detect_abnormal_distribution(smp2017_emotion_dist)
    
    # 5. 更新原始CSV文件（添加emo_quality列）
    # 首先确保所有行都有emo_quality列（SMP2020和其他数据质量标记为'high'）
    if 'emo_quality' not in df.columns:
        df['emo_quality'] = 'high'  # SMP2020和其他数据默认高质量
    
    # 更新SMP2017数据的emo_quality
    smp2020_indices = df[df['source'] == 'smp2020'].index
    smp2017_indices = df[df['source'] == 'smp2017'].index
    
    df.loc[smp2017_indices, 'emo_quality'] = smp2017_df['emo_quality']
    
    # 保存更新后的文件
    try:
        df.to_csv(input_file, index=False, encoding='utf-8')
        logger.info(f"成功保存更新后的文件: {input_file}")
    except Exception as e:
        logger.error(f"保存文件失败: {e}")
        sys.exit(1)
    
    # 6. 生成校准报告
    generate_calibration_report(
        report_file=report_file,
        total_smp2017=len(smp2017_df),
        emotion_distribution=smp2017_emotion_dist.to_dict(),
        quality_distribution=smp2017_quality_dist.to_dict(),
        abnormal_emotions=smp2017_abnormal,
        smp2020_baseline=smp2020_emotion_dist.to_dict() if len(smp2020_df) > 0 else None,
        calibration_date=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    )
    
    logger.info("SMP2017情绪标签校准完成")
    
    # 打印摘要统计
    print("\n" + "="*50)
    print("SMP2017情绪标签校准摘要")
    print("="*50)
    print(f"总数据量: {len(smp2017_df)} 条")
    print(f"高质量数据 (≥0.7): {len(smp2017_df[smp2017_df['emo_quality'] == 'high'])} 条")
    print(f"中等质量数据 (0.5-0.7): {len(smp2017_df[smp2017_df['emo_quality'] == 'medium'])} 条")  
    print(f"低质量数据 (<0.5): {len(smp2017_df[smp2017_df['emo_quality'] == 'low'])} 条")
    print(f"高质量比例: {len(smp2017_df[smp2017_df['emo_quality'] == 'high'])/len(smp2017_df):.1%}")
    
    if smp2017_abnormal:
        print(f"\n⚠️  发现 {len(smp2017_abnormal)} 种异常情绪分布:")
        for item in smp2017_abnormal:
            print(f"   - {item['description']}")
    
    print(f"\n详细报告已生成: {report_file}")
    print("="*50)

def generate_calibration_report(report_file, total_smp2017, emotion_distribution, 
                              quality_distribution, abnormal_emotions, smp2020_baseline, 
                              calibration_date):
    """生成校准报告"""
    
    report_content = f"""# SMP2017情绪标签校准报告

**生成时间**: {calibration_date}
**数据来源**: smp_labeled_with_fine.csv
**SMP2017数据量**: {total_smp2017} 条

## 1. 质量标记统计

| 质量等级 | 数量 | 占比 | 说明 |
|---------|------|------|------|
| 高质量 (confidence ≥ 0.7) | {quality_distribution.get('high', 0)} | {quality_distribution.get('high', 0)/total_smp2017:.1%} | 数据可靠，可用于训练 |
| 中等质量 (0.5 ≤ confidence < 0.7) | {quality_distribution.get('medium', 0)} | {quality_distribution.get('medium', 0)/total_smp2017:.1%} | 数据可用，需谨慎 |
| 低质量 (confidence < 0.5) | {quality_distribution.get('low', 0)} | {quality_distribution.get('low', 0)/total_smp2017:.1%} | 数据质量较低，建议在合并时过滤 |

## 2. 情绪分布统计

### SMP2017模型预测分布

| 情绪 | 数量 | 占比 |
|------|------|------|
"""
    
    for emotion, count in sorted(emotion_distribution.items()):
        ratio = count / total_smp2017
        report_content += f"| {emotion} | {count} | {ratio:.1%} |\n"
    
    # 如果有SMP2020基准数据，进行对比
    if smp2020_baseline and len(smp2020_baseline) > 0:
        report_content += f"""
### SMP2020原标签分布（对比基准）

| 情绪 | 数量 | 占比 |
|------|------|------|
"""
        total_smp2020 = sum(smp2020_baseline.values())
        for emotion, count in sorted(smp2020_baseline.items()):
            ratio = count / total_smp2020 if total_smp2020 > 0 else 0
            report_content += f"| {emotion} | {count} | {ratio:.1%} |\n"
        
        report_content += f"""
## 3. 分布差异分析

SMP2017和SMP2020的情绪分布存在以下主要差异：
"""
        
        # 计算分布差异
        smp2017_total = sum(emotion_distribution.values())
        smp2020_total = total_smp2020
        
        emotions = set(emotion_distribution.keys()).union(set(smp2020_baseline.keys()))
        
        for emotion in sorted(emotions):
            smp2017_ratio = emotion_distribution.get(emotion, 0) / smp2017_total if smp2017_total > 0 else 0
            smp2020_ratio = smp2020_baseline.get(emotion, 0) / smp2020_total if smp2020_total > 0 else 0
            
            diff_ratio = abs(smp2017_ratio - smp2020_ratio)
            if diff_ratio > 0.1:  # 超过10%的差异标记
                report_content += f"- **{emotion}**: SMP2017({smp2017_ratio:.1%}) vs SMP2020({smp2020_ratio:.1%}), 差异{diff_ratio:.1%}\n"
    
    # 异常分布警告
    if abnormal_emotions:
        report_content += f"""
## 4. 异常分布警告 ⚠️

发现以下情绪分布异常：
"""
        for item in abnormal_emotions:
            report_content += f"- **{item['emotion']}**: {item['description']}\n"
    
    report_content += f"""
## 5. 合并建议

1. **数据质量过滤**: 
   - 建议在合并时过滤掉 emo_quality="low" 的数据（{quality_distribution.get('low', 0)} 条）
   - 保留 emo_quality="high" 和 "medium" 的数据用于训练

2. **数据优先级**:
   - SMP2020原标签数据（高质量）> SMP2017高质量数据 > SMP2017中等质量数据

3. **训练注意事项**:
   - SMP2017的低质量数据可能导致模型偏差，建议谨慎使用
   - 监控训练过程中的SMP2017样本表现

## 6. 技术细节

- **置信度计算**: 模型预测的softmax最大值
- **质量阈值**: 
  - 高质量: confidence ≥ 0.7
  - 中等质量: 0.5 ≤ confidence < 0.7  
  - 低质量: confidence < 0.5
- **不修改原始情绪标签**: 仅标记质量等级，保留模型预测结果

---
*报告生成时间: {calibration_date}*
"""
    
    # 保存报告
    try:
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_content)
        logger.info(f"校准报告已生成: {report_file}")
    except Exception as e:
        logger.error(f"保存报告失败: {e}")

if __name__ == "__main__":
    main()