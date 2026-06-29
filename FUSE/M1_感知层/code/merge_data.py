#!/usr/bin/env python  # Unix/Linux下指定Python解释器执行
"""
FUSE 数据管道脚本 — CSV → JSONL转换  # 模块描述：将原始CSV数据转换为训练用的JSONL格式
运行: python merge_data.py  # 执行方式
输出: data/processed/train.jsonl, val.jsonl, test.jsonl  # 输出文件
日志: logs/merge_data_{YYYYMMDD_HHMMSS}.log  # 日志文件命名格式
"""

import json  # 导入JSON序列化/反序列化库
import logging  # 导入日志模块
import random  # 导入随机数模块，用于数据打乱
import sys  # 导入系统模块，用于重配置stdout
from pathlib import Path  # 导入路径处理工具
from datetime import datetime  # 导入日期时间工具，用于生成日志文件名的时间戳

import pandas as pd  # 导入pandas数据处理库

# 项目根目录
PROJECT_ROOT = Path(__file__).parent  # 获取脚本所在目录作为项目根目录
CONFIG_PATH = PROJECT_ROOT / "configs" / "label_maps.json"  # 标签映射配置文件路径
CSV_PATH = PROJECT_ROOT / "data" / "processed" / "smp2020_weibo_emotion_intent_1200.csv"  # 输入CSV数据文件路径
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"  # 输出目录
LOG_DIR = PROJECT_ROOT / "logs"  # 日志目录


def setup_logging():  # 配置日志输出
    """配置日志输出到文件和控制台"""  # 同时输出到日志文件和控制台
    LOG_DIR.mkdir(exist_ok=True)  # 确保日志目录存在
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # 生成当前时间戳字符串
    log_file = LOG_DIR / f"merge_data_{timestamp}.log"  # 构建日志文件名

    sys.stdout.reconfigure(encoding="utf-8")  # 重配置标准输出为UTF-8编码

    logging.basicConfig(  # 配置日志系统
        level=logging.INFO,  # 日志级别为INFO
        format="[%(asctime)s] [%(levelname)s] %(message)s",  # 日志格式：时间+级别+消息
        handlers=[  # 设置两个输出处理器
            logging.FileHandler(log_file, encoding="utf-8"),  # 文件处理器，写入日志文件
            logging.StreamHandler(sys.stdout),  # 控制台处理器，打印到终端
        ],
    )
    return log_file  # 返回日志文件路径


def load_config():  # 加载标签映射配置
    """加载label_maps.json配置"""  # 读取label_maps.json中的各类映射关系
    logging.info("[CHECKPOINT load] Loading label_maps.json")  # 记录检查点日志
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:  # 以UTF-8编码打开配置文件
        config = json.load(f)  # 解析JSON为Python字典
    logging.info(  # 记录加载成功的日志
        f"  Loaded config with {config['num_emotions']} emotions, "  # 情感类别数
        f"{config['num_intents']} intents"  # 意图类别数
    )
    return config  # 返回配置字典


def load_and_clean_csv(config):  # 加载并清洗CSV数据
    """加载并清洗CSV数据"""  # 读取CSV、去空、验证标签合法性、去重
    logging.info("[CHECKPOINT clean] Loading and cleaning CSV")  # 记录检查点日志

    # 读取CSV
    df = pd.read_csv(CSV_PATH, encoding="utf-8")  # 从CSV文件读取数据到DataFrame
    logging.info(f"  Original rows: {len(df)}")  # 记录原始数据行数

    # 清洗
    initial_count = len(df)  # 保存初始行数，用于计算丢弃量

    # 去除空文本
    df = df[df["文本"].str.strip() != ""]  # 过滤掉文本为空或纯空格的行

    # 验证标签合法性
    valid_emotions = set(config["emotion2id"].keys())  # 从配置中获取有效情感标签集合
    valid_intents = set(config["fine2coarse_intent_id"].keys())  # 从配置中获取有效意图标签集合（13细粒度）

    df = df[df["情绪标签"].isin(valid_emotions)]  # 保留情感标签在有效集合中的行
    df = df[df["意图标签"].isin(valid_intents)]  # 保留意图标签在有效集合中的行

    logging.info(f"  After validation: {len(df)} rows (dropped {initial_count - len(df)})")  # 记录清洗后的行数和丢弃量

    # 去重（按数据编号去重，保留末次出现，确保数据编号唯一）
    df = df.drop_duplicates(subset=["数据编号"], keep="last")  # 按数据编号去重，保留最后一条
    logging.info(  # 记录去重后的统计
        f"  After deduplication: {len(df)} rows "  # 去重后的行数
        f"(dropped {initial_count - len(df)} duplicates)"  # 丢弃的重复行数
    )

    assert len(df) >= 1100, f"Too many rows dropped: {len(df)} < 1100"  # 断言数据量不能太少
    return df  # 返回清洗后的DataFrame


def encode_data(df, config):  # 对数据进行编码
    """编码数据：细粒度、粗粒度、state_id计算"""  # 将文本标签转为数字ID，并计算粗粒度状态ID
    logging.info("[CHECKPOINT encode] Encoding data")  # 记录检查点日志

    # 细粒度编码
    df["emotion_id"] = df["情绪标签"].map(config["emotion2id"])  # 将情感标签文本映射为数字ID
    df["intent_id"] = df["意图标签"].map(config["fine2coarse_intent_id"])  # 将细粒度意图直接映射为粗粒度intent_id（0-3或-100）

    # 粗粒度映射
    df["coarse_emotion"] = df["情绪标签"].map(config["fine2coarse_emotion"])  # 细粒度情感 → 粗粒度情感（正面/中性/负面）
    df["coarse_intent"] = df["意图标签"].map(config["fine2coarse_intent"])  # 细粒度意图 → 粗粒度意图（投诉/咨询/建议/表扬/其它）

    # state_id计算
    ci_list = config["coarse_intent_list"]  # 粗粒度意图列表（5类）
    ce_list = config["coarse_emotion_list"]  # 粗粒度情感列表（3类）

    def compute_state_id(row):  # 计算单行的状态ID
        ci_idx = ci_list.index(row["coarse_intent"])  # 粗粒度意图在列表中的索引（0-4）
        ce_idx = ce_list.index(row["coarse_emotion"])  # 粗粒度情感在列表中的索引（0-2）
        return ci_idx * 3 + ce_idx  # 状态ID = 意图索引 × 3 + 情感索引，形成5×3=15个唯一状态

    df["state_id"] = df.apply(compute_state_id, axis=1)  # 对每行应用状态ID计算函数

    # 验证state_id公式
    for _, row in df.iterrows():  # 遍历每行验证计算正确性
        expected = ci_list.index(row["coarse_intent"]) * 3 + ce_list.index(  # 重新计算期望值
            row["coarse_emotion"]  # 粗粒度情感
        )
        assert row["state_id"] == expected, f"state_id mismatch: {row['state_id']} != {expected}"  # 断言实际值与期望值一致

    # 统计state_id分布
    logging.info("  State distribution:")  # 记录状态分布标题
    for sid in sorted(df["state_id"].unique()):  # 按state_id排序遍历
        count = (df["state_id"] == sid).sum()  # 统计每个状态ID的样本数
        logging.info(f"    state_id={sid}: {count}")  # 记录该状态的样本数量

    return df  # 返回编码后的DataFrame


def stratified_split(df, config):  # 按状态分层划分数据集
    """按state_id分层划分数据集"""  # 确保每个状态ID在训练/验证/测试集都有代表
    logging.info("[CHECKPOINT split] Stratified split")  # 记录检查点日志

    random.seed(config["seed"])  # 设置随机种子确保可复现

    train_list, val_list, test_list = [], [], []  # 初始化三个划分列表

    # 按state_id分桶
    for sid in sorted(df["state_id"].unique()):  # 遍历每个唯一的状态ID
        bucket = df[df["state_id"] == sid].to_dict("records")  # 将该状态的所有行转为字典列表
        random.shuffle(bucket)  # 随机打乱该桶内的数据

        n = len(bucket)  # 该状态的样本总数
        if n < 5:  # 稀有状态（样本数<5）
            # 稀有状态全部归train
            train_list.extend(bucket)  # 全部加入训练集
            logging.info(f"  state_id={sid}: rare (n={n}) → all to train")  # 记录稀有状态处理
        else:  # 正常状态，按比例划分
            n_train = max(1, int(n * 0.8))  # 训练集：80%，至少1条
            n_val = max(1, int(n * 0.1))  # 验证集：10%，至少1条

            train_list.extend(bucket[:n_train])  # 前80%加入训练集
            val_list.extend(bucket[n_train : n_train + n_val])  # 接下来10%加入验证集
            test_list.extend(bucket[n_train + n_val :])  # 剩余加入测试集

            logging.info(  # 记录划分结果
                f"  state_id={sid}: train={n_train}, val={n_val}, "  # 各集数量
                f"test={n - n_train - n_val}"  # 测试集数量
            )

    logging.info(  # 记录总划分结果
        f"  Total: train={len(train_list)}, val={len(val_list)}, test={len(test_list)}"  # 三个集合的总数
    )

    # 验证train中15种state_id全部出现
    train_state_ids = set(r["state_id"] for r in train_list)  # 收集训练集中所有状态ID
    assert len(train_state_ids) == 15, (  # 断言训练集必须包含全部15种状态
        f"Missing state_ids in train: {set(range(15)) - train_state_ids}"  # 报告缺失的状态ID
    )

    return train_list, val_list, test_list  # 返回三个划分列表


def save_jsonl(data, filepath):  # 保存数据为JSONL格式
    """保存JSONL文件"""  # 将字典列表逐行写入JSONL文件
    with open(filepath, "w", encoding="utf-8") as f:  # 以写入模式打开文件
        for record in data:  # 遍历每条记录
            json_record = {  # 构建JSON记录字典
                "数据编号": record["数据编号"],  # 原始数据编号（血缘追踪）
                "text": record["文本"],  # 原始文本内容
                "emotion_id": int(record["emotion_id"]),  # 情感标签ID（确保为int）
                "intent_id": int(record["intent_id"]),  # 意图标签ID（确保为int）
                "state_id": int(record["state_id"]),  # 粗粒度状态ID（确保为int）
                "coarse_emotion": record["coarse_emotion"],  # 粗粒度情感名称
                "coarse_intent": record["coarse_intent"],  # 粗粒度意图名称
            }
            f.write(json.dumps(json_record, ensure_ascii=False) + "\n")  # 将记录序列化为JSON行并写入文件


def main():  # 主流程入口
    """主流程"""  # 串联所有步骤：加载配置→清洗→编码→划分→保存
    log_file = setup_logging()  # 配置日志系统
    logging.info(f"Log file: {log_file}")  # 记录日志文件位置

    # Step 1: 加载配置
    config = load_config()  # 加载标签映射配置

    # Step 2: 加载清洗
    df = load_and_clean_csv(config)  # 读取并清洗CSV数据

    # Step 3: 编码
    df = encode_data(df, config)  # 对标签进行数字编码和状态ID计算

    # Step 4: 分层划分
    train, val, test = stratified_split(df, config)  # 按state_id分层划分为训练/验证/测试集

    # Step 5: 保存
    logging.info("[CHECKPOINT save] Saving JSONL files")  # 记录检查点日志
    save_jsonl(train, OUTPUT_DIR / "train.jsonl")  # 保存训练集
    save_jsonl(val, OUTPUT_DIR / "val.jsonl")  # 保存验证集
    save_jsonl(test, OUTPUT_DIR / "test.jsonl")  # 保存测试集

    total = len(train) + len(val) + len(test)  # 计算总行数
    assert total == len(df), f"Row count mismatch: {total} != {len(df)}"  # 断言划分后总数不变

    logging.info(  # 记录完成信息
        f"Done! train={len(train)}, val={len(val)}, test={len(test)}, total={total}"  # 各集合大小
    )


if __name__ == "__main__":  # 脚本直接运行时执行
    main()  # 调用主流程
