"""Download Chinese intent & sentiment datasets.  # 模块描述：下载中文意图和情感数据集

Datasets used:  # 使用的数据集
  - Intent:     HITlilingzhi/SMP2017ECDT-DATA — 31 intent classes, stratified sample 200  # 意图数据集：SMP2017，31类意图，分层采样200条
  - Sentiment:  lansinuote/ChnSentiCorp — Chinese product review sentiment (0/1)  # 情感数据集：中文产品评论情感（0/1二分类）

Saves:  # 保存的文件
  - intent.csv    (columns: text, intent)  # 意图数据CSV，包含文本和意图标签列
  - sentiment.csv (columns: text, sentiment)  # 情感数据CSV，包含文本和情感标签列
"""

import os  # 导入操作系统模块，用于设置环境变量
import sys  # 导入系统模块，用于退出程序
import csv  # 导入CSV模块，用于配置CSV写入参数
from pathlib import Path  # 导入路径处理工具

# Configure HuggingFace mirror for faster access in China
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 设置HuggingFace国内镜像加速下载

try:  # 尝试导入必要依赖
    import pandas as pd  # 导入pandas数据处理库
    from datasets import load_dataset  # 导入HuggingFace datasets加载工具
except ImportError as exc:  # 导入失败时处理
    missing = exc.name  # 获取缺失的包名
    print(f"Missing dependency: {missing}")  # 提示缺失的依赖
    print("Install with:  pip install datasets pandas torch")  # 给出安装命令
    sys.exit(1)  # 退出程序

try:  # 尝试导入PyTorch
    import torch  # noqa: F401 — verify PyTorch is available  # 验证PyTorch是否可用（未使用noqa忽略）
except ImportError:  # PyTorch未安装
    print("PyTorch not installed. Install with:  pip install torch")  # 提示安装命令
    sys.exit(1)  # 退出程序

NUM_ROWS = 200  # 目标采样数量
# 修改路径指向实际的数据位置
DATA_DIR = Path("H:/AI chat/SMP2017-ECDT/LREC/ReleasedData/Task1data/train")  # SMP2017数据集本地路径


def download_intent_dataset() -> pd.DataFrame:  # 下载/加载意图分类数据集
    """Load SMP2017 Chinese intent classification data with stratified sampling.  # 从本地加载SMP2017意图数据并分层采样

    Uses HITlilingzhi/SMP2017ECDT-DATA which contains 31 intent classes.  # 使用SMP2017数据集，包含31个意图类别
    Performs stratified sampling to get ~6-7 samples per class (200 total).  # 分层采样：每类约6-7条，共200条
    Columns: text, intent (from filename).  # 输出列：text(文本), intent(意图标签)
    """
    if not DATA_DIR.exists():  # 检查数据目录是否存在
        raise FileNotFoundError(  # 抛出文件未找到异常
            f"SMP2017 data directory not found: {DATA_DIR}\n"  # 报告目录不存在
            "Please download from: https://github.com/HITlilingzhi/SMP2017ECDT-DATA"  # 给出下载地址
        )

    # Collect all training files (31 intent classes)
    train_files = sorted(DATA_DIR.glob("train_*.txt"))  # 获取所有train_*.txt文件（每个文件代表一个意图类）

    if not train_files:  # 如果没有找到训练文件
        raise FileNotFoundError(f"No training files found in {DATA_DIR}")  # 抛出异常

    # Extract intent from filename and collect data
    all_data = []  # 初始化数据收集列表
    for file_path in train_files:  # 遍历每个意图类的训练文件
        intent = file_path.stem.replace("train_", "")  # 从文件名提取意图标签，如"train_app.txt" → "app"

        with open(file_path, "r", encoding="utf-8") as f:  # 以UTF-8编码打开文件
            lines = [line.strip() for line in f if line.strip()]  # 读取非空行并去除首尾空白

        for text in lines:  # 遍历每行文本
            all_data.append({"text": text, "intent": intent})  # 将文本和意图标签添加到数据列表

    # Create DataFrame
    df = pd.DataFrame(all_data)  # 将数据列表转为DataFrame

    print(f"[INFO] Total samples: {len(df)}")  # 打印总样本数

    # 优化方案：两阶段抽样
    # 阶段1: 每个类别抽7条（或不足7条则全抽），内存中最多 31*7=217 条
    sampled_dfs = []  # 初始化采样后的DataFrame列表
    for intent in df["intent"].unique():  # 遍历每个意图类别
        intent_df = df[df["intent"] == intent]  # 筛选该类别的所有样本
        n_samples = min(7, len(intent_df))  # 每类最多抽7条，不足则全抽
        sampled = intent_df.sample(n=n_samples, random_state=42)  # 随机抽样n条
        sampled_dfs.append(sampled)  # 添加到列表

    sample_df = pd.concat(sampled_dfs, ignore_index=True)  # 合并所有采样结果

    print(f"[INFO] After class sampling: {len(sample_df)} rows")  # 打印第一阶段采样结果

    # 阶段2: 在这 200+ 条小数据上，随机抽取精确的 200 条
    # 复杂度 O(1)，极快
    result_df = sample_df.sample(n=NUM_ROWS, random_state=42).reset_index(drop=True)  # 从中间结果中精确抽取200条

    print(f"[INFO] Final samples: {len(result_df)}")  # 打印最终样本数

    return result_df[["text", "intent"]]  # 只返回text和intent两列


def download_sentiment_dataset() -> pd.DataFrame:  # 下载/加载情感分析数据集
    """Load ChnSentiCorp sentiment analysis with stratified sampling.  # 从HuggingFace加载ChnSentiCorp情感数据集并分层采样

    Uses lansinuote/ChnSentiCorp which contains Chinese product reviews  # 使用ChnSentiCorp中文产品评论数据集
    with binary sentiment labels (0=negative, 1=positive).  # 二分类标签：0=负面，1=正面
    Performs stratified sampling to get 100 samples per class (200 total).  # 分层采样：每类100条，共200条
    """
    ds = load_dataset(  # 从HuggingFace加载远程数据集
        "lansinuote/ChnSentiCorp",  # 数据集标识符
        split="train",  # 使用训练集split
        streaming=True,  # 使用流式加载，节省内存
    )

    # Collect all data first
    rows = []  # 初始化行收集列表
    for item in ds:  # 遍历流式数据集
        rows.append(item)  # 将每条数据添加到列表

    df = pd.DataFrame(rows)  # 转为DataFrame

    # Standardise column names: text -> text, label -> sentiment
    col_map: dict[str, str] = {}  # 初始化列名映射字典
    for candidate in ("text", "sentence", "content", "review"):  # 尝试匹配文本列的候选名
        if candidate in df.columns:  # 如果找到了匹配的列名
            col_map[candidate] = "text"  # 映射为"text"
            break  # 找到即停止
    for candidate in ("sentiment", "label"):  # 尝试匹配情感标签列的候选名
        if candidate in df.columns:  # 如果找到了匹配的列名
            col_map[candidate] = "sentiment"  # 映射为"sentiment"
            break  # 找到即停止
    df = df.rename(columns=col_map).loc[:, ["text", "sentiment"]]  # 重命名列并只保留需要的两列

    # Stratified sampling: 100 samples per class (200 total)
    samples_per_class = NUM_ROWS // df["sentiment"].nunique()  # 每类采样数 = 总数 / 类别数

    sampled_dfs = []  # 初始化采样结果列表
    for sentiment in df["sentiment"].unique():  # 遍历每个情感类别
        sentiment_df = df[df["sentiment"] == sentiment]  # 筛选该类别的所有样本

        # Sample up to samples_per_class (or all if fewer available)
        n_samples = min(samples_per_class, len(sentiment_df))  # 每类最多采样samples_per_class条
        sampled = sentiment_df.sample(n=n_samples, random_state=42)  # 随机抽样
        sampled_dfs.append(sampled)  # 添加到列表

    result_df = pd.concat(sampled_dfs, ignore_index=True)  # 合并所有采样结果

    # Shuffle the final result
    result_df = result_df.sample(frac=1, random_state=42).reset_index(drop=True)  # 随机打乱全部数据

    return result_df.loc[:, ["text", "sentiment"]]  # 返回text和sentiment两列


def main() -> None:  # 主函数
    print("Downloading SMP2017 intent dataset (31 classes, stratified sample 200) ...")  # 打印开始信息
    intent_df = download_intent_dataset()  # 加载意图数据集
    intent_df.to_csv("data/raw/intent.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_NONNUMERIC)  # 保存为CSV
    print(f"  -> data/raw/intent.csv  ({len(intent_df)} rows, {intent_df['intent'].nunique()} classes)")  # 打印结果

    print("Downloading ChnSentiCorp sentiment dataset ...")  # 打印开始信息
    sentiment_df = download_sentiment_dataset()  # 加载情感数据集
    sentiment_df.to_csv("data/raw/sentiment.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_NONNUMERIC)  # 保存为CSV
    print(f"  -> data/raw/sentiment.csv  ({len(sentiment_df)} rows)")  # 打印结果

    print("Done.")  # 打印完成信息


if __name__ == "__main__":  # 脚本直接运行时执行
    main()  # 调用主函数
