"""
测试参数解析的简单脚本
"""
import argparse

def test_args():
    # 解析参数
    parser = argparse.ArgumentParser(description="结合两种方法的遗忘学习实现")
    
    # 基础参数
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--dataset_code", type=str, default="ml-100k", help="数据集代码")
    parser.add_argument("--llm_base_model", type=str, default="llama7b", help="基础模型")
    
    # 遗忘学习参数
    parser.add_argument("--max_unlearn_steps", type=int, default=1000, help="最大遗忘步数")
    parser.add_argument("--bad_weight", type=float, default=0.5, help="有害损失权重")
    parser.add_argument("--random_weight", type=float, default=1.0, help="随机损失权重")
    parser.add_argument("--normal_weight", type=float, default=1.0, help="正常损失权重")
    parser.add_argument("--max_bad_loss", type=float, default=100.0, help="最大有害损失阈值")
    parser.add_argument("--lr", type=float, default=2e-6, help="学习率")
    parser.add_argument("--save_every", type=int, default=500, help="保存间隔")
    
    # 日志参数
    parser.add_argument("--log_file", type=str, default="logs/combined_unlearning.log", help="日志文件")
    
    args = parser.parse_args()
    
    print("参数解析成功！")
    print(f"max_unlearn_steps: {args.max_unlearn_steps}")
    print(f"lr: {args.lr}")
    print(f"bad_weight: {args.bad_weight}")
    print(f"dataset_code: {args.dataset_code}")
    
    return args

if __name__ == "__main__":
    test_args()
