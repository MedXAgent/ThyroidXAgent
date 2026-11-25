#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
训练集报告分词脚本

功能:
1. 遍历 Batch1~Batch15 文件夹下的所有 report.json
2. 排除测试集病例
3. 将 findings 和 hints 拼接为完整报告
4. 使用 jieba 分词（与 KMVE_RG 相同的分词方式）
5. 输出分词后的报告到 CSV 文件

使用方法:
    python tokenize_train_reports.py \
        --data_dir /path/to/ReportData_ROI \
        --test_set_path /path/to/test_set_single.json \
        --technical_word /path/to/Ultrasound-Report-Generation/USdata/key_technical_words.txt \
        --output_path ./train_tokenized_reports.csv
"""

import os
import json
import argparse
import pandas as pd
from tqdm import tqdm

import jieba


def load_test_set(test_set_path):
    """
    加载测试集列表，返回需要排除的病例相对路径集合
    
    Args:
        test_set_path: test_set_single.json 文件路径
    
    Returns:
        set: 测试集病例的相对路径集合 (如 "Batch14/20250611_P331")
    """
    with open(test_set_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    test_rel_paths = set()
    for item in test_data:
        rel_path = item.get('rel_path', '')
        if rel_path:
            test_rel_paths.add(rel_path)
    
    print(f"加载测试集: {len(test_rel_paths)} 个病例")
    return test_rel_paths


def compose_report(findings, hints):
    """
    将 findings 和 hints 拼接为完整报告
    
    格式: 超声发现：[findings]超声提示：[hints]
    """
    # 去除换行符，保持与示例一致
    findings_clean = findings.replace('\n', '') if findings else ''
    hints_clean = hints.replace('\n', '') if hints else ''
    
    report = f"超声发现：{findings_clean}超声提示：{hints_clean}"
    return report


def tokenize_report(report, tokenizer_func):
    """
    使用 jieba 分词，并以空格分隔
    
    Args:
        report: 原始报告文本
        tokenizer_func: jieba.lcut 函数
    
    Returns:
        str: 分词后的文本（空格分隔）
    """
    tokens = tokenizer_func(report)
    # 过滤空白 token
    tokens = [t for t in tokens if t.strip()]
    return ' '.join(tokens)


def collect_reports(data_dir, test_rel_paths, batch_range=(1, 15)):
    """
    收集所有训练集报告
    
    Args:
        data_dir: 数据根目录
        test_rel_paths: 测试集相对路径集合
        batch_range: Batch 范围，默认 (1, 15)
    
    Returns:
        list: 报告数据列表，每个元素为 dict
    """
    reports = []
    skipped_test = 0
    skipped_no_report = 0
    
    # 先收集所有batch的病例目录
    print("扫描数据目录...")
    all_cases = []
    for batch_num in range(batch_range[0], batch_range[1] + 1):
        batch_name = f"Batch{batch_num}"
        batch_dir = os.path.join(data_dir, batch_name)
        
        if not os.path.exists(batch_dir):
            print(f"警告: {batch_dir} 不存在，跳过")
            continue
        
        # 遍历每个病例文件夹
        case_dirs = [d for d in os.listdir(batch_dir) 
                     if os.path.isdir(os.path.join(batch_dir, d))]
        
        for case_name in case_dirs:
            all_cases.append((batch_name, batch_dir, case_name))
    
    print(f"发现 {len(all_cases)} 个病例目录，开始读取报告...")
    
    # 带进度条遍历所有病例
    for batch_name, batch_dir, case_name in tqdm(all_cases, desc="读取报告"):
        rel_path = f"{batch_name}/{case_name}"
        
        # 检查是否在测试集中
        if rel_path in test_rel_paths:
            skipped_test += 1
            continue
        
        # 读取 report.json
        report_path = os.path.join(batch_dir, case_name, 'report.json')
        if not os.path.exists(report_path):
            skipped_no_report += 1
            continue
        
        try:
            with open(report_path, 'r', encoding='utf-8') as f:
                report_data = json.load(f)
            
            findings = report_data.get('findings', '')
            hints = report_data.get('hints', '')
            
            # 跳过空报告
            if not findings and not hints:
                continue
            
            reports.append({
                'case_id': f"{batch_name}_{case_name}",
                'rel_path': rel_path,
                'findings': findings,
                'hints': hints
            })
        except Exception as e:
            print(f"\n读取 {report_path} 失败: {e}")
            continue
    
    print(f"\n收集报告: {len(reports)} 个训练集病例")
    print(f"跳过测试集: {skipped_test} 个")
    print(f"跳过无报告: {skipped_no_report} 个")
    
    return reports


def main():
    parser = argparse.ArgumentParser(description='训练集报告分词')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='报告数据根目录 (包含 Batch1~Batch15)')
    parser.add_argument('--test_set_path', type=str, required=True,
                        help='测试集划分文件路径 (test_set_single.json)')
    parser.add_argument('--technical_word', type=str, default=None,
                        help='jieba 用户词典路径 (可选)')
    parser.add_argument('--output_path', type=str, default='./train_tokenized_reports.csv',
                        help='输出 CSV 文件路径')
    parser.add_argument('--batch_start', type=int, default=1,
                        help='起始 Batch 编号 (默认: 1)')
    parser.add_argument('--batch_end', type=int, default=15,
                        help='结束 Batch 编号 (默认: 15)')
    parser.add_argument('--save_original', action='store_true',
                        help='是否同时保存原始未分词报告')
    
    args = parser.parse_args()
    
    # 加载 jieba 用户词典
    if args.technical_word and os.path.exists(args.technical_word):
        print(f"加载用户词典: {args.technical_word}")
        jieba.load_userdict(args.technical_word)
    else:
        print("未加载用户词典，使用默认分词")
    
    # 加载测试集
    test_rel_paths = load_test_set(args.test_set_path)
    
    # 收集报告
    reports = collect_reports(
        args.data_dir, 
        test_rel_paths, 
        batch_range=(args.batch_start, args.batch_end)
    )
    
    # 分词处理
    print("开始分词...")
    results = []
    for report in tqdm(reports, desc="分词进度"):
        # 拼接完整报告
        full_report = compose_report(report['findings'], report['hints'])
        
        # 分词
        tokenized = tokenize_report(full_report, jieba.lcut)
        
        result = {
            'case_id': report['case_id'],
            'rel_path': report['rel_path'],
            'tokenized_report': tokenized
        }
        
        if args.save_original:
            result['original_report'] = full_report
        
        results.append(result)
    
    # 保存结果
    df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    df.to_csv(args.output_path, index=False, encoding='utf-8-sig')
    print(f"\n结果已保存到: {args.output_path}")
    print(f"总共处理: {len(results)} 个病例")
    
    # 显示示例
    if len(results) > 0:
        print("\n===== 示例输出 =====")
        print(f"Case ID: {results[0]['case_id']}")
        print(f"分词后报告 (前200字符): {results[0]['tokenized_report'][:200]}...")


if __name__ == '__main__':
    main()
