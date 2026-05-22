#!/bin/bash

# 脚本名称：run_all_py.sh
# 功能：运行当前目录下的所有.py文件

# 获取当前目录
current_dir=$(pwd)
echo "当前目录: $current_dir"

# 统计文件数量
file_count=$(ls *.py 2>/dev/null | wc -l)

if [ $file_count -eq 0 ]; then
    echo "当前目录下没有找到 .py 文件"
    exit 1
fi

echo "找到 $file_count 个 .py 文件"
echo "=============================="

# 遍历所有.py文件
for py_file in *.py; do
    echo "正在运行: $py_file"
    echo "------------------------------"
    
    # 使用python3运行文件
    python3 "$py_file"
    
    # 检查上一个命令的退出状态
    if [ $? -eq 0 ]; then
        echo "✓ $py_file 运行成功"
    else
        echo "✗ $py_file 运行失败"
    fi
    
    echo ""
done

echo "所有 .py 文件运行完成！"
