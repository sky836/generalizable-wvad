import os
import re

def migrate(root_dir, target='cuda'):
    """
    target: 'cuda' 或 'npu'
    """
    if target == 'cuda':
        # NPU -> CUDA 的规则
        rules = {
            r'import torch_npu': '',  # 彻底删除 NPU 专属导入
            r'torch\.npu\.is_available\(\)': 'torch.cuda.is_available()',
            r'\.npu\(\)': '.cuda()',
            r'["\']npu:\{(.*?)\}["\']': r'"cuda:{\1}"',
            r'["\']npu["\']': '"cuda"',
            r'["\']hccl["\']': '"nccl"',
            r'torch\.npu\.': 'torch.cuda.',
        }
    else:
        # CUDA -> NPU 的规则
        rules = {
            r'torch\.cuda\.is_available\(\)': 'torch.npu.is_available()',
            r'\.cuda\(\)': '.npu()',
            r'["\']cuda:?(\d*)["\']': r'"npu:\1"', # 匹配 "cuda" 或 "cuda:0"
            r'["\']nccl["\']': '"hccl"',
            # 仅替换特定的硬件子模块，而不是所有 torch.cuda
            r'torch\.cuda\.amp': 'torch.npu.amp',
            r'torch\.cuda\.random': 'torch.npu.random',
            r'torch\.cuda\.set_device': 'torch.npu.set_device',
            r'torch\.cuda\.current_device': 'torch.npu.current_device',
            r'torch\.cuda\.manual_seed': 'torch.npu.manual_seed',
            # 如果你确实想保留通用的 torch.cuda. 替换，请确保它放在最后，
            # 且确认代码中没有错误的 torch.cuda.nn 引用
            r'torch\.cuda\.(?!nn|utils|distributed)': 'torch.npu.', 
        }

    for subdir, _, files in os.walk(root_dir):
        for file in files:
            if file.endswith('.py') and file != os.path.basename(__file__):
                file_path = os.path.join(subdir, file)
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                new_content = content
                
                # 执行替换
                for pattern, repl in rules.items():
                    new_content = re.sub(pattern, repl, new_content)
                
                new_content = new_content.replace('torch_npu.nn.functional', 'torch.nn.functional')
                new_content = new_content.replace('torch.npu.nn', 'torch.nn')
                new_content = new_content.replace('torch_npu.nn', 'torch.nn') # 补充这一行更稳妥

                # 特殊处理：如果是迁移到 NPU，确保有 import torch_npu
                if target == 'npu' and 'import torch' in new_content and 'import torch_npu' not in new_content:
                    new_content = new_content.replace('import torch', 'import torch\nimport torch_npu')

                if new_content != content:
                    with open(file_path, 'w', encoding='utf-8') as f:
                        f.write(new_content)
                    print(f"[{target.upper()}] 已更新: {file_path}")

if __name__ == "__main__":
    # 使用方法：修改 target 即可
    # migrate(os.getcwd(), target='npu') 
    migrate('/home/ma-user/work/VadCLIP/src', target='npu')
