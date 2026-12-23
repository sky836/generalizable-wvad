import os
import re

def migrate(root_dir, target='cuda'):
    """
    target: 'cuda' or 'npu'.
    """
    if target == 'cuda':
        # NPU-to-CUDA conversion rules
        rules = {
            r'import torch_npu': '',  # Remove NPU-specific imports
            r'torch\.npu\.is_available\(\)': 'torch.cuda.is_available()',
            r'\.npu\(\)': '.cuda()',
            r'["\']npu:\{(.*?)\}["\']': r'"cuda:{\1}"',
            r'["\']npu["\']': '"cuda"',
            r'["\']hccl["\']': '"nccl"',
            r'torch\.npu\.': 'torch.cuda.',
        }
    else:
        # CUDA-to-NPU conversion rules
        rules = {
            r'torch\.cuda\.is_available\(\)': 'torch.npu.is_available()',
            r'\.cuda\(\)': '.npu()',
            r'["\']cuda:?(\d*)["\']': r'"npu:\1"', # Match cuda or cuda:0"
            r'["\']nccl["\']': '"hccl"',
            # Replace only device-specific submodules of torch.cuda
            r'torch\.cuda\.amp': 'torch.npu.amp',
            r'torch\.cuda\.random': 'torch.npu.random',
            r'torch\.cuda\.set_device': 'torch.npu.set_device',
            r'torch\.cuda\.current_device': 'torch.npu.current_device',
            r'torch\.cuda\.manual_seed': 'torch.npu.manual_seed',
            # Apply any general torch.cuda replacement last
            # Check for invalid torch.cuda.nn references
            r'torch\.cuda\.(?!nn|utils|distributed)': 'torch.npu.', 
        }

    for subdir, _, files in os.walk(root_dir):
        for file in files:
            if file.endswith('.py') and file != os.path.basename(__file__):
                file_path = os.path.join(subdir, file)
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                new_content = content
                
                # Apply the replacements
                for pattern, repl in rules.items():
                    new_content = re.sub(pattern, repl, new_content)
                
                new_content = new_content.replace('torch_npu.nn.functional', 'torch.nn.functional')
                new_content = new_content.replace('torch.npu.nn', 'torch.nn')
                new_content = new_content.replace('torch_npu.nn', 'torch.nn') # Include this fallback for robustness

                # Ensure torch_npu is imported when converting to NPU
                if target == 'npu' and 'import torch' in new_content and 'import torch_npu' not in new_content:
                    new_content = new_content.replace('import torch', 'import torch\nimport torch_npu')

                if new_content != content:
                    with open(file_path, 'w', encoding='utf-8') as f:
                        f.write(new_content)
                    print(f"[{target.upper()}] 已更新: {file_path}")

if __name__ == "__main__":
    # Set target to choose the destination device
    # migrate(os.getcwd(), target='npu') 
    migrate('/home/ma-user/work/VadCLIP/src', target='npu')
