import torch
import torch.nn as nn
import torch.nn.functional as F


class MemoryNetwork(nn.Module):
    """
    一个简单的可微分 Memory Network，支持NPU运行。
    - memory: [N, M]  N = number of slots, M = vector size
    - read: content-based addressing -> softmax over similarity -> weighted sum
    - write: erase + add with a write gate (scalar or vector)
    - controller: 可选 LSTM/MLP 负责产生 read/write keys & values
    """

    def __init__(self, mem_slots: int, mem_dim: int, controller_dim: int = 128,
                 use_lstm_controller: bool = True, key_dim: int = None):
        """
        mem_slots: 内存槽数 N
        mem_dim: 单个内存向量维度 M
        controller_dim: controller 隐单元维度
        use_lstm_controller: 是否使用 LSTM 作为 controller（否则用MLP）
        key_dim: 用于寻址的 key 维度（如果 None 则等于 mem_dim）
        """
        super().__init__()
        self.N = mem_slots
        self.M = mem_dim
        self.key_dim = self.M if key_dim is None else key_dim

        # Memory matrix (可训练的初始值)
        self.memory_key = nn.Linear(self.M, self.key_dim)
        self.memory = nn.Parameter(torch.randn(self.N, self.M) * 0.1)

        # Controller：将输入映射为 read_key, write_key, write_value, write_gate
        self.use_lstm = use_lstm_controller
        if self.use_lstm:
            self.controller = nn.LSTMCell(self.M, controller_dim)
            controller_out_dim = controller_dim
        else:
            self.controller = nn.Linear(self.M, controller_dim)
            controller_out_dim = controller_dim

        # 从 controller 输出到 read/write 参数
        self.read_key = nn.Linear(controller_out_dim, self.key_dim)
        self.write_key = nn.Linear(controller_out_dim, self.key_dim)
        self.write_value = nn.Linear(controller_out_dim, self.M)
        self.write_erase = nn.Linear(controller_out_dim, self.M)
        self.write_gate = nn.Linear(controller_out_dim, 1)

        # 初始化参数
        nn.init.constant_(self.write_gate.bias, 0.0)
        nn.init.constant_(self.write_erase.bias, 1.0)

    def content_addressing(self, key: torch.Tensor, memory: torch.Tensor, beta: float = 1.0):
        if key.dim() == 1:
            key = key.unsqueeze(0)

        memory_key = self.memory_key(memory)
        # 使用 torch.mm 替代 torch.matmul，在NPU上更稳定
        sim = torch.mm(key, memory_key.t())  # [B, N]

        weights = F.softmax(beta * sim, dim=-1)
        return weights

    def read(self, key: torch.Tensor, memory: torch.Tensor):
        """
        读操作：返回读向量 r 和 attention weights
        """
        w = self.content_addressing(key, memory)
        r = torch.mm(w, memory)  # [B, M]
        return r, w
    
    def write(self, key: torch.Tensor, value: torch.Tensor, 
              erase: torch.Tensor, gate: torch.Tensor, memory: torch.Tensor):
        """
        写操作：更新内存
        """
        if key.dim() == 1:
            key = key.unsqueeze(0)
            value = value.unsqueeze(0)
            erase = erase.unsqueeze(0)
            gate = gate.unsqueeze(0)

        weights = self.content_addressing(key, memory)

        # 使用更稳定的矩阵操作
        erase_term = weights.unsqueeze(-1) * erase.unsqueeze(1)  # [B, N, M]
        add_term = weights.unsqueeze(-1) * value.unsqueeze(1)    # [B, N, M]
        add_term = add_term * gate.unsqueeze(1)                  # [B, N, M]

        # 对batch维度求平均
        erase_term = erase_term.mean(dim=0)
        add_term = add_term.mean(dim=0)
        
        # 直接更新内存
        new_memory = memory * (1.0 - erase_term) + add_term
        return new_memory

    def forward(self, x, prev_controller_state=None):
        B = x.size(0)
        device = x.device

        # controller -> produce params
        if self.use_lstm:
            if prev_controller_state is None:
                h = torch.zeros(B, self.controller.hidden_size, device=device, dtype=x.dtype)
                c = torch.zeros(B, self.controller.hidden_size, device=device, dtype=x.dtype)
            else:
                h, c = prev_controller_state
            h, c = self.controller(x, (h, c))
            ctrl_out = h
            new_state = (h, c)
        else:
            ctrl_out = F.relu(self.controller(x))
            new_state = None

        # map to keys/values/gates
        rk = self.read_key(ctrl_out)
        wk = rk  # 使用相同的key进行读写

        wval = self.write_value(ctrl_out)
        werase = torch.sigmoid(self.write_erase(ctrl_out))
        wgate = torch.sigmoid(self.write_gate(ctrl_out))

        # read
        r, attn = self.read(rk, self.memory)

        # write (updates memory in-place)
        with torch.no_grad():
            new_memory = self.write(wk, wval, werase, wgate, self.memory)
            self.memory.copy_(new_memory)

        return {
            "read_vector": r,
            "attn": attn,
            "new_memory": new_memory,
            "controller_state": new_state
        }


if __name__ == "__main__":
    # 检查NPU可用性
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # 设置较小的batch size以避免内存问题
    B = 1024  # 减少batch size
    N = 60
    M = 512
    key_dim = 8
    
    model = MemoryNetwork(
        mem_slots=N, 
        mem_dim=M, 
        controller_dim=32, 
        key_dim=key_dim, 
        use_lstm_controller=True
    ).to(device)
    
    # 确保使用float32（NPU对float16支持可能有问题）
    x = torch.randn(B, M, dtype=torch.float32).to(device)
    
    # 预热NPU（可选）
    if device == "cuda":
        with torch.cuda.amp.autocast():
            out = model(x)
    else:
        out = model(x)
    
    print("read_vector:", out["read_vector"].shape)
    print("attn:", out["attn"].shape)
    print("new_memory:", out["new_memory"].shape)

    # 分类器
    classifier = nn.Linear(M, 10).to(device)
    logits = classifier(out["read_vector"])
    print("logits:", logits.shape)
    
    # 测试性能
    import time
    start_time = time.time()
    
    for i in range(5):
        x_test = torch.randn(B, M, dtype=torch.float32).to(device)
        with torch.cuda.amp.autocast():
            out_test = model(x_test)
    
    end_time = time.time()
    print(f"Average inference time: {(end_time - start_time)/5:.4f} seconds")