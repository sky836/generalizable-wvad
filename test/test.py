import torch
import torch.nn as nn
import torch.nn.functional as F


class MemoryNetwork(nn.Module):
    """
    A differentiable memory network with NPU support.
    - memory: [N, M]  N = number of slots, M = vector size
    - read: content-based addressing -> softmax over similarity -> weighted sum
    - write: erase + add with a write gate (scalar or vector)
    - controller: Optional LSTM or MLP that produces read and write keys and values.
    """

    def __init__(self, mem_slots: int, mem_dim: int, controller_dim: int = 128,
                 use_lstm_controller: bool = True, key_dim: int = None):
        """
        mem_slots: Number of memory slots N.
        mem_dim: Dimension M of each memory vector.
        controller_dim: Hidden size of the controller.
        use_lstm_controller: Use an LSTM controller if true, otherwise an MLP.
        key_dim: Addressing key dimension. Defaults to mem_dim if None.
        """
        super().__init__()
        self.N = mem_slots
        self.M = mem_dim
        self.key_dim = self.M if key_dim is None else key_dim

        # Memory matrix with a trainable initial state
        self.memory_key = nn.Linear(self.M, self.key_dim)
        self.memory = nn.Parameter(torch.randn(self.N, self.M) * 0.1)

        # Map inputs to read_key, write_key, write_value, and write_gate
        self.use_lstm = use_lstm_controller
        if self.use_lstm:
            self.controller = nn.LSTMCell(self.M, controller_dim)
            controller_out_dim = controller_dim
        else:
            self.controller = nn.Linear(self.M, controller_dim)
            controller_out_dim = controller_dim

        # Project the controller output to read and write parameters
        self.read_key = nn.Linear(controller_out_dim, self.key_dim)
        self.write_key = nn.Linear(controller_out_dim, self.key_dim)
        self.write_value = nn.Linear(controller_out_dim, self.M)
        self.write_erase = nn.Linear(controller_out_dim, self.M)
        self.write_gate = nn.Linear(controller_out_dim, 1)

        # Initialize parameters
        nn.init.constant_(self.write_gate.bias, 0.0)
        nn.init.constant_(self.write_erase.bias, 1.0)

    def content_addressing(self, key: torch.Tensor, memory: torch.Tensor, beta: float = 1.0):
        if key.dim() == 1:
            key = key.unsqueeze(0)

        memory_key = self.memory_key(memory)
        # Use torch.mm instead of torch.matmul for better stability on the NPU
        sim = torch.mm(key, memory_key.t())  # [B, N]

        weights = F.softmax(beta * sim, dim=-1)
        return weights

    def read(self, key: torch.Tensor, memory: torch.Tensor):
        """
        Return the read vector r and attention weights.
        """
        w = self.content_addressing(key, memory)
        r = torch.mm(w, memory)  # [B, M]
        return r, w
    
    def write(self, key: torch.Tensor, value: torch.Tensor, 
              erase: torch.Tensor, gate: torch.Tensor, memory: torch.Tensor):
        """
        Update the memory.
        """
        if key.dim() == 1:
            key = key.unsqueeze(0)
            value = value.unsqueeze(0)
            erase = erase.unsqueeze(0)
            gate = gate.unsqueeze(0)

        weights = self.content_addressing(key, memory)

        # Use more stable matrix operations
        erase_term = weights.unsqueeze(-1) * erase.unsqueeze(1)  # [B, N, M]
        add_term = weights.unsqueeze(-1) * value.unsqueeze(1)    # [B, N, M]
        add_term = add_term * gate.unsqueeze(1)                  # [B, N, M]

        # Average over the batch dimension
        erase_term = erase_term.mean(dim=0)
        add_term = add_term.mean(dim=0)
        
        # Update memory directly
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
        wk = rk  # Use the same key for reading and writing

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
    # Check NPU availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Use a small batch size to limit memory use
    B = 1024  # Reduce the batch size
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
    
    # Use float32 to avoid potential float16 compatibility issues on the NPU
    x = torch.randn(B, M, dtype=torch.float32).to(device)
    
    # Warm up the NPU (optional)
    if device == "cuda":
        with torch.cuda.amp.autocast():
            out = model(x)
    else:
        out = model(x)
    
    print("read_vector:", out["read_vector"].shape)
    print("attn:", out["attn"].shape)
    print("new_memory:", out["new_memory"].shape)

    # Classifier
    classifier = nn.Linear(M, 10).to(device)
    logits = classifier(out["read_vector"])
    print("logits:", logits.shape)
    
    # Benchmark performance
    import time
    start_time = time.time()
    
    for i in range(5):
        x_test = torch.randn(B, M, dtype=torch.float32).to(device)
        with torch.cuda.amp.autocast():
            out_test = model(x_test)
    
    end_time = time.time()
    print(f"Average inference time: {(end_time - start_time)/5:.4f} seconds")