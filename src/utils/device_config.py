import torch

def Get_device(args):
    if torch.cuda.is_available():
        return torch.device("cuda:{0}".format(args.device))
    try:
        import torch_npu
        if torch.npu.is_available():
            return torch.device("npu:{0}".format(args.device))
    except ImportError:
        pass
    return torch.device("cpu")

# Import from other modules
# from device_config import Get_device
# device = Get_device()
# model.to(device)