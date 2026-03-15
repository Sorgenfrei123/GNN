import torch

class CUDATimer:
    """统计组件运行时间"""
    def __init__(self, device='cuda'):
        self.device = device
        self.is_cuda = 'cuda' in str(device)
        if self.is_cuda:
            self.start_event = torch.cuda.Event(enable_timing=True)
            self.end_event = torch.cuda.Event(enable_timing=True)
        else:
            import time
            self.time = time

    def start(self):
        if self.is_cuda:
            self.start_event.record()
        else:
            self.t0 = self.time.time()

    def stop(self):
        """返回消耗的时间（毫秒）"""
        if self.is_cuda:
            self.end_event.record()
            torch.cuda.synchronize() 
            return self.start_event.elapsed_time(self.end_event)
        else:
            return (self.time.time() - self.t0) * 1000.0