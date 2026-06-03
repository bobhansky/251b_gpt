import torch
from model_gpt import GPT, GPTConfig

''' 
This is a wrapper class for required interface 
'''

class EvalWrapper(torch.nn.Module):
    def __init__(self, gpt):
        super().__init__()
        self.gpt = gpt

    def forward(self, input_ids):
        logits, _ = self.gpt(input_ids, input_ids)
        return logits[:, :, :50257]


def load_model(checkpoint_path: str, device: str = "cuda") -> torch.nn.Module:
    """
    Load your trained model from a checkpoint.

    This function is called by evaluate.py. It must return a model where:
        model(input_ids) -> logits
        - input_ids: LongTensor of shape (batch, seq_len)
        - logits: FloatTensor of shape (batch, seq_len, 50257)

    Args:
        checkpoint_path: Path to your checkpoint.pt file
        device: Device to load onto ("cuda" or "cpu")

    Returns:
        model: nn.Module in eval mode
    """
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model_args = checkpoint["model_args"]
    config = GPTConfig(**model_args)

    gpt = GPT(config)

    state_dict = checkpoint["model"]

    # Needed if checkpoint was saved from torch.compile()
    unwanted_prefix = "_orig_mod."
    for k in list(state_dict.keys()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)

    gpt.load_state_dict(state_dict)
    gpt.to(device)
    gpt.eval()

    return EvalWrapper(gpt)