import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
# AutoTokenizer	Loads the model's actual tokenizer
#AutoModelForCausalLM	Loads pretrained neural network weights
class ModelLoader:
    MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
    def __init__(self,model_name=None, *, precision="fp32"):
        if precision not in ("fp32", "int8"):
            raise ValueError("precision must be fp32 or int8")
        self.precision = precision
        self.model_name = model_name or self.MODEL_NAME
        self.tokenizer=None
        self.model=None
        self.device="cpu"
    def load_model(self):
        print(f"Loading model: {self.model_name}")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=torch.float32)
            self.model.to(self.device)
            self.model.eval()
            if self.precision == "int8":
                from .quantization import quantize_decoder
                quantize_decoder(self.model)
            print(f"Decoder precision: {self.precision}")
            print("Model loaded successfully!")
            print(f"Device: {self.device}")
            return True
        except Exception as e:
            self.model=None
            self.tokenizer=None
            print(f"Error loading model: {e}")
            return False
    def is_loaded(self):
        return self.model is not None and self.tokenizer is not None
