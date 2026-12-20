import torch
from app.model_loader import ModelLoader
class ModelInspector:
    def __init__(self, loader):
        if not loader.is_loaded():
            raise ValueError("Model is not loaded")
        self.model = loader.model
        self.tokenizer = loader.tokenizer
        self.model_name = loader.model_name
        self.config = self.model.config
    def show_configuration(self):
        print("\n========== MODEL CONFIGURATION ==========")
        print("Model name:", self.model_name)
        print("Model type:", self.config.model_type)
        print("Architecture:", self.config.architectures)
        print("Vocabulary size:", self.config.vocab_size)
        print("Tokenizer size:", len(self.tokenizer))
        print("Hidden size:", self.config.hidden_size)
        print("Intermediate size:", self.config.intermediate_size)
        print("Transformer layers:", self.config.num_hidden_layers)
        print("Attention heads:", self.config.num_attention_heads)
        print("Key-Value heads:", self.config.num_key_value_heads)
        print("Maximum context length:",
              self.config.max_position_embeddings)
        print("Activation function:", self.config.hidden_act)
        print("=========================================")

    def inspect_tokenization(self, prompt):
        print("\n========== TOKENIZATION ==========")
        print("Original prompt:", prompt)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        print("Tokenizer output:", inputs)
        input_ids = inputs["input_ids"]
        print("Input IDs:", input_ids)
        print("Shape:", input_ids.shape)
        print("Data type:", input_ids.dtype)
        print("Device:", input_ids.device)
        print("Dimensions:", input_ids.ndim)
        print("Batch size:", input_ids.shape[0])
        print("Sequence length:", input_ids.shape[1])
        print("First prompt:", input_ids[0])
        print("ID storage in bytes:", input_ids.numel() * input_ids.element_size())
        for position in range(input_ids.shape[1]):
            token = input_ids[0, position]
            token_id = token.item()
            piece = self.tokenizer.decode([token_id])
            print(position, token, token_id, repr(piece))

        if input_ids.shape[1] > 0:
            print("Last token:", input_ids[0, -1])
        print("Decoded prompt:", self.tokenizer.decode(input_ids[0]))
        return inputs

    def inspect_batch(self, prompts):
        print("\n========== PADDED BATCH ==========")
        inputs = self.tokenizer(prompts, padding=True, return_tensors="pt")
        input_ids = inputs["input_ids"]
        mask = inputs["attention_mask"]
        print("Padding side:", self.tokenizer.padding_side)
        print("Padding ID:", self.tokenizer.pad_token_id)
        print("Batch shape:", input_ids.shape)
        print("Input IDs:", input_ids)
        print("Attention mask:", mask)
        print("Real tokens per prompt:", mask.sum(dim=1))

        for row, prompt in enumerate(prompts):
            real_ids = input_ids[row][mask[row] == 1]
            decoded = self.tokenizer.decode(real_ids)
            print("Row", row, repr(decoded))
            if decoded != prompt:
                raise ValueError(f"Decoded text differs from prompt {row}")
        return inputs
    @torch.inference_mode()
    def inspect_embeddings(self, inputs):
        print("\n========== EMBEDDING LOOKUP ==========")
        layer = self.model.get_input_embeddings()
        input_ids = inputs["input_ids"].to(layer.weight.device)
        embeddings = layer(input_ids)
        print("Weight shape:", layer.weight.shape)
        print("Embedding shape:", embeddings.shape)
        print("Data type:", embeddings.dtype)
        print("Storage in bytes:", embeddings.numel() * embeddings.element_size())

        expected = layer.weight[input_ids]
        if not torch.equal(embeddings, expected):
            raise RuntimeError("Embedding lookup differs from the weight rows")
        print("All embedding rows verified.")
        print("First five features per position:", embeddings[0, :, :5])
        return embeddings
def main():
    loader = ModelLoader()
    success = loader.load_model()
    if not success:
        return
    inspector = ModelInspector(loader)
    inspector.show_configuration()
    prompt = "Hello InferX!"
    inputs = inspector.inspect_tokenization(prompt)
    inspector.inspect_embeddings(inputs)
    batch = inspector.inspect_batch([prompt, "Hello"])
    inspector.inspect_embeddings(batch)
if __name__ == "__main__":
    main()
