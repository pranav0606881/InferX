import torch
from app.model_loader import ModelLoader
from app.rmsnorm import rms_norm
from app.qkv import project_qkv, split_heads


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

    @torch.inference_mode()
    def inspect_rmsnorm(self, embeddings):
        print("\n========== LAYER 0 INPUT RMSNORM ==========")
        norm = self.model.model.layers[0].input_layernorm
        weight = norm.weight
        eps = norm.variance_epsilon
        actual = rms_norm(embeddings, weight, eps)
        reference = norm(embeddings)
        first = embeddings[0, 0].float()
        mean_square = first.square().mean()
        print("Reference:", type(norm).__name__)
        print("Weight shape:", weight.shape, "Epsilon:", eps)
        print("First token mean square:", mean_square.item())
        print("First token denominator:", torch.sqrt(mean_square + eps).item())
        print("Input:", first[:5])
        print("Learned scales:", weight[:5])
        print("InferX:", actual[0, 0, :5])
        print("Qwen:", reference[0, 0, :5])
        print("Output shape:", actual.shape)
        print("Maximum absolute error:", (actual - reference).abs().max().item())
        torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)
        print("RMSNorm verified across", actual.numel(), "values.")
        return actual

    @torch.inference_mode()
    def inspect_qkv(self, normalized):
        print("\n========== LAYER 0 QKV BEFORE RoPE ==========")
        attention = self.model.model.layers[0].self_attn
        query, key, value = project_qkv(normalized, attention)
        query_heads = self.config.num_attention_heads
        kv_heads = self.config.num_key_value_heads
        projections = [
            ("Q", query, attention.q_proj, query_heads),
            ("K", key, attention.k_proj, kv_heads),
            ("V", value, attention.v_proj, kv_heads),
        ]
        results = []
        batch, tokens, _ = normalized.shape
        for name, actual, layer, count in projections:
            reference = layer(normalized)
            heads = split_heads(actual, count)
            expected = reference.view(batch, tokens, -1, attention.head_dim).transpose(1, 2)
            error = (actual - reference).abs().max().item()
            print(name, "weight", layer.weight.shape, "bias", layer.bias.shape)
            print("Projected:", actual.shape, "Heads:", heads.shape)
            print("InferX:", actual[0, 0, :5])
            print("Qwen:", reference[0, 0, :5])
            print("Maximum absolute error:", error)
            torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(heads, expected, rtol=1e-5, atol=1e-6)
            results.append(heads)
        print("All three projections and head layouts verified.")
        return tuple(results)


def main():
    loader = ModelLoader()
    success = loader.load_model()
    if not success:
        return
    inspector = ModelInspector(loader)
    inspector.show_configuration()
    prompt = "Hello InferX!"
    inputs = inspector.inspect_tokenization(prompt)
    embeddings = inspector.inspect_embeddings(inputs)
    normalized = inspector.inspect_rmsnorm(embeddings)
    inspector.inspect_qkv(normalized)
    batch = inspector.inspect_batch([prompt, "Hello"])
    batch_embeddings = inspector.inspect_embeddings(batch)
    batch_normalized = inspector.inspect_rmsnorm(batch_embeddings)
    inspector.inspect_qkv(batch_normalized)
if __name__ == "__main__":
    main()
