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

def main():

    loader = ModelLoader()
    success = loader.load_model()
    if not success:
        return
    inspector = ModelInspector(loader)
    inspector.show_configuration()


if __name__ == "__main__":
    main()