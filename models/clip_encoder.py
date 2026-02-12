# Rather than implementing the entire CLIP model from scratch, which is complex and prone to errors, 
# we will use the pre-trained CLIP model from the Hugging Face Transformers library.
# This is the standard and recommended approach for using CLIP in Stable Diffusion.
# This gives you the safety of Hugging Face but the control of your own class.

import torch
import torch.nn as nn
from transformers import CLIPTextModel, CLIPTokenizer

class CLIPTextEmbedder(nn.Module):
    '''
        Uses Hugging Face Transformers for speed and reliability
    '''

    def __init__(self,device, model_name = "openai/clip-vit-large-patch14"):
        super().__init__()
        self.device = device

        print(f'Loading CLIP Encoder: {model_name}')

        # Load the tokenizer which converts the string into integer elements
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)

        # Load the transformer model which converts the integer elements into embeddings
        self.transformer = CLIPTextModel.from_pretrained(model_name)

        # Move the model to the device
        self.transformer.to(self.device)

        # Set the model to evaluation mode and freeze the gradients
        self.transformer.eval()
        for param in self.transformer.parameters():
            param.requires_grad = False

    def forward(self, prompts):
        '''
            Input: List of String ["A Shoe", "A Sketch"]
            Output: Tensor of Shape (Batch Size, Sequence Length, Embedding Dimension)
        '''

        if isinstance(prompts, str):
            prompts = [prompts]

        # Tokenize the prompts
        batch_encoding = self.tokenizer(
            prompts,
            padding = "max_length",
            max_length = 77,  # Fixed for SD V1.5
            truncation = True,
            return_tensors = "pt"
        )


        input_ids = batch_encoding.input_ids.to(self.device)

        # Forward pass
        with torch.no_grad():
            outputs = self.transformer(input_ids)

        # We Need the last_hidden_state for the UNET Cross Attention
        return outputs.last_hidden_state


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    clip_encoder = CLIPTextEmbedder(device)
    prompts = ["A Shoe", "A Sketch"]
    embeddings = clip_encoder(prompts)
    print(embeddings.shape)