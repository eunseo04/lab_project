import os
import json
import threading
import torch
from CybORG.Agents.LLMAgents.llm_adapter.backend.deepseek import DeepSeekBackend
from CybORG.Agents.LLMAgents.llm_adapter.backend.model_backend import ModelBackend
from CybORG.Agents.LLMAgents.llm_adapter.backend.openai import OpenAIBackend
from CybORG.Agents.LLMAgents.llm_adapter.backend.openai import NewOpenAIBackend
from CybORG.Agents.LLMAgents.llm_adapter.backend.huggingface import HuggingFaceBackend
from CybORG.Agents.LLMAgents.llm_adapter.backend.dummy import DummyBackend


HF_TOKEN = os.environ.get("HF_TOKEN")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")

class BackendFactory:
    """Factory class for creating model backend instances."""

    _shared_hf_backends = {}
    _hf_load_lock = threading.RLock()

    @staticmethod
    def create_backend(backend_name: str, hyperparams: dict) -> ModelBackend:
        if backend_name == "openai":
            return OpenAIBackend(hyperparams=hyperparams, api_key=OPENAI_API_KEY)
        elif backend_name == "huggingface":
            # Keep the published HF backend unchanged. Its constructor follows
            # torch's default dtype; scope the requested loading dtype so RL
            # tensors and other policies retain their original float32 default.
            with BackendFactory._hf_load_lock:
                shared = hyperparams.get("share_model", False)
                device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
                key = (json.dumps(hyperparams, sort_keys=True), device, HF_TOKEN)
                if shared and key in BackendFactory._shared_hf_backends:
                    return BackendFactory._shared_hf_backends[key]
                previous_dtype = torch.get_default_dtype()
                try:
                    if hyperparams.get("torch_dtype"):
                        torch.set_default_dtype(getattr(torch, hyperparams["torch_dtype"]))
                    backend = HuggingFaceBackend(hyperparams=hyperparams, token=HF_TOKEN)
                finally:
                    torch.set_default_dtype(previous_dtype)
                if shared:
                    backend.model.requires_grad_(False)
                    BackendFactory._shared_hf_backends[key] = backend
                return backend
        elif backend_name == "new-openai":
            return NewOpenAIBackend(hyperparams=hyperparams, api_key=OPENAI_API_KEY)
        elif backend_name == "deepseek":
            if not OPENROUTER_API_KEY:
                    raise ValueError("OPENROUTER_API_KEY environment variable is required for DeepSeek models")
            return DeepSeekBackend(hyperparams=hyperparams, api_key=OPENROUTER_API_KEY)
        elif backend_name == "dummy":
            return DummyBackend()
        else:
            raise ValueError(f"Invalid backend: {backend_name}")

class ModelManager:
    """Model manager class.
    
    This class is responsible for managing the model backend instances, sending messages to the model backend,
    handling the responses, and storing the model configurations.
    """
    def __init__(self, hyperparams: dict):
        self.hyperparams = hyperparams
        self.backend_name = hyperparams["backend"].lower()
        self.model_backend = BackendFactory.create_backend(self.backend_name, hyperparams)
    
    def generate_response(self, message: str) -> str:
        """Generates a response using the model backend."""
        return self.model_backend.generate(message)
