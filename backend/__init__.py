# Backend package

import os

# Never send the stored Hugging Face login (DLU-523). Every model Voicebox
# loads is public; an expired stored token makes the Hub answer 401, and
# transformers treats that as fatal even for models already on disk,
# including repos that third-party loaders hardcode (zipvoice, tada).
# Set before any huggingface_hub import: the library reads it at import time.
# Set HF_HUB_DISABLE_IMPLICIT_TOKEN=0 to send the stored login again.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

__version__ = "0.5.0"
