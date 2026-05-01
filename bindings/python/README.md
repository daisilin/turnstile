# turnstile (Python bindings)

PyO3 bindings for the turnstile proxy server.

## Install from CodeArtifact

```bash
# Authenticate pip (requires AWS credentials with CodeArtifact access)
aws codeartifact login --tool pip --domain turnstile --repository python --region us-east-1

pip install turnstile
```

## Usage

```python
import turnstile

with turnstile.Proxy(backend_url="http://localhost:30000", model="Qwen/Qwen2.5-0.5B-Instruct") as proxy:
    # proxy.addr has the bound host:port
    sequences = proxy.get_training_sequences("group-1")
```
