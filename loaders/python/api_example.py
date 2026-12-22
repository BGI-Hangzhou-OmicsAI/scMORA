"""Five-line read-only REST example. Set SCMORA_API_BASE to use another deployment."""
import os
from loaders.python.query_rest_api import get_summary
summary = get_summary(os.environ.get("SCMORA_API_BASE", "https://www.scmora.cn"))
print(summary)
