from pathlib import Path
from openai import OpenAI

def connect():
    return OpenAI(base_url="https://api.tensoris.ai/v1",api_key=Path("/data/.tensoris_credentials/agent_api_key.txt").read_text().strip(),timeout=120,max_retries=0)
