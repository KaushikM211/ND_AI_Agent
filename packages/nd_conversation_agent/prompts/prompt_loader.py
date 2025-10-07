import os
import logging

logger = logging.getLogger(__name__)

PROMPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_prompts_cache = {}


def load_prompt(prompt_name: str) -> str:
    if prompt_name in _prompts_cache:
        return _prompts_cache[prompt_name]
    prompt_path = os.path.join(PROMPTS_DIR, f"{prompt_name}.txt")
    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            content = f.read().strip()
        _prompts_cache[prompt_name] = content
        logger.info(f"Loaded prompt: {prompt_name}")
        return content
    except FileNotFoundError:
        logger.error(f"Prompt file not found: {prompt_path}")
        raise
    except Exception as e:
        logger.error(f"Failed to load prompt {prompt_name}: {e}")
        raise


def get_agent_instructions() -> str:
    return load_prompt("agent_instructions")
