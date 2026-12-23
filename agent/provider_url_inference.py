"""Base URL -> provider name, without ``agent.model_metadata``'s import graph.

Leaf module: the model picker's overlap strip (``hermes_cli.inventory``) needs this rule on its first
open. ``agent.model_metadata`` re-exports every name here.
"""
from __future__ import annotations

from typing import Optional

from utils import base_url_host_matches, base_url_hostname

# Hostname -> provider: a key matches that host or a subdomain; regional <region>-aiplatform Vertex follows.
# Profiles claim more hosts via ``hostnames``/``metadata_hostnames`` (``providers.profile_for_host``), per home.
_URL_TO_PROVIDER: dict[str, str] = {
    "api.openai.com": "openai", "chatgpt.com": "openai", "api.anthropic.com": "anthropic",
    "api.z.ai": "zai", "open.bigmodel.cn": "zai",
    "api.moonshot.ai": "kimi-coding", "api.moonshot.cn": "kimi-coding-cn", "api.kimi.com": "kimi-coding",
    "api.stepfun.ai": "stepfun", "api.stepfun.com": "stepfun", "api.arcee.ai": "arcee",
    "api.minimax.io": "minimax", "api.minimaxi.com": "minimax", "api.minimax.chat": "minimax",
    "dashscope.aliyuncs.com": "alibaba", "dashscope-intl.aliyuncs.com": "alibaba", "portal.qwen.ai": "qwen-oauth",
    "openrouter.ai": "openrouter", "generativelanguage.googleapis.com": "gemini",
    "inference-api.nousresearch.com": "nous", "api.deepseek.com": "deepseek",
    "api.fireworks.ai": "fireworks", "opencode.ai": "opencode-go", "api.x.ai": "xai", "cli-chat-proxy.grok.com": "xai",
    "integrate.api.nvidia.com": "nvidia", "api.xiaomimimo.com": "xiaomi", "xiaomimimo.com": "xiaomi",
    "api.gmi-serving.com": "gmi", "api.novita.ai": "novita",
    "tokenhub.tencentmaas.com": "tencent-tokenhub", "api.lkeap.cloud.tencent.com": "tencent-tokenplan",
    "ollama.com": "ollama-cloud",
}

# Auto-extend with provider-profile hostnames not already mapped.
try:
    from providers import list_providers as _list_providers

    for _pp in _list_providers():
        _host = _pp.get_hostname()
        if _host and _host not in _URL_TO_PROVIDER:
            _URL_TO_PROVIDER[_host] = _pp.name
except Exception:
    pass


def _infer_provider_from_url(base_url: str, *, metadata: bool = True) -> Optional[str]:
    """Provider name for a base URL; opt out of catalog-only claims for inference routing."""
    host = base_url_hostname(base_url)
    if not host:
        return None
    from providers import profile_for_host
    if (profile := profile_for_host(base_url, metadata=metadata)) is not None:  # profile claims beat table rows
        return profile.name
    for domain, provider in _URL_TO_PROVIDER.items():
        if base_url_host_matches(host, domain):
            return provider
    return "vertex" if host.endswith("-aiplatform.googleapis.com") else None
