"""Public API for simple_proxy_auto_config.

Only `find_proxy` and `PacError` are exported. The parser and evaluator live in
`simple_proxy_auto_config.core` and are considered implementation details.
"""

from .core import PacError, find_proxy

__all__ = ["find_proxy", "PacError"]
