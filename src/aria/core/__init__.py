"""UI-agnostic core for the Aria assistant.

``aria.core`` owns the runtime state, conversation engine, event stream,
native persistence, and prompt/stream adapters. It must not import
any UI package; frontends consume the typed event stream instead.
"""
