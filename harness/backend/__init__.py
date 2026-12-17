"""V1 single-node backend."""

__all__ = ["create_app"]


def __getattr__(name):
    # Model providers import backend.runtime. Loading the HTTP app here would
    # import chat -> providers again before the provider module is initialized.
    if name == 'create_app':
        from .api import create_app
        globals()[name] = create_app
        return create_app
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
