"""Settings of the HTTP layer."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ApiSettings:
    # /docs and /openapi.json describe every route: off unless switched on for development
    docs_enabled: bool = False
    # a normal request is small JSON
    max_body_bytes: int = 64 * 1024
    # a signed camera event may carry more (the identity service caps the payload itself)
    max_device_body_bytes: int = 300 * 1024
    # sign-in attempts per client address per minute (accounts also lock after repeated failures)
    login_per_minute: int = 20
    # signed events per device per minute
    device_events_per_minute: int = 1200
    # browsers allowed to call the API from another origin; none by default
    cors_origins: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "max_body_bytes",
            "max_device_body_bytes",
            "login_per_minute",
            "device_events_per_minute",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if any(origin == "*" for origin in self.cors_origins):
            raise ValueError("cors_origins must name origins; '*' is not allowed")
