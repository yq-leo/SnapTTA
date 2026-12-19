from dataclasses import dataclass


@dataclass(frozen=True)
class Protocol:
    num_steps: int = 1
    mode: str = "online"

    def __post_init__(self):
        if type(self.num_steps) is not int or self.num_steps < 0:
            raise ValueError("num_steps must be a nonnegative integer")
        if self.mode not in ("online", "episodic"):
            raise ValueError("Expected online or episodic mode")
