from typing import Protocol


class MyProtocol(Protocol):

    def update(self, x: int, **kwargs) -> int: ...


class MyImpl(MyProtocol):
    def __init__(self, phi: int) -> None:
        self.phi = phi

    def update(self, x: int, **kwargs) -> int:
        return x + self.phi + 1
