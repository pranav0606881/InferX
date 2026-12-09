from collections import deque
from typing import Deque, Optional

from .request import Request


class RequestQueue:
    def __init__(self) -> None:
        self.queue: Deque[Request] = deque()

    def enqueue(self, request: Request) -> None:
        self.queue.append(request)

    def dequeue(self) -> Optional[Request]:
        if not self.queue:
            return None
        return self.queue.popleft()

    def size(self) -> int:
        return len(self.queue)

    def is_empty(self) -> bool:
        return len(self.queue) == 0
