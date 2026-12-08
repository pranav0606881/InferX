from dataclasses import dataclass
from typing import Optional
from collections import deque
from urllib import request
@dataclass
class Request:
    request_id:str
    prompt:str
class RequestQueue:
    def __init__(self):
        self.queue=deque()
    def enqueue(self, request: Request):
        self.queue.append(request)
    def dequeue(self) -> Optional[Request]:
        if not self.queue:
            return None
        return self.queue.popleft()
    def size(self):
        return len(self.queue)
    def is_empty(self):
        return len(self.queue) == 0
