from app.request import Request
from app.scheduler import RequestQueue


def test_enqueue_and_dequeue():
    queue = RequestQueue()
    first = Request("1", "Hello")
    second = Request("2", "How are you?")

    queue.enqueue(first)
    queue.enqueue(second)

    assert queue.dequeue() == first
    assert queue.dequeue() == second


def test_empty_queue():
    queue = RequestQueue()

    assert queue.is_empty()
    assert queue.dequeue() is None


def test_queue_size():
    queue = RequestQueue()

    queue.enqueue(Request("1", "Hello"))
    queue.enqueue(Request("2", "World"))

    assert queue.size() == 2

    queue.dequeue()

    assert queue.size() == 1
