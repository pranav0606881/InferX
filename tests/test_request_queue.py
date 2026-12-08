from inferx.scheduler.request_queue import Request, RequestQueue


def test_enqueue_and_dequeue():
    q = RequestQueue()
    r1 = Request("1", "Hello")
    r2 = Request("2", "How are you?")
    q.enqueue(r1)
    q.enqueue(r2)
    assert q.dequeue() == r1
    assert q.dequeue() == r2
def test_empty_queue():
    q = RequestQueue()
    assert q.is_empty()
    assert q.dequeue() is None
def test_queue_size():
    q = RequestQueue()

    q.enqueue(Request("1", "Hello"))
    q.enqueue(Request("2", "World"))

    assert q.size() == 2

    q.dequeue()

    assert q.size() == 1